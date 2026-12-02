"""Run the same BF16 GPU operators with host-backed layers on a shared GPU."""

from io import BytesIO
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from PIL import Image
from transformers import AutoModel

from evaluation.grip import demo
from evaluation.grip.cuda_decisions import CHECKPOINT_FILES, CUDA_CHECKPOINTS


def load_predict(low_memory):
    if not low_memory:
        return demo.load_cuda_model("d1-2b").predict
    name, rev = CUDA_CHECKPOINTS["d1-2b"]
    checkpoint = Path(
        snapshot_download(
            name, revision=rev, allow_patterns=CHECKPOINT_FILES, local_files_only=True
        )
    )
    model = AutoModel.from_pretrained(
        checkpoint, trust_remote_code=True, local_files_only=True, dtype=torch.bfloat16
    ).eval()
    model.fuse_projections()
    layers = list(model.model.language_model.layers[:16])

    def place(module):
        if module in layers:
            return
        if any(layer in set(module.modules()) for layer in layers):
            for child in module.children():
                place(child)
        else:
            module.to("cuda")

    place(model)
    model.hf_device_map = {
        "": "cuda",
        **{f"model.language_model.layers.{i}": "cpu" for i in range(len(layers))},
    }
    # Initialize the native runner before installing offload hooks.
    _ = model.engine
    for layer in model.model.language_model.layers[:16]:
        layer.to("cpu")
        layer.register_forward_pre_hook(lambda module, args: _move(module, "cuda"))
        layer.register_forward_hook(lambda module, args, output: _move(module, "cpu"))
    torch.cuda.empty_cache()

    @torch.inference_mode()
    def predict(questions, images):
        media = [Image.open(BytesIO(i.rgb_bytes)).convert("RGB") for i in images]
        return model.system_one(None, questions, media=media)

    return predict


def _move(module, device):
    module.to(device)
