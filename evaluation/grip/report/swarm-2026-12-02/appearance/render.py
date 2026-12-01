"""Render a box-material intervention at each original physical state."""

import hashlib
import json
import sys
from pathlib import Path

import mujoco
import numpy as np

from evaluation.grip.benchmark import load_manifest, resolve_rgb_path
from evaluation.grip.camera import write_png_rgb
from evaluation.grip.scene import SceneConfig, build_eval_scene
from evaluation.grip.views import _read_snapshot
from evaluation.grip.snapshot import restore_integration_state


def main(dataset: Path, output: Path) -> None:
    observations = load_manifest(dataset)
    first = _read_snapshot(dataset, observations[0])
    model, contract = build_eval_scene(SceneConfig(**first.scene_config))
    geom = contract.box_geom_id
    original = model.geom_rgba[geom].copy()
    records = []
    with mujoco.Renderer(model, height=300, width=480) as renderer:
        for obs in observations:
            state = restore_integration_state(model, _read_snapshot(dataset, obs))
            for name, rgba in [('original', original), ('blue', original[[2, 1, 0, 3]])]:
                model.geom_rgba[geom] = rgba
                renderer.update_scene(state, camera=contract.camera_name)
                path = output / name / (obs['sample_id'] + '.png')
                write_png_rgb(path, renderer.render())
                data = path.read_bytes()
                if name == 'original':
                    assert data == resolve_rgb_path(dataset, obs['rgb_path']).read_bytes()
                records.append(dict(sample=obs['sample_id'], group=obs['group_id'],
                                    color=name, rgba=np.asarray(rgba).tolist(),
                                    sha256=hashlib.sha256(data).hexdigest()))
    (output/'images.json').write_text(json.dumps(records, indent=2))


if __name__ == '__main__':
    main(Path(sys.argv[1]), Path(sys.argv[2]))
