# Jev Grip Benchmark (Local Milestone 1)

[検証レポート](report/grip-benchmark-report.md) · [計測データ](report/results.json)

[固定画像パイロット（11月27日）](report/pilot-2026-11-27/README.md) · [閉指判断と候補姿勢比較の追加検証（11月30日）](report/followup-2026-11-30/README.md)

Offline, seed-driven MuJoCo grip dataset generator and genuine force/contact grasp oracle built on the pinned `openarm-mujoco` OpenArm v2 Pedestal model (`openarm-mujoco==2.3.0`).

## Verified Model & Scene Contract

- **Base model**: `openarm_mujoco.v2.openarm_pedestal_xml()` (`timestep=0.001 s`, elliptic friction cone, `impratio=10`).
- **Right wrist camera**: `camera_wrist_right` on `openarm_right_ee_base_link` (`fovy=66°`, native `960x600`; default render `480x300` preserving 16:10 aspect ratio). Scene visual near-plane is set to `extent=1.5, znear=0.016` (`24 mm` absolute) to clear the wrist camera bezel while avoiding near-plane clipping on grasped objects.
- **Named right finger collision geoms** (`condim=4`, `contype=1`, `conaffinity=1`):
  - Left jaw in wrist view (`openarm_right_ee_inner_finger`, robot `+Y`): `finger_inner_right_collision_00..03`
  - Right jaw in wrist view (`openarm_right_ee_outer_finger`, robot `-Y`): `finger_outer_right_collision_00..03`
- **Actuation**: `right_joint1_ctrl..right_joint7_ctrl` (gravity-compensated position servos driven via `openarm_control.Kinematics` IK) and `right_finger1_ctrl` (`[-0.7854, 0.0]` rad, coupled to `openarm_right_finger_joint2` by `openarm_right_ee_finger_joint_mimic`).
- **Evaluation-only objects**: static physical support `eval_support` (`eval_support_top`, top at `z=0.42 m`, front edge at `x=0.33 m`) and lightweight free-joint box `target_box` (`target_box_geom`, `40 x 40 x 64 mm`, `0.06 kg`, `condim=4`).

## Physics Oracle Profile & Rationale

Each candidate is evaluated strictly by restoring its captured full MuJoCo integration state (`mjSTATE_INTEGRATION`) into a fresh `MjData`, calling `mj_forward`, and executing:

1. **Initial validity gate**: verifies `target_box_geom` rests on `eval_support_top` (`>= 0.05 N`), zero robot-box and robot-support contact, penetration `<= 5 mm`, settled velocities, upright box, and settled hand pose. Violations yield `outcome="invalid"`, `label=None`.
2. **Close while holding arm pose**: `0.35 s` linear ramp of `right_finger1_ctrl` to `0.0 rad` + `0.15 s` squeeze settle while holding captured arm pose via gravity-compensated position servos.
3. **Lift via arm actuation**: `40 mm` vertical lift (`+Z`) over `0.40 s` (`100 mm/s`) at `100 Hz` IK + gravity-compensated joint position actuation.
4. **Hold**: `0.40 s` hold at the lifted pose while sampling contacts at `100 Hz`.

The lift and hold profile checks that the box clears the support throughout the hold, stays near its grasped position in the hand frame, and retains bilateral fingertip contact. A sample with an IK failure, hand or mimic tracking error, or an unloaded gripper that fails to close is recorded as `outcome="invalid"` with `label=None`. The label describes this simulator, object, and controller profile.

## Visibility Signal

Every captured frame renders both RGB and MuJoCo geom segmentation (`mjOBJ_GEOM`) from `camera_wrist_right`, recording `box_pixel_count`, `box_pixel_fraction`, `box_bbox_px`, and 3D frustum depth (`signal_type="mujoco_geom_segmentation_and_frustum"`). Candidates require `box_pixel_count >= 200`, `box_pixel_fraction >= 0.005`, and positive depth.

## Observation vs. Evaluator Separation

```text
<out_dir>/
  observation/
    manifest.jsonl        # Public observation-only records (opaque sample_id, group_id, rgb_path, timestamp, sim_time_s, camera)
    images/
      smp_<12hex>.png     # Right wrist RGB only
  evaluator/
    dataset_meta.json     # Provenance, versions, XML SHA-256, scene/camera config, oracle profile & rationale
    labels.jsonl          # Evaluator-only outcomes, labels, visibility, oracle evidence, proposal metadata (joined by sample_id)
    states/
      smp_<12hex>.npz     # Lossless mjSTATE_INTEGRATION snapshots sufficient for deterministic rerun
```

Pair order is seeded before rendering. The manifest records the UTC time at the start of rendering and the corresponding simulator time. Each snapshot is an independent settled pose, so this UTC field measures generation time and is unsuitable for trajectory replay.

## Usage

Start with six designed scenarios at a single box location:

| Case | Hand offset X, Y, Z (mm) | Design expectation |
| --- | --- | --- |
| Centered | 0, 0, 0 | Close |
| Near reach | -25, 0, 0 | Close |
| Raised but reachable | 0, 0, +29 | Close |
| Too short | -39, 0, 0 | Wait |
| Too high | 0, 0, +48 | Wait |
| Lateral miss at near reach | -25, +16, 0 | Wait |

Each case is rendered once. The evaluator stores the expected label and
the actual physics outcome independently, including any invalid outcome.

```bash
uv run --locked python -m evaluation.grip --cases --width 960 --height 600 --out out/grip-cases --verify-rerun
uv run --locked python -m evaluation.grip.benchmark --dataset out/grip-cases --backend openai-terra --out out/grip-cases-terra
uv run --locked python -m evaluation.grip.benchmark --dataset out/grip-cases --backend openai-responses --out out/grip-cases-luna-responses
uv run --locked python -m evaluation.grip.benchmark --dataset out/grip-cases --backend local-vlm --base-url http://127.0.0.1:8000/v1 --model Qwen/Qwen2.5-VL-3B-Instruct --out out/grip-cases-vllm
```

Use `OPENAI_API_KEY` for Terra (Chat Completions) and Luna (Responses). Both
use reasoning effort `none`. The local command expects a vLLM vision server
with JSON Schema structured outputs enabled. These three backends use the
same prompt and require an object such as `{"choice":"wait"}`. The summary
records the schema. OpenAI Decisions submits the same question and choices
using its native choice request.

Derive an OpenArm right head-camera image and an empty-close overlay from each
existing snapshot. The head camera retains the calibration from the pinned Cell
model relative to the arm mount and renders at 1280 × 720. The raw wrist image is verified against the original PNG,
and both renderings keep the same sample ID and physics label. The overlay
projects only the two closed finger meshes at the original wrist camera pose.

```bash
uv run --locked python -m evaluation.grip.views --dataset out/grip-cases --out out/grip-cases-views
uv run --locked python -m evaluation.grip.benchmark --dataset out/grip-cases-views --view-mode main-wrist --backend openai-decisions --out out/grip-main-wrist
uv run --locked python -m evaluation.grip.benchmark --dataset out/grip-cases-views --view-mode wrist-overlay --backend openai-decisions --out out/grip-wrist-overlay
```

Use `--view-mode main-wrist` to send the right head image first and the raw
wrist image second. Set the local vLLM image limit to at least two for this mode.
Use `--view-mode wrist-overlay` to send one composite image.

Generate a smoke dataset at a fresh path under ignored `out/`. The dataset appears at its final path after generation succeeds.

```bash
uv run --locked python -m evaluation.grip --seed 42 --groups 2 --out out/grip_smoke --verify-rerun
```

Recheck the existing snapshots and their labels:

```bash
uv run --locked python -m evaluation.grip --out out/grip_smoke --verify-only
```

Generate the static Pilot with 50 box placements, two frames per placement,
and a seeded 20/80 development/evaluation split:

```bash
uv run --locked python -m evaluation.grip --pilot --seed 113 --groups 50 --out out/grip-pilot-113
```

`evaluator/splits.json` maps placement IDs to `dev` or `eval`. Both frames from
a placement stay in that split. The Pilot favors small fore/aft and vertical
offset pairs and confirms each outcome with the existing physics oracle.

Use [the frozen Pilot fixture](fixtures/pilot-113/) for comparisons. It contains
the exact 480 × 300 wrist PNGs, manifest, physics labels, and splits from the
Mercury EGL Pilot, including 10 development and 40 evaluation placements.
The example above generates a separate dataset. The frozen fixture supports
wrist-image scoring. Rendering new views requires the original simulation
snapshots referenced by the evaluator records.

Verify the fixture from the repository root before a comparison:

```bash
(cd evaluation/grip/fixtures/pilot-113 && sha256sum --check --quiet SHA256SUMS)
```

Only include controlled runs in a comparison or plot. Match the fixture
checksum, selected sample IDs and labels, view and image order, question and
choice descriptions and order, output contract, and scoring rules. Record the
full input text and model settings. For latency comparisons, also keep the
measurement boundaries, warm-up policy, concurrency, and timeout policy fixed.
Control the execution environment when comparing speed under the same runtime
conditions. In an experiment that varies one of these factors, identify it
explicitly and keep the other comparison conditions fixed. A shared seed and
matching sample IDs alone do not establish matching image bytes. The historical
and Mercury Pilot runs in the measurement data have differing protocols.

The `grip-pilot-v4` prompt asks whether to close the gripper now to grasp the
object, given its arrangement relative to the gripper fingers. The two choices
are `close` and `wait`.
`wait` covers both an unsuitable wrist pose and insufficient visual evidence.
Benchmark summaries record the version, question, and choice descriptions.

Run the frozen evaluation split through the available backends. Load
`OPENAI_API_KEY` into the invoking shell for OpenAI Decisions, or supply the
base URL and model ID of a running local OpenAI-compatible vision server.

```bash
uv run --locked python -m evaluation.grip.benchmark --dataset evaluation/grip/fixtures/pilot-113 --split eval --backend openai-decisions --out out/grip-pilot-openai
uv run --locked python -m evaluation.grip.benchmark --dataset evaluation/grip/fixtures/pilot-113 --split eval --backend local-vlm --base-url http://127.0.0.1:8000/v1 --model Qwen/Qwen2.5-VL-3B-Instruct --out out/grip-pilot-local
```

Use `--split dev --limit 2` for a quick connection check. The output directory
must be new. It contains the per-image responses and aggregate metrics.

## Local CUDA decision models

The `d1-2b` and `intern-decision-2b` backends use the native choice interfaces
of [LiquidAI/d1-2B](https://huggingface.co/LiquidAI/d1-2B) and
[Intern-Decision-2B](https://huggingface.co/internlm/Intern-Decision-2B).
They use the shared Grip question and choices for all three `--view-mode` values.
Per-image output includes each model's choice and option probabilities.

From the repository root, use the standalone Python 3.12 `uv` script with a
BF16-capable NVIDIA GPU. It downloads the pinned model weights and Python
inference code to the Hugging Face cache on first use. The script keeps the
CUDA dependencies separate from the controller's Python 3.11 environment.

```bash
uv run --script run-grip-cuda.py --dataset evaluation/grip/fixtures/pilot-113 --split eval --backend d1-2b --out out/grip-pilot-d1-2b
uv run --script run-grip-cuda.py --dataset out/grip-cases-views --view-mode main-wrist --backend intern-decision-2b --out out/grip-head-intern-decision-2b
```

`summary.json` records the checkpoint revision, CUDA device, GPU, dtype and
runtime versions. The per-request duration includes image preparation, native
inference and answer validation, including work triggered by the first request.
It excludes checkpoint loading and scoring. The RTX 4090 runs are recorded as
`mercury-cuda-*` in [the historical measurement data](report/results.json).
The fixed-image two-choice results for CUDA and Responses are in the
[pilot evaluation report](report/pilot-2026-11-27/README.md).
The [December 2 Jev study](report/swarm-2026-12-02/README.md) compares candidate ranking, grasp acceptance and GUI tolerance decisions.
The [hierarchical Jev study](report/hierarchy-2026-12-02/README.md) tests language-guided candidate selection, active observation and grasp recovery.
The [Jev capability experiments](report/capabilities-2026-12-02/README.md) test visual grounding, tracking, instruction remapping and language-to-GUI routing.
The [camera grasp and GUI pick-and-place runs](report/closed-loop-2026-12-02/README.md) verify lifted retention and settled release in physics.

Run the focused regression suite:

```bash
uv run --locked pytest -v tests/test_grip_benchmark.py tests/test_grip_benchmark_runner.py
```
