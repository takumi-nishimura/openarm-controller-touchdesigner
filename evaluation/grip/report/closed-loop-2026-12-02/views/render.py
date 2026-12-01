"""Render the recorded physical trajectory from fixed external and wrist cameras."""

import argparse
import subprocess
from pathlib import Path

import mujoco
import numpy as np

from evaluation.grip.camera import write_png_rgb
from evaluation.grip.scene import SceneConfig, build_eval_scene


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trajectory", type=Path)
    parser.add_argument("prefix", type=Path)
    args = parser.parse_args()
    model, contract = build_eval_scene(SceneConfig())
    external = mujoco.MjvCamera()
    external.lookat[:] = [0.48, -0.15, 0.49]
    external.distance = 0.47
    external.azimuth = 144
    external.elevation = -14
    data = mujoco.MjData(model)
    cols = []
    with (
        np.load(args.trajectory, allow_pickle=False) as rec,
        mujoco.Renderer(model, width=480, height=300) as renderer,
    ):
        phases = rec["phase"].tolist()
        states = rec["state"]
        spec = int(rec["state_spec"])
        selected = {
            0,
            phases.index("close") - 1,
            phases.index("lift") - 1,
            len(phases) - 1,
        }
        # Use simulator time to account for a shorter final interval in a phase.
        # The full integration state starts with mjSTATE_TIME.
        if np.any(np.diff(states[:, 0]) <= 0):
            raise ValueError("trajectory times must increase")
        cmd = [
            "ffmpeg",
            "-loglevel",
            "error",
            "-n",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "960x300",
            "-r",
            "20",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(args.prefix.with_suffix(".mp4")),
        ]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
            assert encoder.stdin is not None
            for i, state in enumerate(states):
                mujoco.mj_setState(model, data, state, spec)
                mujoco.mj_forward(model, data)
                renderer.update_scene(data, camera=external)
                overview = renderer.render().copy()
                renderer.update_scene(data, camera=contract.camera_name)
                wrist = renderer.render().copy()
                if i in selected:
                    cols.append(np.vstack([overview, wrist]))
                start = round(20 * (data.time - states[0, 0]))
                end = (
                    round(20 * (states[i + 1, 0] - states[0, 0]))
                    if i + 1 < len(states)
                    else start + 1
                )
                frame = np.hstack([overview, wrist]).tobytes()
                for _ in range(end - start):
                    encoder.stdin.write(frame)
            encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError("ffmpeg failed")
    write_png_rgb(args.prefix.with_suffix(".png"), np.hstack(cols))


if __name__ == "__main__":
    main()
