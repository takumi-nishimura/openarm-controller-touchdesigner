"""Audit issued GUI coordinates, independent lifting, opening and stable release."""

import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from PIL import Image


def events(folder, name):
    return [json.loads(s) for s in (folder / name).read_text().splitlines()]


def forces(row):
    values = {"left_finger": 0.0, "right_finger": 0.0, "floor": 0.0}
    for contact in row["contacts"]:
        if "block" not in (contact["body1"], contact["body2"]):
            continue
        for key in values:
            if key in (
                contact["body1"],
                contact["body2"],
                contact["geom1"],
                contact["geom2"],
            ):
                values[key] += max(0, contact["normal_force_n"])
    return np.array([values[key] for key in ("left_finger", "right_finger", "floor")])


def verify(folder, checkout):
    rows = events(folder, "physical.jsonl")
    clicks = events(folder, "clicks.jsonl")
    summary = json.loads((folder / "summary.json").read_text())
    layout = json.loads((checkout / "examples/layout.json").read_text())["buttons"]
    grounding = json.loads((folder / "grounding.json").read_text())
    for rec in [grounding["object"], *grounding["buttons"].values()]:
        assert (
            hashlib.sha256((folder / rec["image"]).read_bytes()).hexdigest()
            == rec["sha256"]
        )
    # Reconstruct the initial pick point from RGB, detector ROI, and static intrinsics.
    raw_box = grounding["object"]["response"]["answers"]["target"]["box"]
    rgb = np.array(
        Image.open(folder / grounding["object"]["image"]).convert("RGB")
    ).astype(float)
    height, width = rgb.shape[:2]
    yy, xx = np.indices((height, width))
    mask = (
        (xx >= int(raw_box["left"] * width))
        & (xx < np.ceil(raw_box["right"] * width))
        & (yy >= int(raw_box["top"] * height))
        & (yy < np.ceil(raw_box["bottom"] * height))
    )
    r, g, b = rgb.transpose(2, 0, 1)
    v, u = np.nonzero(mask & (r > 65) & (r > 1.7 * g) & (r > 1.7 * b))
    k = 1.5 * np.tan(np.deg2rad(27.5)) / height
    pick = np.array(
        [0.55 + (np.median(u) - width / 2) * k, 0.05 - (np.median(v) - height / 2) * k]
    )
    np.testing.assert_allclose(pick, summary["pick_from_rgb_xy_m"])
    commands = set()
    completed = set()
    for row in clicks:
        if "completion" in row:
            done = row["completion"]
            assert done["status"] == "completed" and done["command_id"] not in completed
            completed.add(done["command_id"])
            continue
        action, adm, response = row["action"], row["admission"], row["result"]
        assert (
            action["click"]
            and adm["status"] == "forwarded"
            and response["status"] in {"executing", "accepted"}
        )
        command = adm["command"]
        assert (
            action["action_id"] == response["command_id"] == command["command_id"]
            and command["via"] == "gui"
        )
        assert command["command_id"] not in commands
        commands.add(command["command_id"])
        x, y = action["x"], action["y"]
        hits = []
        for button in layout:
            x0, y0, w, h = button["rectangle"]
            if x0 <= x <= x0 + w and y0 <= y <= y0 + h:
                hits.append(button)
        assert (
            len(hits) == 1
            and hits[0]["label"] == row["label"]
            and hits[0]["button_id"] == action["button_id"]
        )
        b = grounding["buttons"][row["label"]]["response"]["answers"]["target"]["box"]
        np.testing.assert_allclose(
            [x, y], [(b["left"] + b["right"]) / 2, (b["top"] + b["bottom"]) / 2]
        )
    assert commands == completed
    assert len(commands) == summary["commands"]
    initial = np.array(rows[0]["block"])
    assert all(a["time"] < b["time"] for a, b in itertools.pairwise(rows))
    transfer = [r for r in rows if r["phase"] == "transfer"]
    final = [r for r in rows if r["phase"] == "settled"]
    fs = np.array([forces(r) for r in final])
    ft = np.array([forces(r) for r in transfer])
    pf = np.array([r["block"] for r in final])
    gap = np.linalg.norm(pf - np.array([r["tcp"] for r in final]), axis=1)
    target = np.array(summary["goal_xy_m"])
    result = {
        "commands_verified": len(commands),
        "phase_order": list(dict.fromkeys(r["phase"] for r in rows)),
        "pick_from_rgb_xy_m": pick.tolist(),
        "initial_rgb_xy_error_m": float(np.linalg.norm(initial[:2] - pick)),
        "transport_samples": len(transfer),
        "transport_duration_s": transfer[-1]["time"] - transfer[0]["time"],
        "transport_min_rise_m": min(r["block"][2] - initial[2] for r in transfer),
        "transport_min_bilateral_force_n": float(ft[:, :2].min()),
        "transport_max_floor_force_n": float(ft[:, 2].max()),
        "settled_samples": len(final),
        "settled_duration_s": final[-1]["time"] - final[0]["time"],
        "settled_min_floor_force_n": float(fs[:, 2].min()),
        "settled_max_finger_force_n": float(fs[:, :2].max()),
        "settled_min_tcp_separation_m": float(gap.min()),
        "settled_min_aperture_m": min(r["aperture"] for r in final),
        "settled_max_xy_error_m": float(
            np.linalg.norm(pf[:, :2] - target, axis=1).max()
        ),
        "settled_max_xyz_range_m": float(np.ptp(pf, axis=0).max()),
        "settled_max_height_m": float(pf[:, 2].max()),
        "orientation_final_wxyz": final[-1]["block_orientation_wxyz"],
    }
    # These diagnostics strengthen the run's declared success criteria.
    assert (
        result["transport_min_rise_m"] >= 0.05
        and result["transport_min_bilateral_force_n"] >= 0.1
    )
    assert (
        result["transport_max_floor_force_n"] < 0.05
        and result["settled_duration_s"] >= 0.4
    )
    assert (
        result["settled_min_floor_force_n"] >= 0.05
        and result["settled_max_finger_force_n"] < 0.01
    )
    assert (
        result["settled_min_tcp_separation_m"] > 0.06
        and result["settled_min_aperture_m"] > 0.065
    )
    assert (
        result["settled_max_xy_error_m"] < 0.015
        and result["settled_max_xyz_range_m"] < 0.001
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkout", type=Path)
    parser.add_argument("trial")
    args = parser.parse_args()
    folder = args.checkout / "validation/jev-gui-hand-2026-12-02" / args.trial
    out = Path(__file__).resolve().parent / f"aki_gui_{args.trial}.json"
    out.write_text(json.dumps(verify(folder, args.checkout), indent=2) + "\n")
