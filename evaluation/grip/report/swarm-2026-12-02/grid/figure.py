"""Show all four poses from the first preregistered placement with physical outcomes."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image


def main() -> None:
    root = Path(__file__).resolve().parent
    rows = json.loads((root / 'oracle.json').read_text())
    scores = {row['sample']: row['probabilities']['close'] for row in map(json.loads, (root / 'responses.jsonl').read_text().splitlines())}
    fig, axes = plt.subplots(2,2, figsize=(8,5.4))
    for row in (r for r in rows if r['group'] == 0):
        ax = axes[[5,-6].index(row['z']), [-22,-34].index(row['x'])]
        ax.imshow(Image.open(root/'original'/(row['sample']+'.png')))
        outcome = 'Held' if row['oracle']['label'] else 'Missed'
        ax.set_title(f"{outcome}   |   d1 close score {scores[row['sample']]:.3f}",fontsize=11)
        ax.set_xticks([])
        ax.set_yticks([])
        if row['x'] == -22:
            ax.set_ylabel(f"z = {row['z']:+} mm")
        if row['z'] == -6:
            ax.set_xlabel(f"x = {row['x']} mm")
    fig.suptitle("Wrist views at one box placement",fontsize=15)
    fig.tight_layout()
    fig.savefig(root/'four-poses.png',dpi=130)
    plt.close(fig)


if __name__ == '__main__':
    main()
