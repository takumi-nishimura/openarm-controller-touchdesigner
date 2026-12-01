"""Show the same camera before and after two physical outcomes at one placement."""

import json
from pathlib import Path
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).resolve().parent


def main() -> None:
    grid = ROOT.parents[1] / "swarm-2026-12-02/grid"
    cases = [r for r in json.loads((grid/"oracle.json").read_bytes()) if r["group"]==0 and r["z"]==5]
    fig, axes = plt.subplots(2,2,figsize=(8,5.2))
    for i,row in enumerate(cases):
        for j,folder in enumerate((grid/"original",ROOT/"post")):
            ax=axes[i,j]
            ax.imshow(Image.open(folder/(row["sample"]+".png")))
            ax.set_xticks([])
            ax.set_yticks([])
            if i==0:
                ax.set_title(["Before closing","After lift and hold"][j])
            if j==0:
                ax.set_ylabel("Held" if row["oracle"]["label"] else "Missed")
    fig.tight_layout()
    fig.savefig(ROOT/"before-after.png",dpi=130)
    plt.close(fig)


if __name__=="__main__":
    main()
