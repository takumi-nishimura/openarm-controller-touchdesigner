"""Score crossed poses using the physics oracle and the frozen development threshold."""

import collections
import json
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parent
    rows = json.loads((root / 'oracle.json').read_text())
    answers = {r['sample']: r for r in map(json.loads,(root/'responses.jsonl').read_text().splitlines())}
    assert len(rows) == len(answers) == 64
    blocks = collections.defaultdict(dict)
    cells = collections.defaultdict(collections.Counter)
    for row in rows:
        x, z = row['x'],row['z']
        label = row['oracle']['label']
        assert label in (0,1) and row['visibility']['visible']
        score = answers[row['sample']]['probabilities']['close']
        blocks[row['group']][x,z] = label,score
        cell = cells[str((x,z))]
        cell['physical_success'] += label
        cell['accepted_success'] += label and score>=0.5696430902105154
        cell['accepted_failure'] += not label and score>=0.5696430902105154
    contrasts = {'front_at_5':((-22,5),(-34,5)), 'front_at_minus6':((-22,-6),(-34,-6)), 'height_at_minus22':((-22,5),(-22,-6)), 'height_at_minus34':((-34,5),(-34,-6)), 'old_diagonal':((-22,5),(-34,-6))}
    counts = collections.defaultdict(collections.Counter)
    top = chance = 0
    for block in blocks.values():
        for key,(a,b) in contrasts.items():
            al, ap = block[a]
            bl, bp = block[b]
            sign = (al-bl)*(ap-bp)
            counts[key]['same_label' if al==bl else 'win' if sign>0 else 'loss' if sign<0 else 'tie'] += 1
        max_score = max(score for label,score in block.values())
        top_labels = [label for label,score in block.values() if score == max_score]
        top += sum(top_labels)/len(top_labels)
        chance += sum(label for label,score in block.values())/len(block)
    summary = dict(groups=len(blocks),cells=cells,contrasts=counts,top_success=top,uniform_expected_success=chance)
    print(json.dumps(summary,indent=2))


if __name__ == '__main__':
    main()
