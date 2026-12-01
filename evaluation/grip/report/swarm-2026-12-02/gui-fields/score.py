"""Score named-field and separate-scalar decisions against the numeric tolerance."""

import itertools
import json
from collections import Counter
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parent
    rows = [json.loads(line) for line in (root/'responses.jsonl').read_text().splitlines()]
    assert len(rows)==80 and not any(r['error'] for r in rows)
    choices = {(r['id'], r['arm'], r['order']):r['result']['answers']['button']['choice']=='within tolerance' for r in rows}
    summary = {}
    for arm in ('xy','yx','scalar'):
        counts = Counter()
        for x,y,order in itertools.product([-9.4,-8.6,8.6,9.4],[-9.4,-8.6,8.6,9.4],(0,1)):
            truth = max(abs(x),abs(y))<=9
            if arm=='scalar':
                accept = choices[f'x/{x}',arm,order] and choices[f'y/{y}',arm,order]
            else:
                accept = choices[f'{x}/{y}',arm,order]
            key = ('inside' if abs(x)<=9 else 'outside') + '_' + ('inside' if abs(y)<=9 else 'outside')
            counts[key+'_correct'] += accept==truth
            counts['correct'] += accept==truth
        summary[arm]=counts
    summary['flips_when_reordered']=sum(choices[r['id'],'yx',r['order']]!=choices[r['id'],'xy',r['order']] for r in rows if r['arm']=='xy')
    print(json.dumps(summary,indent=2))


if __name__ == '__main__':
    main()
