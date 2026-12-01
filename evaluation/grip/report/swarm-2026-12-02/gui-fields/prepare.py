"""Prepare crossed fields with explicit units and balanced choice order."""

import itertools
import json
import random
from pathlib import Path

prior = json.loads(Path('../gui/requests.json').read_text())
question = next(r['request']['questions']['button'] for r in prior if r['arm']=='xy' and r['order']==0)
values = [-9.4,-8.6,8.6,9.4]
rows = []


def append(arm, identifier, values_by_axis, single=False):
    for order in (0,1):
        q = dict(question)
        if single:
            q['instructions'] = 'Is this horizontal offset acceptable? Its absolute value must be within 9 mm.'
        q['criteria'] = dict(list(question['criteria'].items())[::(-1 if order else 1)])
        state = {f'goal_minus_block_{axis}_mm': value for axis,value in values_by_axis}
        rows.append(dict(id=identifier,arm=arm,order=order,request=dict(state=json.dumps(state,separators=(',',':')),questions={'button':q})))


for x,y in itertools.product(values,repeat=2):
    append('xy',f'{x}/{y}',[('x',x),('y',y)])
    append('yx',f'{x}/{y}',[('y',y),('x',x)])
for axis,v in itertools.product('xy',values):
    append('scalar',f'{axis}/{v}',[(axis,v)],True)
random.Random(1204).shuffle(rows)
Path('requests.json').write_text(json.dumps(rows,indent=2))
