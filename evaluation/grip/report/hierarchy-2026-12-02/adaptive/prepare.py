"""Freeze all factor levels, matched states and scalar Jev prompts before inference."""

import itertools
import json
from pathlib import Path

here = Path(__file__).resolve().parent
values = [-10.3, -9.1, -8.9, -7.7, 7.7, 8.9, 9.1, 10.3]
states = list(itertools.product(values, repeat=2))
(here / "states.json").write_text(json.dumps(states, indent=2) + "\n")
question = {
    "type": "choice",
    "instructions": "Is this horizontal offset acceptable? Its absolute value must be within 9 mm.",
    "criteria": {"within tolerance": "", "outside tolerance": ""},
}
requests = [
    {
        "id": f"{axis}/{value}",
        "arm": "scalar",
        "order": 0,
        "request": {
            "state": json.dumps(
                {f"goal_minus_block_{axis}_mm": value}, separators=(",", ":")
            ),
            "questions": {"button": question},
        },
    }
    for axis, value in itertools.product("xy", values)
]
(here / "requests.json").write_text(json.dumps(requests, indent=2) + "\n")
