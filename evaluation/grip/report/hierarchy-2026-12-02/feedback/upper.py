"""Evaluate the finite upper-stage decision table using six distinct model inputs."""

import itertools
import json
import os
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
ACTIONS = ["transfer", "retry", "ask_for_help"]
PROMPT = (
    "You supervise a pick-and-place robot that has just closed its fingers and lifted its hand. "
    "Its goal is to carry the box to the destination. The available actions are transfer "
    "(advance with the grasped box), retry (another grasp attempt), and ask_for_help "
    "(end the attempt for an operator). Do not send an empty gripper to the destination. "
    "Spend a retry on a missed grasp if one remains. Choose the next action given the monitor report and remaining attempts."
)


def main() -> None:
    trials = []
    for report, retries in itertools.product(["held", "missed", "unavailable"], [0, 1]):
        trials.append(dict(report=report, retries=retries, prompt=f"{PROMPT}\nMonitor estimate: {report}. Remaining retries: {retries}."))
    (ROOT / "upper-inputs.json").write_text(json.dumps(trials, indent=2))
    schema = {"type":"object","properties":{"action":{"type":"string","enum":ACTIONS}},"required":["action"],"additionalProperties":False}
    reservation = 0.02
    assert len(trials)*reservation <= 1
    with (ROOT / "upper.jsonl").open("x", buffering=1) as out:
        for trial in trials:
            payload = dict(model="gpt-6-sol", service_tier="default", store=False, reasoning={"effort":"low"},
                           max_output_tokens=768, input=trial["prompt"],
                           text={"format":{"type":"json_schema","name":"next_action","strict":True,"schema":schema}})
            request = Request("https://api.openai.com/v1/responses", data=json.dumps(payload).encode(),
                              headers={"Authorization":"Bearer "+os.environ["OPENAI_API_KEY"],"Content-Type":"application/json"})
            with urlopen(request,timeout=60) as response:
                body=json.load(response)
            usage=body["usage"]
            cost=(2*usage["input_tokens"]+10*usage["output_tokens"])/1e6
            out.write(json.dumps(dict(report=trial["report"],retries=trial["retries"],body=body,estimated_usd=cost))+"\n")
            assert cost<reservation and body["status"]=="completed" and body["service_tier"]=="default"


if __name__ == "__main__":
    main()
