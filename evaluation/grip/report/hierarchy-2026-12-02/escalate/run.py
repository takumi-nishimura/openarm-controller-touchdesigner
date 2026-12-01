"""Measure image-based escalation without supplying physical labels."""

import base64
import hashlib
import itertools
import json
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
FB = ROOT.parent / "feedback"
QUESTION = ("The gripper has closed on a tabletop object and its arm has lifted. "
            "Look at the final wrist-camera view. Determine whether the box is held off the support by the fingers (held), "
            "or the hand lifted without the box (missed).")
SCHEMA = {"type":"object","properties":{"outcome":{"type":"string","enum":["held","missed"]}},"required":["outcome"],"additionalProperties":False}


def run(row):
    image = (FB/"post"/(row["sample"]+".png")).read_bytes()
    assert hashlib.sha256(image).hexdigest() == row["sha256"]
    content = [{"type":"input_text","text":row["text"]},{"type":"input_image","image_url":"data:image/png;base64,"+base64.b64encode(image).decode()}]
    payload=dict(model="gpt-6-sol",service_tier="default",store=False,reasoning={"effort":"low"},
                 max_output_tokens=768,input=[{"role":"user","content":content}],
                 text={"format":{"type":"json_schema","name":"judgment","strict":True,"schema":SCHEMA}})
    req=Request("https://api.openai.com/v1/responses",data=json.dumps(payload).encode(),headers={"Authorization":"Bearer "+os.environ["OPENAI_API_KEY"],"Content-Type":"application/json"})
    start=time.monotonic()
    with urlopen(req,timeout=90) as res:
        body=json.load(res)
    cost=(2*body["usage"]["input_tokens"]+10*body["usage"]["output_tokens"])/1e6
    assert cost < .02 and body["service_tier"]=="default"
    return dict(sample=row["sample"],arm=row["arm"],duration_s=time.monotonic()-start,body=body,estimated_usd=cost)


def main():
    lower={r["sample"]:r for r in map(json.loads,(FB/"detections.jsonl").read_text().splitlines()) if r["order"]==0 and r["view"]=="post"}
    rows=[]
    for sid,arm in itertools.product(sorted(lower),["image","advice"]):
        d=lower[sid]
        answer=d["result"]["answers"]["result"]
        text=QUESTION
        if arm=="advice":
            text+=f" A local visual monitor estimates {answer['choice']} with held score {answer['probabilities']['held']:.6f} on a zero-to-one scale; the monitor may be mistaken."
        rows.append(dict(sample=sid,arm=arm,text=text,sha256=d["sha256"][0]))
    assert len(rows)==128
    random.Random(1207).shuffle(rows)
    (ROOT/"requests.json").write_text(json.dumps(rows,indent=2))
    with (ROOT/"responses.jsonl").open("x",buffering=1) as out, ThreadPoolExecutor(max_workers=4) as pool:
        for i in range(0,len(rows),4):
            for result in pool.map(run,rows[i:i+4]):
                out.write(json.dumps(result)+"\n")


if __name__ == "__main__":
    main()
