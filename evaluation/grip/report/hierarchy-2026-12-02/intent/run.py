"""Connect an instruction-level planner to local visual predicates and grasp scores."""

import argparse
import hashlib
import json
import os
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parents[1] / "swarm-2026-12-02/appearance"
TASKS = {"warm":"Select a grasp for the warm-colored part. Leave the cool-colored part for the next order.",
         "cool":"Select a grasp for the cool-colored part. Leave the warm-colored part for the next order."}
LETTERS = "ABCD"


def read(path):
    return list(map(json.loads,path.read_text().splitlines()))


def emit(name, obj):
    (ROOT/name).write_text(json.dumps(obj,indent=2)+"\n")


def upper(text, schema):
    payload = dict(model="gpt-6-sol",service_tier="default",store=False,reasoning={"effort":"low"},max_output_tokens=512,
                   input=text,text={"format":{"type":"json_schema","name":"decision","strict":True,"schema":schema}})
    request = Request("https://api.openai.com/v1/responses",data=json.dumps(payload).encode(),headers={"Authorization":"Bearer "+os.environ["OPENAI_API_KEY"],"Content-Type":"application/json"})
    with urlopen(request,timeout=60) as resp:
        body=json.load(resp)
    cost = (2*body["usage"]["input_tokens"]+10*body["usage"]["output_tokens"])/1e6
    assert cost < .02 and body["status"]=="completed" and body["service_tier"]=="default"
    result = json.loads(next(c["text"] for m in body["output"] if m["type"]=="message" for c in m["content"] if c["type"]=="output_text"))
    return dict(prompt=text, schema=schema,result=result,body=body,estimated_usd=cost)


def schema(fields):
    return {"type":"object","properties":{k:{"type":"string","enum":v} for k,v in fields.items()},"required":list(fields),"additionalProperties":False}


def prepare():
    rng=random.Random(1208)
    images=json.loads((SOURCE/"images.json").read_text())
    groups=sorted({r["group"] for r in images})
    menus=[]
    for a,b in zip(groups[::2],groups[1::2],strict=True):
        colors=["original","blue"]
        rng.shuffle(colors)
        choices=[r for r in images if (r["group"],r["color"]) in {(a,colors[0]),(b,colors[1])}]
        assert len(choices)==4
        rng.shuffle(choices)
        menus.append(choices)
    emit("menus.json",menus)
    plans={}
    for name,instruction in TASKS.items():
        plans[name]=upper(instruction+" You are compiling a reusable plan for successful lifting. Available modules are a hue detector (orange/blue), and a pose judge supplying higher scores for poses estimated more likely to hold. Specify which hue to admit and how to order admissible grasp poses.",schema({"hue":["orange","blue","any"],"rank":["highest_hold_score","first_available"]}))
        emit("plans.json",plans)


def perceive():
    from evaluation.grip.benchmark import ImageInput
    from evaluation.grip.cuda_decisions import load_cuda_model

    model=load_cuda_model("d1-2b")
    emit("runtime.json",model.settings)
    q={"hue":{"type":"choice","instructions":"What color is the target box between or near the two gripper fingers in this wrist-camera image?","criteria":{"orange":"The target box is orange or rust-colored.","blue":"The target box is blue."}}}
    emit("question.json",q)
    with (ROOT/"hues.jsonl").open("x",buffering=1) as out:
        for menu in json.loads((ROOT/"menus.json").read_bytes()):
            for r in menu:
                data=(SOURCE/r["color"]/(r["sample"]+".png")).read_bytes()
                assert hashlib.sha256(data).hexdigest()==r["sha256"]
                result=model.predict(q,[ImageInput(data)])
                out.write(json.dumps(dict(sha256=r["sha256"],result=result))+"\n")


def choose():
    hues={r["sha256"]:r["result"]["answers"]["hue"]["choice"] for r in read(ROOT/"hues.jsonl")}
    scores={r["sha256"]:r["probabilities"]["close"] for r in read(SOURCE/"responses.jsonl")}
    rows=[]
    for i,menu in enumerate(json.loads((ROOT/"menus.json").read_bytes())):
        obs={k:dict(hue=hues[r["sha256"]],hold_score=round(scores[r["sha256"]],8)) for k,r in zip(LETTERS,menu,strict=True)}
        for key,task in TASKS.items():
            text=task+" Your task is to lift the requested part. You receive local estimates of hue and relative graspability for four poses, with higher hold scores favoring success. Select one pose.\n"+json.dumps(obs)
            rows.append((i,key,text))
    random.Random(1208).shuffle(rows)
    def decide(item):
        i,key,text=item
        return dict(menu=i,task=key,**upper(text,schema({"choice":list(LETTERS)})))
    with (ROOT/"choices.jsonl").open("x",buffering=1) as out, ThreadPoolExecutor(max_workers=4) as pool:
        for i in range(0,len(rows),4):
            for result in pool.map(decide,rows[i:i+4]):
                out.write(json.dumps(result)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("phase",choices=["prepare","perceive","choose"])
    phase=parser.parse_args().phase
    {"prepare":prepare,"perceive":perceive,"choose":choose}[phase]()
