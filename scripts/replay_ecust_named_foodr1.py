"""Run released Food-R1 on the predeclared target and 25 mm reference queries."""
import argparse
import json
from pathlib import Path

from prepare_named_rgb_mass import ROOT,digest,read,write_new
from study_ecust_auto_coin import OUT, check
from study_named_mass_ensemble import load_public,predict_public,OUT as PUBLIC_SETTINGS


def run():
    jobs=check()
    jobs=[j for role in ("val","test") for j in jobs if j["role"]==role]
    spec=read(PUBLIC_SETTINGS/"protocol.json")
    protocol={"count":len(jobs),"ordered_queries":[j["query_id"] for j in jobs],"weights":"zy12123/Food-R1, original BF16",
              "information":"The 25mm diameter sentence is identical on all internal comparison queries. User-specified name, single original photo, no boxes or weights.",
              "source_sha256":{str(p.relative_to(ROOT)):digest(p) for p in (Path(__file__),OUT/"queries.json",OUT/"protocol.json",PUBLIC_SETTINGS/"protocol.json")}}
    plan=OUT/"public_protocol.json"
    if not plan.exists():write_new(plan,protocol)
    elif read(plan)!=protocol: raise ValueError("Public comparison changed")
    journal=OUT/"food_r1.jsonl"
    prior=[json.loads(line) for line in journal.read_text().splitlines()] if journal.exists() else []
    if [r["query_id"] for r in prior]!=[r["query_id"] for r in jobs[:len(prior)]]:
        raise ValueError("Public comparison rows changed")
    if len(prior)<len(jobs):
        model,processor,mx=load_public()
        with journal.open("a") as stream:
            for i,job in enumerate(jobs[len(prior):],len(prior)+1):
                if job["role"]=="test" and not (OUT/"selection.json").is_file():
                    raise ValueError("Freeze training selection before final-role photo inference")
                result=predict_public(job,model,processor,mx,spec)
                result.update(role=job["role"],photo=job["photo"],group=job["group"],target_name=job["target_name"],image_sha256=job["image_sha256"])
                stream.write(json.dumps(result,allow_nan=False)+"\n");stream.flush()
                if i%10==0 or i==len(jobs):print("Published comparator",i,"/",len(jobs),flush=True)
    write_new(OUT/"public_lock.json",{"source_sha256":digest(journal),"protocol_sha256":digest(plan),"queries":len(jobs)})


if __name__=="__main__":
    run()
