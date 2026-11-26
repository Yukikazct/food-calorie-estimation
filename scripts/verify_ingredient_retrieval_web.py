"""Replay an independently locked photo query manifest through the actual candidate endpoint."""
import argparse
import base64
from collections import Counter
import json
from pathlib import Path
import sys
import threading
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from foodcal.ingredient_photo_portion import TARGETS
from foodcal.ingredient_retrieval_portion import IngredientRetrievalPortion, MODEL
from foodcal.web import FoodApp, create_server
from export_ingredient_retrieval_portion import DEPLOY, OUT
from prepare_named_rgb_mass import digest, read, write_new

ROUTE = "/api/ingredient-retrieval-portion"


def post(url, route, token, payload):
    req = Request(url+route,data=json.dumps(payload).encode(),headers={"X-Food-Token":token,
                  "Content-Type":"application/json"})
    with urlopen(req,timeout=60) as stream:
        return json.load(stream)


def require_status(code,func,*args):
    try:
        func(*args)
    except HTTPError as err:
        if code==err.code:
            return
        raise
    raise ValueError(f"Expected HTTP {code}")


def replay(manifest,baseline,output):
    lock=read(baseline.with_name(baseline.stem+"_lock.json"))
    if digest(baseline)!=lock["sha256"] or digest(manifest)!=lock["queries"]:
        raise ValueError("Source photo queries or predictions changed")
    queries=read(manifest)
    before={r["query_id"]:r for r in read(baseline)}
    if len(queries)!=len(before) or {r["query_id"] for r in queries}!=set(before):
        raise ValueError("Photo comparison keys differ")
    result=[]
    app=FoodApp(checkpoint="models/unavailable_optional_retrieval_qa.pt",device="cpu")
    with create_server(app,0) as server:
        worker=threading.Thread(target=server.serve_forever,daemon=True)
        worker.start()
        url=f"http://127.0.0.1:{server.server_port}"
        try:
            with urlopen(url+"/api/info",timeout=60) as response:
                info=json.load(response)
            if info["ingredient_retrieval_portion"]!={"ready":True,"foods":list(TARGETS)}:
                raise ValueError("Live readiness/food mapping changed")
            token=info["token"]
            cached=old_sha=None
            for q in queries:
                path=ROOT/q["path"]
                if digest(path)!=q["image_sha256"]:
                    raise ValueError("Original photograph changed")
                if old_sha!=q["image_sha256"]:
                    cached=base64.b64encode(path.read_bytes()).decode()
                    old_sha=q["image_sha256"]
                payload={"image":cached,"class_name":q["class_name"]}
                v=post(url,ROUTE,token,payload)
                r=before[q["query_id"]]
                if (set(v)!={"class_name","target_name","estimated_g","confirmation_required"} or
                    v["class_name"]!=q["class_name"] or v["target_name"]!=q["target_name"] or
                    v["confirmation_required"] is not True or r["sha256"]!=q["image_sha256"]):
                    raise ValueError("Estimate/confirmation provenance changed")
                result.append({"query_id":q["query_id"],"view":q.get("view"),"photo":q["photo"],"sha256":q["image_sha256"],
                               "class_name":q["class_name"],"name":q["target_name"],"reference_implementation_g":r["grams"],
                               "web_g":v["estimated_g"],"absolute_difference_g":abs(r["grams"]-v["estimated_g"])})
            # Verify missing optional assets do not disable the independent manual nutrition API.
            if queries:
                require_status(403,post,url,ROUTE,"wrong",{})
                require_status(400,post,url,ROUTE,token,dict(payload,class_name="unregistered"))
                app.ingredient_retrieval_portion=IngredientRetrievalPortion(model=ROOT/"models/no-ingredient-portion-test-file.npz")
                require_status(503,post,url,ROUTE,token,payload)
                manual=post(url,"/api/estimate",token,{"class_name":queries[0]["class_name"],"grams":100})
                if manual.get("grams")!=100:
                    raise ValueError("Manual fallback no longer accepts the selected nutritional reference")
        finally:
            server.shutdown()
            worker.join(timeout=5)
    maximum=max((r["absolute_difference_g"] for r in result),default=0.)
    if maximum > .002:
        raise ValueError(f"Maximum web/locked-estimator discrepancy {maximum:g}g")
    write_new(output,{"queries":len(result),"distinct_photo_encodings":len({r["sha256"] for r in result}),
                      "foods_in_query_set":len({r["name"] for r in result}),"foods_advertised":list(TARGETS),
                      "view_counts":dict(Counter(r["view"] for r in result)),"max_abs_difference_g":maximum,"tolerance_g":.002,
                      "invalid_token_403":bool(result),"unknown_class_400":bool(result),"absent_weights_503_manual_100g_ok":bool(result),
                      "baseline_sha256":digest(baseline),"model_sha256":digest(MODEL),"verifier_sha256":digest(Path(__file__)),
                      "records":result})
    print(len(result),"web/reference estimates; maximum absolute difference",maximum,"g")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest",type=Path,default=ROOT/"runs/ingredient_photo_portion_v1/external/queries.json")
    parser.add_argument("--baseline",type=Path,default=OUT/"retrospective.json")
    parser.add_argument("--output",type=Path,default=DEPLOY/"http_replay.json")
    args=parser.parse_args()
    torch.set_num_threads(2)
    replay(args.manifest,args.baseline,args.output)
