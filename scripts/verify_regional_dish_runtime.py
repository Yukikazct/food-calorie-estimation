"""Replay each frozen decision through a running regional gallery endpoint."""
import argparse
import base64
import json
from pathlib import Path
from statistics import median, quantiles
from tempfile import TemporaryDirectory
from time import perf_counter
from urllib.request import Request, urlopen

from foodcal.regional import MENU, read
from foodcal.regional_gallery import CONFIG as GALLERY_CONFIG
from foodcal.regional_lookup import CONFIG, RegionalLookup
from prepare_dishseg_pilot import ROOT, digest_file, write_json
from study_regional_dish_fusion import OUT


def verify(url):
    with urlopen(url.rstrip("/")+"/api/info",timeout=15) as response:
        info=json.load(response)
    status=info["regional_dish_lookup"]
    assert status["ready"] and status["model_version"]==2
    config=read(GALLERY_CONFIG)
    report=read(OUT/"export_verification.json")
    names={r["name"]:r.get("aliases",[]) for r in read(MENU)}
    assert report["model_sha256"]==digest_file(GALLERY_CONFIG)
    assert status["dish_names"]==list(names) and status["validation"]==config["validation"]
    assert info["instance"]["auxiliary_assets"]["regional_gallery_weights"]==config["gallery_sha256"]
    headers={"Content-Type":"application/json","X-Food-Token":info["token"]}
    elapsed=[]
    for role,rows in report["checked"].items():
        for photo in rows:
            image=ROOT/photo["path"]
            if digest_file(image)!=photo["sha256"]:
                raise ValueError("Runtime sample changed")
            image_data=base64.b64encode(image.read_bytes()).decode("ascii")
            request=Request(url.rstrip("/")+"/api/lookup-regional-dish", data=json.dumps({"image":image_data}).encode(),
                            headers=headers, method="POST")
            start=perf_counter()
            with urlopen(request,timeout=90) as response:
                result=json.load(response)
            elapsed.append(perf_counter()-start)
            expected={"target_scope":"dominant_regional_dish",
                      "candidates":[{"name":name,"aliases":names[name]} for name in photo["candidates"]]}
            if result!=expected:
                raise ValueError(f"{role} {photo['page']} differs from the exported decision: {result} / {expected}")
        print(role, len(rows), "matched", flush=True)
    with TemporaryDirectory() as directory:
        p=Path(directory)/"config.json"
        empty=RegionalLookup(gallery_path=p).info()
        p.write_bytes(GALLERY_CONFIG.read_bytes())
        p.with_name("gallery.npz").write_bytes(b"incomplete file")
        corrupt=RegionalLookup(gallery_path=p).info()
    for result in (empty,corrupt):
        assert result["ready"] and result["model_version"]==1 and result["validation"]==read(CONFIG)["held_out"]
    return {"model_version":2,"matches":{role:len(rows) for role,rows in report["checked"].items()},
            "requests":len(elapsed),"cold_seconds":elapsed[0],"warm_median_seconds":median(elapsed[1:]),
            "warm_p95_seconds":quantiles(elapsed[1:],n=20,method="inclusive")[18],
            "checked_v1_fallbacks":["optional_gallery_missing","optional_gallery_checksum_mismatch"],
            "package_sha256":report["model_sha256"],"passed":True}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url",default="http://127.0.0.1:8780/")
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    summary=verify(args.url)
    write_json(args.output,summary)
    print(json.dumps(summary),flush=True)
