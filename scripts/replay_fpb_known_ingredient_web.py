"""Query the real known-ingredient HTTP route on the complete frozen image grid."""
import argparse
import base64
import json
import math
from pathlib import Path
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from prepare_fpb_known_ingredient_web import OUT, ROOT, digest, read, write


def predict(url):
    protocol = read(OUT/"protocol.json")
    assert all(digest(ROOT/k) == v for k,v in protocol["locked"].items())
    source = read(OUT/"image_inputs.json")
    with urlopen(url+"/api/info", timeout=20) as stream:
        info = json.load(stream)
    assert info["ingredient_photo_portion"]["ready"] and set(info["ingredient_photo_portion"]["foods"]) == set(protocol["all_16_product_targets"])
    journal = OUT/"web.jsonl"
    records = [json.loads(line) for line in journal.read_text().splitlines()] if journal.is_file() else []
    jobs = [(r,m) for r in source for m in protocol["mapped"]]
    assert [(r["image_sha256"],r["class_name"]) for r in records] == [(r["sha256"],m["class_name"]) for r,m in jobs[:len(records)]]
    last = None
    with journal.open("a") as output:
        for i,(r,m) in enumerate(jobs[len(records):],len(records)+1):
            if last != r["sha256"]:
                path = ROOT/r["path"]
                assert digest(path) == r["sha256"]
                image = base64.b64encode(path.read_bytes()).decode("ascii")
                last = r["sha256"]
            data = json.dumps({"image":image,"class_name":m["class_name"]}).encode()
            request = Request(url+"/api/ingredient-photo-portion",data,headers={"Content-Type":"application/json","X-Food-Token":info["token"]})
            result = {"image_sha256":r["sha256"],"class_name":m["class_name"],"target":m["target_name"]}
            start = time.monotonic()
            try:
                with urlopen(request,timeout=90) as stream:
                    response = json.load(stream)
                    result["status"] = stream.status
                grams = response.get("estimated_g")
                if not (response.get("class_name") == m["class_name"] and response.get("target_name") == m["target_name"]
                        and response.get("confirmation_required") is True and isinstance(grams,(float,int)) and math.isfinite(grams) and 0 < grams <= 5000):
                    raise ValueError("Invalid model response")
                result["response"] = response
            except HTTPError as exc:
                result["status"] = exc.code
                result["error"] = exc.read().decode(errors="replace")
            except (TimeoutError,URLError,ValueError) as exc:
                result["error"] = str(exc)
            result["elapsed_s"] = round(time.monotonic()-start,4)
            output.write(json.dumps(result,ensure_ascii=False,allow_nan=False)+"\n")
            output.flush()
            if i % 80 == 0 or i == len(jobs):
                print("HTTP",i,"/",len(jobs),flush=True)
    records = [json.loads(line) for line in journal.read_text().splitlines()]
    assert len(records) == len(jobs)
    write(OUT/"web_lock.json",{"protocol":digest(OUT/"protocol.json"),"replay":digest(Path(__file__)),
          "http_journal":digest(journal),"rows":len(records),"valid_responses":sum("response" in r for r in records)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url",default="http://127.0.0.1:8802")
    predict(parser.parse_args().url.rstrip("/"))
