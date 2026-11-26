"""Summarize sealed local open-food coverage on the unlabelled photographs; no paper answer file is read."""
from collections import Counter
from pathlib import Path
import sys

from replay_market_open_web import METHODS, OUT, RULES, digest, read, write


def summarize(output):
    lock=read(output/"lock.json")
    inputs=read(output/"blind_inputs.json")
    assert digest(output/"protocol.json")==lock["protocol_sha256"]
    assert digest(output/"blind_inputs.json")==lock["inputs_sha256"]
    photos=inputs["photos"]
    assert [r["case_id"] for r in photos]==list(lock["case_sha256"])
    total=Counter(); reasons=Counter(); arms={r+"/"+m:Counter() for r in RULES for m in METHODS}; report=[]
    for r in photos:
        path=output/"cases"/(r["case_id"]+".json")
        assert digest(path)==lock["case_sha256"][r["case_id"]]
        case=read(path); assert case["image_sha256"]==r["sha256"]
        d=case.get("detection_call",{})
        regions=case["regions"]
        total.update(cases=1,upload_failures=bool(case.get("upload_error")),detect_http_errors=d.get("http_status",200)!=200,
                     detect_ui_timeout=d.get("within_browser_timeout",True) is False,open_regions=len(regions),
                     cases_without_open_regions=not regions)
        table={"id":r["case_id"],"source_sha256":r["sha256"],"open_names":[z["detection"]["detected_name"] for z in regions],
               "candidates":[],"arms":{}}
        for z in regions:
            region=z["detection"]
            ids=z["candidate_entry_ids"]
            mass=region.get("mass_estimate")
            stop=("no_fpb_match" if not mass else "incomplete_fusion_authority" if not z["unique_fusion_key"]
                  else "missing_exact_nutrition" if not ids else "ambiguous_nutrition_entries" if len(ids)>1
                  else "failed_single_source_fusion" if not z.get("fusion_call",{}).get("data",{}).get("estimated_g")
                  else "unique_sourced_fusion")
            reasons[stop]+=1
            total.update(fpb_name_and_box_matches=bool(mass),fusion_authorities=bool(z["unique_fusion_key"]),
                         uniquely_named_nutrition_entry=len(ids)==1)
            table["candidates"].append({"name":region["detected_name"],"bbox":region["bbox"],"fpb_match":bool(mass),
                                       "matched_fpb_class":(mass or {}).get("source_class"),
                                       "original_grams":(mass or {}).get("grams_estimate"),"nutrition_entry_ids":ids,
                                       "fusion_grams":z.get("fusion_call",{}).get("data",{}).get("estimated_g"),
                                       "strict_gate":stop})
        for key in arms:
            value=case["meals"].get(key,{}).get("summary",{"state":"no_output","included":0,"scalar_kcal":None})
            table["arms"][key]=value
            arms[key][value["state"]]+=1
            if value["state"]=="candidate_complete" and value["scalar_kcal"] is not None:
                arms[key]["candidate_complete_scalar"]+=1
        report.append(table)
    for a in arms.values():
        assert sum(a[c] for c in ("no_output","partial","candidate_complete"))==len(photos)
    result={"protocol_sha256":lock["protocol_sha256"],"inputs_sha256":lock["inputs_sha256"],"case_lock_sha256":digest(output/"lock.json"),
            "totals":dict(total),"first_endpoint_gate_per_open_candidate":dict(reasons),"arms":{k:dict(v) for k,v in arms.items()},
            "ground_truth_status":"No published menu/intake/calories or app outcomes were opened. Candidate-complete is only over visible returned candidates.",
            "cases":report}
    write(output/"blind_coverage.json",result)
    print(dict(total),dict(reasons),{k:dict(v) for k,v in arms.items()},flush=True)


if __name__=="__main__":
    summarize(Path(sys.argv[1]) if len(sys.argv)>1 else OUT)
