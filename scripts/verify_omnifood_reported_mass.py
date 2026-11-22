"""Independently verify the fixed archive sample, near-duplicate exclusions and reported errors."""
from collections import Counter
from hashlib import sha256
from zlib import crc32

import numpy as np
from PIL import Image

from audit_omnifood_reported_mass import DEST, splits, verify_protocol
from prepare_dishseg_pilot import ROOT, digest_file, write_json
from prepare_multidomain_mass import OUT, check_protocol, read, rgb_and_hash


def fingerprint(image):
    levels=np.asarray(image.convert("L").resize((9,8),Image.Resampling.LANCZOS))
    data=np.packbits(levels[:,:-1]>levels[:,1:],bitorder="little")
    return np.uint64(int.from_bytes(data.tobytes(),"little"))


def recompute():
    verify_protocol()
    selected=read(DEST/"selection.json")
    fetched=read(DEST/"available.json")
    result=read(DEST/"result.json")
    split=splits()["test"]
    if result["protocol_sha256"]!=digest_file(DEST/"protocol.json"):
        raise ValueError("Result differs from the frozen source")
    for meta,availability in zip(selected,fetched,strict=True):
        if any(availability[k]!=v for k,v in meta.items()) or abs(float(split[meta["id"]][0])-meta["actual"])>.001:
            raise ValueError("Selected test labels do not match authority")
    origins=check_protocol()
    bytes_seen={r["sha256"] for r in origins}
    local=np.asarray([fingerprint(rgb_and_hash(r)) for r in origins],dtype=np.uint64)
    accepted,review=[],[]
    admitted_hashes=[]
    for row in fetched:
        if "path" not in row:
            continue
        contents=(ROOT/row["path"]).read_bytes()
        if (len(contents)!=row["archive_member_bytes"] or crc32(contents)!=row["archive_crc32"]
                or sha256(contents).hexdigest()!=row["sha256"]):
            raise ValueError("Fetched JPEG bytes differ from frozen archive")
        raster=fingerprint(rgb_and_hash(row))
        within=any((int(raster)^value).bit_count()<=5 for value in admitted_hashes)
        local_near=bool(np.any(np.bitwise_count(local^raster)<=5))
        if row["sha256"] in bytes_seen or within or local_near:
            review.append({"id":row["id"],"exact":row["sha256"] in bytes_seen,
                           "near_previous_admitted_sample":within,"near_existing_benchmark":local_near})
        else:
            admitted_hashes.append(int(raster))
            bytes_seen.add(row["sha256"])
            accepted.append(row)
    if [r["id"] for r in review]!=result["overlap_ids"]:
        raise ValueError("The duplicate exclusions do not reproduce")
    for meta,row in zip(accepted,result["records"],strict=True):
        if any(row[k]!=v for k,v in meta.items()):
            raise ValueError("Model result does not match its exact input")
    matched=[r for r in result["records"] if r["located"]]
    checks=(("whole",result["records"],"whole_all"),("whole",matched,"whole_paired"),
            ("prior",matched,"old_crop_paired"),("candidate",matched,"new_crop_paired"))
    for name,rows,summary in checks:
        residual=np.array([r[name]-r["actual"] for r in rows])
        absolute=np.abs(residual)
        actual=[len(rows),absolute.mean(),np.median(absolute),np.quantile(absolute,.9),residual.mean()]
        recorded=[result[summary][key] for key in ("n","mae","median_ae","p90_ae","bias")]
        if not np.allclose(actual,recorded,rtol=1e-12):
            raise ValueError("Independent error metrics differ")
    radius=read(OUT/"calibration.json")["radius"]
    if sum(abs(r["candidate"]-r["actual"])<=radius*r["candidate"]**.5 for r in matched)!=result["pooled_frozen_range_hits"]:
        raise ValueError("The existing calibrated range readout differs")
    counts=Counter(r["num_components"] for r in accepted)
    write_json(DEST/"verification.json",{"passed":True,"selected":len(selected),"scored":len(accepted),
                 "located":len(matched),"scored_by_component_count":dict(counts),"exclusions":review,
                 "result_sha256":digest_file(DEST/"result.json")})
    print("Verified",len(selected),"archive members,",len(matched),"paired result rows; near-local",
          sum(r["near_existing_benchmark"] for r in review),"near-same-audit",
          sum(r["near_previous_admitted_sample"] for r in review),flush=True)


if __name__=="__main__":
    recompute()
