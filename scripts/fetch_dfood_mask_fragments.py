"""Recover selected official Seg ZIP members by checked, resumable byte ranges."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import Counter
from pathlib import Path
import time

import requests

from prepare_dfood_weighed_masks import (
    ARCHIVE_BYTES, HTTP, OUT, VERIFIED, URL, cached_block, extract,
    load_member, read, save, setup,
)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--roles",nargs="+",required=True)
    p.add_argument("--kib",type=int,default=48);p.add_argument("--workers",type=int,default=6)
    args=p.parse_args()
    if not 8<=args.kib<=256 or not 1<=args.workers<=12:p.error("Choose bounded ranges/workers")
    _,images,masks,stops=setup()
    cohort=read(OUT/"candidates.json")["cohort"]
    fragments=VERIFIED/"fragments";fragments.mkdir(exist_ok=True)
    plan={}; jobs={}
    ordered=sorted((r for r in cohort if r["role"] in args.roles and not (OUT/"verified"/(r["seg"]+".json")).exists()),
                   key=lambda r:(r["group"],r["seg"]))
    for row in ordered:
        for z in (images[row["seg"]],masks[row["seg"]]):
            try:load_member(z,stops,False);continue
            except FileNotFoundError:pass
            start=z.header_offset;end=stops[z.filename]
            spans=[]
            for a in range(start,end,args.kib*1024):
                b=min(end,a+args.kib*1024)
                file=fragments/f"{a}-{b}.bin"
                if not file.exists():
                    local=cached_block(a,b)
                    if local is not None:save(file,local)
                    else:jobs[a,b]=file
                spans.append(file)
            plan[z.filename]=(z,spans)
    print("missing fragments",len(jobs),"members",len(plan),flush=True)
    def task(desc):
        (a,b),file=desc
        if file.exists():return
        if not hasattr(HTTP,"session"): HTTP.session=requests.Session()
        expected=f"bytes {a}-{b-1}/{ARCHIVE_BYTES}"
        with HTTP.session.get(URL,headers={"Range":f"bytes={a}-{b-1}","Accept-Encoding":"identity",
                                           "Referer":"https://www.scidb.cn/"},
                              timeout=(7,35),stream=True) as resp:
            if resp.status_code!=206 or resp.headers.get("Content-Range")!=expected:
                raise ValueError(f"HTTP {resp.status_code}")
            data=resp.raw.read(b-a+1)
        if len(data)!=b-a: raise ValueError("Invalid range length")
        save(file,data)
    def materialize():
        complete=[]
        for name,(z,spans) in plan.items():
            if not all(path.is_file() for path in spans):continue
            block=b"".join(path.read_bytes() for path in spans)
            raw=extract(z,block)
            save(VERIFIED/("seg-"+str(z.header_offset)+".png"),raw)
            complete.append(name)
        for name in complete: del plan[name]
        return complete
    materialize()
    errors=Counter();done=0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        pending={pool.submit(task,j):j for j in jobs.items()}
        for job in as_completed(pending):
            try:job.result();done+=1
            except (requests.RequestException,ValueError,OSError) as e: errors[type(e).__name__]+=1
            if done and done%4==0 and (new:=materialize()):
                print("completed members",len(new),"remaining",len(plan),"fragments fetched",done,flush=True)
    materialize()
    print("completed fragments",done,"errors",dict(errors),"incomplete members",len(plan),flush=True)


if __name__=="__main__":main()
