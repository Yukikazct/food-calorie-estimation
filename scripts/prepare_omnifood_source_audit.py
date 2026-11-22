"""Read verified OmniFood8K metadata without downloading the entire research ZIP."""
import argparse
from hashlib import sha256
from pathlib import Path
from time import sleep
from zipfile import ZipFile

import requests

from fetch_dfood_portion_images import CachedRanges, save
from prepare_dishseg_pilot import ROOT, digest_file, write_json

URL = "https://drive.usercontent.google.com/download"
FILE_ID = "1tUIa1jXMLxRGLyex_jVkmqmHneIMU0wG"
SIZE, DIRECTORY = 2731585789, 2724976959
DIRECTORY_SHA = "db7f947bbe8414eded31b7092fd66ab3be03c9590b5489f4f259e929c46fe0f0"
RAW = ROOT/"data/raw/omnifood8k_source_v1"
RUN = ROOT/"runs/chinese_portion_study_v2/omnifood_source"
METADATA = ("ReadMe.txt","8k-result.xlsx","ingred-nutrition.xlsx","Recipe/Recipe-CN.txt",
            "Recipe/Recipe-EN.txt","train_new333.txt","test_new333.txt")


def get(start, stop):
    headers={"Range":f"bytes={start}-{stop-1}","Accept-Encoding":"identity"}
    query={"id":FILE_ID,"export":"download","confirm":"t","part":start}
    for attempt in range(4):
        try:
            with requests.get(URL,params=query,headers=headers,timeout=(9,45)) as resp:
                if (resp.status_code!=206 or resp.headers.get("Content-Range")!=f"bytes {start}-{stop-1}/{SIZE}"
                        or len(resp.content)!=stop-start):
                    raise ValueError("Archive responded with a different byte range")
                return resp.content
        except (requests.RequestException,ValueError):
            if attempt==3:
                raise RuntimeError(f"Official archive unavailable at {start}:{stop}") from None
            sleep(2**attempt)


def directory():
    path=RAW/"directory.bin"
    if path.is_file():
        data=path.read_bytes()
    else:
        data=get(DIRECTORY,SIZE)
    if sha256(data).hexdigest()!=DIRECTORY_SHA:
        raise ValueError("Official directory digest changed")
    if not path.is_file():
        save(path,data)
    with ZipFile(CachedRanges({DIRECTORY:data},SIZE)) as archive:
        entries=sorted(archive.infolist(),key=lambda x:x.header_offset)
    end={m.filename:(entries[i+1].header_offset if i+1<len(entries) else DIRECTORY) for i,m in enumerate(entries)}
    return data, {m.filename:m for m in entries}, end


def extract(name, where, data, index, end):
    entry=index[name]
    block=get(entry.header_offset,end[name])
    with ZipFile(CachedRanges({DIRECTORY:data,entry.header_offset:block},SIZE)) as archive:
        payload=archive.read(name)  # ZipFile verifies member length and CRC.
    save(where,payload)
    return {"member":name,"bytes":len(payload),"sha256":digest_file(where),"path":str(where.relative_to(ROOT))}


def metadata():
    RAW.mkdir(parents=True,exist_ok=True)
    RUN.mkdir(parents=True,exist_ok=True)
    data,index,end=directory()
    rows=[]
    for name in METADATA:
        rows.append(extract("0-OminiFood8k/"+name,RAW/Path(name).name,data,index,end))
    write_json(RUN/"sources.json",{"archive":f"https://drive.google.com/file/d/{FILE_ID}/view",
               "archive_bytes":SIZE,"directory_sha256":DIRECTORY_SHA,"members":len(index),"files":rows,
               "license":"CC BY-NC 4.0 according to the official OmniFood8K repository"})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    metadata()
