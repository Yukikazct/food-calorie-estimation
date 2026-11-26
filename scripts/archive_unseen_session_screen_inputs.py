"""Reconstruct the full local screening corpus and independently recheck its nearest stored visual matches."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import subprocess

import cv2
from screen_unseen_cafe2_product_sessions import OUT, ROOT, NEW_RAW, EXT, views


def main():
    lock=OUT/'input_lock.json'; result=json.loads(lock.read_bytes())
    selector=ROOT/'scripts/screen_unseen_cafe2_product_sessions.py'
    assert hashlib.sha256(selector.read_bytes()).hexdigest()==result['selector_sha256']
    # A commercial-report plot was created while the original fixed path list was being screened.
    # Use the signed selector's timestamp immediately before enumeration, not the later result-write time.
    cutoff=selector.stat().st_mtime
    candidates=json.loads((OUT/'candidate_inventory.json').read_bytes())['candidates_ranked']
    refs={r['photo']:views(ROOT/r['path'],r['image_sha256']) for r in candidates}
    listed=subprocess.check_output(['rg','--files','--no-ignore','--hidden','-0',*result['roots']],cwd=ROOT).decode().split('\0')
    paths=defaultdict(list); newer=[]; updated_during_or_after=[]
    for name in sorted(listed):
        path=ROOT/name
        if not name or path.suffix.lower() not in EXT or path.is_relative_to(NEW_RAW) or path.is_relative_to(OUT):continue
        st=path.stat()
        if st.st_birthtime>cutoff:
            newer.append(name);continue
        if st.st_mtime>cutoff: updated_during_or_after.append(name)
        paths[(st.st_dev,st.st_ino)].append(name)
    count=sum(len(v) for v in paths.values()); assert count==result['existing_photo_paths']
    nonphoto={r['path'] for r in result['non_raster_paths_by_file_signature']}
    def work(links):
        path=ROOT/links[0]; digest=hashlib.sha256(path.read_bytes()).hexdigest()
        if links[0] in nonphoto: return {'paths':links,'sha256':digest,'non_raster':True},{}
        v=views(path,digest); distances={k:[(a[j]^v[j]).bit_count() if a[j] is not None and v[j] is not None else 65
                                             for j in (2,3,4)] for k,a in refs.items()}
        return {'paths':links,'sha256':digest,'decoded_rgb_sha256':v[1],
                'full_center_foreground_dhash':[f'{x:016x}' if x is not None else None for x in v[2:]]},distances
    cv2.setNumThreads(1); closest={k:[None,None,None] for k in refs};valid=0
    file=OUT/'source_image_manifest.jsonl.gz'; tmp=file.with_suffix('.partial')
    # Stable gzip headers, with the original filename omitted for reproducible bytes.
    with tmp.open('wb') as raw, gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0,compresslevel=6) as zipped, ThreadPoolExecutor(max_workers=5) as pool:
        for row,dist in pool.map(work,paths.values()):
            zipped.write((json.dumps(row,ensure_ascii=False,separators=(',',':'))+'\n').encode())
            if not dist:continue
            valid+=1
            for t,values in dist.items():
                for j,d in enumerate(values):
                    c=closest[t][j]
                    if c is None or d<c['distance']:
                        closest[t][j]={'distance':d,'path':row['paths'][0],'sha256':row['sha256']}
    assert valid==result['unique_local_inodes_tested']
    for t,items in closest.items():
        assert [x['distance'] for x in items]==result['candidate_checks'][t]['nearest_original_dhash_full_center_foreground']
    tmp.replace(file)
    receipt={'source_lock_sha256':hashlib.sha256(lock.read_bytes()).hexdigest(),'replayed_local_paths':count,'replayed_decoded_rasters':valid,
             'numerically_identical_minimums_for_all_candidates':True,'nearest_full_center_foreground':closest,
             'manifest_gzip_sha256':hashlib.sha256(file.read_bytes()).hexdigest(),'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
             'checked_paths_at_selector_timestamp_utc':datetime.fromtimestamp(cutoff,timezone.utc).isoformat(),
             'newer_paths_ignored':newer,'previously_present_paths_with_later_modification':updated_during_or_after,'timing':'Retrospective replay of the original frozen counts and nearest Hamming distances. Each archive row stores all hard-link paths, source SHA-256, decoded RGB hash and three visual fingerprints.'}
    (OUT/'screen_corpus_receipt.json').write_text(json.dumps(receipt,indent=2,ensure_ascii=False)+'\n')
    print(count,valid,receipt['manifest_gzip_sha256'])


if __name__=='__main__': main()
