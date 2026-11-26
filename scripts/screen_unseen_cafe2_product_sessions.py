"""Find untouched Cafe2 sessions for a frozen, known-name RGB challenge; do not emit reference grams."""
import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from prepare_nutrition5k_cafe2_named import inputs, source_parts, weighed_fingerprint, rank, views, overlap
from prepare_nutrition5k_mass import PREFIX, verify_object, download_object

OUT = ROOT / 'runs/ingredient_photo_portion_v1/unseen_sessions'
NEW_RAW = ROOT / 'data/raw/nutrition5k_independent_named_session_v1'
OLD = ROOT / 'runs/nutrition5k_cafe2_external_v1'
EXTERNAL = ROOT / 'runs/ingredient_photo_portion_v1/external'
ROOTS = ('data/raw', 'data/processed', 'runs', 'foodcal/static', 'docs', 'reports', 'paper', 'tests')
EXT = {'.jpeg','.jpg','.png','.webp','.tiff','.tif','.bmp'}


def read(p): return json.loads(p.read_bytes())


def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()


def save(p,obj):
    raw = json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False) + '\n'
    if p.exists() and p.read_text() != raw:
        raise ValueError(f'Changed frozen output {p.name}')
    if not p.exists(): p.write_text(raw)


def inventory():
    plan = read(OUT / 'protocol.json')
    for p, expected in plan['hashes'].items():
        if sha(ROOT / p) != expected: raise ValueError('Protocol changed: ' + p)
    rec, foods, objects, groups = inputs()
    old_groups = {r['group'] for r in read(OLD / 'photos.json')}
    mapping = {v:k for k,v in read(EXTERNAL/'protocol.json')['mapping'].items()}
    allc2 = {p for p,r in rec.items() if r[0] == 2}
    remaining = sorted(p for p in allc2 if groups[p] not in old_groups)
    if len(remaining) == 0: raise ValueError('Unexpected empty starting population')
    # Search literal IDs throughout current project output. Our own artifacts are excluded from the self-audit.
    with tempfile.NamedTemporaryFile(mode='w+') as f:
        f.write('\n'.join(remaining)+'\n');f.flush()
        args=['rg','--files-with-matches','--no-ignore','--hidden','-F','-f',f.name,'-g','*.json','-g','*.jsonl',
              '-g','*.csv','-g','*.tsv','-g','*.md','-g','!**/ingredient_photo_portion_v1/unseen_sessions/**', 'runs','data/processed','docs']
        scan=subprocess.run(args,cwd=ROOT,stdout=subprocess.PIPE,text=True)
    if scan.returncode not in (0,1): raise RuntimeError('Prior-use search failed')
    prior_files=sorted(scan.stdout.splitlines())
    if prior_files: raise ValueError('Manual provenance review required for prior-use matches: '+str(prior_files))
    def date(p): return datetime.fromtimestamp(int(p[5:]),timezone.utc).date().isoformat()
    # Stronger than used-data-only: compare against every source Cafe1 row plus every scan of the previous 48 Cafe2 sessions.
    signatures=defaultdict(set)
    for p,r in rec.items():
        if r[0] == 2 and groups[p] not in old_groups: continue
        ps=source_parts(r[2],foods)
        for k in range(1,len(ps)+1): signatures[weighed_fingerprint(ps[:k])].add(date(p))
    rows=[]; counters=Counter(); sessions=defaultdict(lambda:Counter())
    for p in remaining:
        g=groups[p];sessions[g]['scans']+=1; counters['scans']+=1
        name=PREFIX+'imagery/realsense_overhead/'+p+'/rgb.png'
        if name not in objects:
            sessions[g]['no_published_overhead']+=1; counters['no_published_overhead']+=1;continue
        sessions[g]['published_overhead']+=1;counters['published_overhead']+=1
        ps=source_parts(rec[p][2],foods); total=Decimal(rec[p][2][2]); names={n for _,n,_,_ in ps if n in mapping}
        if not names:
            sessions[g]['no_supported_positive']+=1;counters['no_supported_positive']+=1;continue
        if len({x[0] for x in ps}) != len(ps) or len({x[1] for x in ps}) != len(ps) or total <= 0 or abs(sum(v[2] for v in ps)-total)>max(Decimal(1),Decimal('.02')*total):
            sessions[g]['invalid_whole_record']+=1;counters['invalid_whole_record']+=1;continue
        if any((sig:=weighed_fingerprint(ps[:k])) in signatures and (k>=2 or date(p) in signatures[sig]) for k in range(1,len(ps)+1)):
            counters['possible_same_measured_plate']+=1;continue
        obj=objects[name];path=download_object(obj,NEW_RAW)
        if not verify_object(path,obj): raise ValueError('Google checksum mismatch')
        rows.append({'photo':p,'group':g,'path':str(path.relative_to(ROOT)),'image_sha256':sha(path),
                     'source_object':obj,'targets':[{ 'target_name':n, 'class_name':mapping[n]} for n in sorted(names)]})
        sessions[g]['candidate_rgb']+=1;counters['candidate_rgb']+=1
    candidates=sorted(rows,key=lambda r:(rank(r['group']),rank(r['photo'])))
    save(OUT/'candidate_inventory.json',{'protocol_sha256':sha(OUT/'protocol.json'),'recorded_sessions_total':len({groups[p] for p in allc2}),
         'previous_used_sessions':len(old_groups),'remaining_sessions':len(sessions),'session_counts':dict(sorted(sessions.items())),
         'reason_counts':counters,'prior_text_id_matches':prior_files,'all_official_Cafe1_or_old_Cafe2_rows_compared_by_measured_prefix':sum(r[0]==1 or groups[p] in old_groups for p,r in rec.items()),
         'candidates_ranked':candidates})
    print('frozen candidate pool',len(candidates),'scans from',len({r['group'] for r in candidates}),'sessions',flush=True)


def screen():
    # Published reference identities/splits and test labels are not inputs to visual screening.
    candidates=read(OUT/'candidate_inventory.json')['candidates_ranked']
    wanted={r['photo']:views(ROOT/r['path'],r['image_sha256']) for r in candidates}
    data=subprocess.check_output(['rg','--files','--no-ignore','--hidden','-0',*ROOTS],cwd=ROOT).decode().split('\0')
    paths=sorted(ROOT / f for f in data if f and Path(f).suffix.lower() in EXT and
                 not (ROOT / f).is_relative_to(NEW_RAW) and not (ROOT / f).is_relative_to(OUT))
    seen={}; prior=[]
    for p in paths:
        s=p.stat(); key=(s.st_dev,s.st_ino)
        if key not in seen: prior.append(p);seen[key]=p
    # Prioritize Nutrition5k, where a reprinted scan is most plausible. Screen all other project rasters as well.
    prior.sort(key=lambda p:('nutrition5k' not in str(p).lower(),str(p)))
    mins={t:[65,65,65] for t in wanted}; hits=defaultdict(list); counts=Counter(); failed=[]
    def evaluate(p):
        try:
            v=views(p,sha(p)); outcome={}
            for t,a in wanted.items():
                distances=[(a[j]^v[j]).bit_count() if a[j] is not None and v[j] is not None else 65 for j in (2,3,4)]
                outcome[t]=(distances,overlap(a,v))
            return outcome,None
        except Exception as exc: return {},str(exc)
    import cv2
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(max_workers=3) as pool:
        for i,(p,(dist,err)) in enumerate(zip(prior,pool.map(evaluate,prior)),1):
            if err: failed.append({'file':str(p.relative_to(ROOT)),'error':err});continue
            counts[p.relative_to(ROOT).parts[0]]+=1
            for t,(distances,issue) in dist.items():
                mins[t]=[min(x,y) for x,y in zip(mins[t],distances)]
                if issue: hits[t].append({'file':str(p.relative_to(ROOT)),'kind':issue,'distances':distances})
            if i%2500==0: print('checked',i,'/',len(prior),flush=True)
    selected={};checks={}
    for row in candidates:
        key=row['photo']; why=hits[key][:]
        for earlier in selected.values():
            v=overlap(wanted[key],wanted[earlier['photo']]);
            if v: why.append({'prior_selected':earlier['photo'],'kind':v})
        checks[key]={'nearest_original_dhash_full_center_foreground':mins[key],'collisions':why}
        if not why and row['group'] not in selected: selected[row['group']]=row
    # The repository contains archived zero-byte depth objects and FDA HTML/PDF documents
    # with .jpg suffixes. They have no directly decodable raster frame.
    non_rasters=[]
    for entry in failed:
        path=ROOT / entry['file']
        kind=subprocess.check_output(['file','-b','--mime-type',str(path)],text=True).strip()
        if path.stat().st_size and kind not in ('text/html','application/pdf'):
            raise ValueError('Unreadable stored raster: '+str(entry))
        non_rasters.append({'path':entry['file'],'bytes':path.stat().st_size,'mime_type':kind,'sha256':sha(path)})
    jobs=[]
    for row in selected.values():
        for target in row['targets']:
            jobs.append({**{k:row[k] for k in ('photo','group','path','image_sha256')},**target,
                         'query_id':'new-cafe2-'+rank(row['photo']+'/'+target['target_name'])[:18]})
    save(OUT/'queries.json',jobs)
    save(OUT/'input_lock.json',{'sampling_protocol_sha256':sha(OUT/'protocol.json'),'candidate_inventory_sha256':sha(OUT/'candidate_inventory.json'),
        'query_manifest_sha256':sha(OUT/'queries.json'),'selector_sha256':sha(Path(__file__)), 'existing_photo_paths':len(paths),
        'unique_local_inodes_tested':len(prior)-len(non_rasters),'non_raster_paths_by_file_signature':non_rasters,'roots':list(ROOTS),'decoded_by_top_level':counts,'candidate_checks':checks,
        'method':'All comparison images: source and decoded RGB SHA-256 plus Hamming radius <=5 on full, center, food-color foreground dHash as originally used; no calorie or mass values released.',
        'limitations':'Hash screening cannot establish complete absence from unshared or renamed external model pretraining. Local stored raster assets only; archives or deleted/unavailable images are not covered.',
        'selected_sessions':len(selected),'queries':len(jobs)})
    print('verified local rasters',len(prior)-len(non_rasters),'selected',len(selected),'queries',len(jobs),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=['inventory','screen'])
    {'inventory':inventory,'screen':screen}[p.parse_args().phase]()
