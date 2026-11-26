"""Pair the locked weight predictions with the previously assessed 30-meal Nutrition5k benchmark."""
from collections import defaultdict
from datetime import datetime,timezone
import json
from statistics import mean
import numpy as np

from study_nutrition5k_named_mass_share import OUT, SRC, QUERY, OFFICIAL, SEED, digest, read, write_new


def compute(rows,methods):
    out={}
    for arm in methods:
        err=np.array([r[arm]-r['grams'] for r in rows]); out[arm]={'mae_g':float(abs(err).mean()),'bias_g':float(err.mean()),
             'p90_absolute_error_g':float(np.quantile(abs(err),.9)),'grams_induced_mae_kcal':mean(abs(e*r['kcal_per_g']) for r,e in zip(rows,err))}
    return out


def paired(rows,others):
    groups=sorted({r['group'] for r in rows});counts=np.array([sum(r['group']==g for r in rows) for g in groups]);sample=np.random.default_rng(SEED).integers(0,len(groups),size=(10000,len(groups)))
    comparisons={}
    for arm in others:
        d=np.array([sum(abs(r['candidate']-r['grams'])-abs(r[arm]-r['grams']) for r in rows if r['group']==g) for g in groups]);boot=d[sample].sum(1)/counts[sample].sum(1)
        comparisons[arm]={'candidate_minus_control_mae_g':float(d.sum()/counts.sum()),'ci95_g':np.quantile(boot,[.025,.975]).tolist()}
    return comparisons


def main():
    lock=read(OUT/'prediction_lock.json');assert lock['predictions_sha256']==digest(OUT/'predictions.json') and lock['selection_sha256']==digest(OUT/'selection.json')
    cases=read(OUT/'predictions.json');assert len(cases)==len({r['query_id'] for r in cases})==90
    answers=QUERY/'nutrition5k_answers.json';assert digest(answers)==read(QUERY/'protocol.json')['outputs_sha256'][answers.name]
    source=OFFICIAL/'predictions.jsonl';assert digest(source)==read(OFFICIAL/'result.json')['predictions_sha256']
    gold=read(answers);r1={x['query_id']:x['grams'] for s in source.read_text().splitlines() if (x:=json.loads(s))['query_id'] in gold}
    old={r['query_id']:r['values'] for r in read(SRC/'fitting/predictions.json')};assert set(gold)==set(r1)==set(old)=={r['query_id'] for r in cases}
    rows=[]; methods=('candidate','pool_24','food_r1','name_median','weighted_name_prior')
    for r in cases:
        k=r['query_id'];z=gold[k]
        assert z['name'].casefold()==r['name'] and z['photo']==r['photo'] and z['grams']>0 and old[k]['pool_24']==r['previous_pool_24']
        rows.append({'query_id':k,'photo':r['photo'],'group':r['group'],'name':r['name'],'grams':z['grams'],'kcal_per_g':z['kcal']/z['grams'],'rank':z['truth_mass_rank'],
            'candidate':r['grams_prediction'],'pool_24':old[k]['pool_24'],'food_r1':r1[k],'weighted_name_prior':r['weighted_name_prior'],'name_median':old[k]['name_median']})
    reports={}
    for rank in (0,1,2,3):
        batch=[r for r in rows if not rank or r['rank']==rank];assert len(batch)==(30 if rank else 90)
        reports[str(rank)]={'queries':len(batch),'photos':len({r['photo'] for r in batch}),'sessions':len({r['group'] for r in batch}),
            'metrics':compute(batch,methods),'paired_session_bootstrap':paired(batch,methods[1:])}
        if rank:
            assert abs(reports[str(rank)]['metrics']['food_r1']['mae_g']-read(OFFICIAL/'result.json')['results'][f'nutrition5k/{rank}']['mae_g'])<1e-7
    write_new(OUT/'scored.json',rows);write_new(OUT/'result.json',{'scored_utc':datetime.now(timezone.utc).isoformat(),'method':lock['model'],'ranked':reports,
        'scope':'30 reused official-test photos (90 ingredient queries); single RGB and one target name. Protocol and candidate set frozen before model selection, outcome values used for this report after prediction lock. A schema-inspection helper had previously decoded the existing answers JSON solely to emit field names, during training. No values from that helper were surfaced, used in model selection, or fed to training or inference. This is not a new prospective test cohort.',
        'scored_sha256':digest(OUT/'scored.json'),'predictions_sha256':lock['predictions_sha256'],'answer_sha256':digest(answers),'food_r1_sha256':digest(source)})
    print({rank:{k:round(v['mae_g'],2) for k,v in row['metrics'].items()} for rank,row in reports.items()})


if __name__=='__main__':main()
