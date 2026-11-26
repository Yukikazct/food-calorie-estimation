"""Reconcile frozen estimates on the new single session and audit published annotation precision."""
import csv
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'runs/ingredient_photo_portion_v1/unseen_sessions'
C2 = ROOT / 'data/raw/nutrition5k/metadata/dish_metadata_cafe2.csv'
CHALLENGE = ROOT / 'runs/confirmed_ingredient_retrieval_v1'
PDF_URL = 'https://openaccess.thecvf.com/content/CVPR2021/papers/Thames_Nutrition5k_Towards_Automatic_Nutritional_Understanding_of_Generic_Food_CVPR_2021_paper.pdf'


def read(p): return json.loads(p.read_bytes())


def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()


def require(v, s):
    if not v: raise ValueError(s)


def main():
    inp = read(OUT/'input_lock.json'); queries = read(OUT/'queries.json')
    require(inp['query_manifest_sha256']==sha(OUT/'queries.json') and len(queries)==1, 'blind input lock')
    q = queries[0]
    baseline = read(OUT/'baseline_lock.json'); require(baseline['predictions_sha256']==sha(OUT/'baseline_predictions.json'),'baseline seal')
    base = read(OUT/'baseline_predictions.json')[0]
    challenge = read(CHALLENGE/'new_sessions_lock.json')
    require(challenge['sha256']==sha(CHALLENGE/'new_sessions.json') and challenge['queries']==inp['query_manifest_sha256'],'challenge seal')
    new = read(CHALLENGE/'new_sessions.json')[0]
    pub = read(OUT/'food_r1/lock.json'); require(pub['sha256']==sha(OUT/'food_r1/predictions.json') and
        pub['protocol']==sha(OUT/'food_r1/protocol.json'),'public seal')
    vlm=read(OUT/'food_r1/predictions.json')[0]
    require(all(z['query_id']==q['query_id'] for z in (base,new,vlm)) and q['image_sha256']==new['sha256']==base['image_sha256'], 'photo ID')
    answer=re.fullmatch(r'<answer>The ingredient is (.+?)\. It weighs (\d+(?:\.\d+)?) g and provides .*?</answer>\s*',vlm['raw'],flags=re.I|re.S)
    require(answer and answer[1].lower()==q['target_name'] and float(answer[2])==vlm['public_g'],'public native mass')
    old = {r['photo'] for r in read(ROOT/'runs/nutrition5k_cafe2_external_v1/photos.json')}; labels=[]; original=[]
    with C2.open() as f:
        for row in csv.reader(f):
            for i in range(6,len(row),7):
                g=Decimal(row[i+2]);
                if row[0] in old and g>0: labels.append(g)
                if row[0]==q['photo'] and row[i+1]==q['target_name']: original.append((g,Decimal(row[i+3]),row[i]))
    require(len(labels)==341 and len(original)==1,'source rows')
    g,kcal,iid=original[0]; ing=ROOT/'data/raw/nutrition5k/metadata/ingredients_metadata.csv'
    with ing.open() as f: density=next(Decimal(v['cal/g']) for v in csv.DictReader(f) if int(v['id'])==int(iid.split('_')[-1]))
    require(g*density==kcal,'energy closure')
    usda_table=ROOT/'data/recipe_ingredients.json'; usda=read(usda_table)['entries'][q['class_name']]['references'][0]
    ud=Decimal(str(usda['kcal_per_100g']))/100
    predictions={'web_geometry':base['web_g'],'web_retrieval':new['grams'],'training_median':base['median_train_g'],
                 'Food-R1':vlm['public_g']}
    effects={}
    for method,pred in predictions.items():
        p=Decimal(str(pred));diff=p-g
        effects[method]={'estimated_g':float(p),'signed_g':float(diff),'absolute_g':float(abs(diff)),
            'signed_percent':float(100*diff/g),'absolute_percent':float(100*abs(diff)/g),
            'same_source_density_kcal':float(p*density),'same_source_density_absolute_error_kcal':float(abs(diff*density))}
    paths=[OUT/'input_lock.json',OUT/'queries.json',OUT/'baseline_lock.json',OUT/'baseline_predictions.json',
           CHALLENGE/'new_sessions_lock.json', CHALLENGE/'new_sessions.json',OUT/'food_r1/lock.json',
           OUT/'food_r1/predictions.json',OUT/'food_r1/protocol.json',C2,ing,usda_table,Path(__file__)]
    receipt={'source_sha256':{str(p.relative_to(ROOT)):sha(p) for p in paths},'role':'Previously unused, prospective, n=1 physical plate and name; no fitting on this sample.',
        'query':q,'reference_g':float(g),'reference_kcal':float(kcal),'source_kcal_per_g':float(density),
        'usda_example':{'fdc_id':usda['fdc_id'],'description':usda['source_description'],'kcal_per_100g':float(100*ud),
                        'at_reference_grams_kcal':float(g*ud),'web_first_mass_times_usda_kcal':float(Decimal(str(base['web_g']))*ud),
                        'web_second_mass_times_usda_kcal':float(Decimal(str(new['grams']))*ud)},
        'systems':effects,'n_training_positive_pasta':base['source_training_positives'],'historical48_precision_check':{
            'source':PDF_URL,'paper_section':'3.5 Collection Procedure, p. 8906, recipe details and scale precision',
            'positive_records':len(labels),'minimum_g':str(min(labels)),'below_1g':sum(x<1 for x in labels),'below_0.01g':sum(x<Decimal('.01') for x in labels),
            'interpretation':'Plate scale measures increments to +/-1 g; a food addition can be a single ingredient or a prepared recipe. Recipe allocations can yield fractional ingredient masses far below the instrument resolution.'},
        'score': 'All gram errors use the one author reference. Percentage is signed prediction-minus-reference divided by reference. Food-R1 native calorie phrase uses its own density; the equal-density comparison uses its mass only.'}
    p=OUT/'four_way_score.json'; text=json.dumps(receipt,indent=2,ensure_ascii=False,allow_nan=False)+'\n'
    if p.exists(): require(p.read_text()==text,'existing final score differs')
    else: p.write_text(text)
    print('One source case, four prediction seals, score SHA256',sha(p))


if __name__=='__main__': main()
