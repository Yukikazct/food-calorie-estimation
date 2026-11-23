"""Food-masked fixed-rig and local plate-plane volume proxies on the locked Nutrition5k cohort."""
import base64
from hashlib import md5, sha256
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'runs/nutrition5k_rgbd_v1/volume_audit'
COHORT=OUT.parent/'cohort.json'
ARMS=('area_cm2','fixed_cm3','plate_cm3')
RIG_CM=35.9
AREA_AT_RIG=.005957


def output(file,body):
    file.write_text(json.dumps(body,indent=2,allow_nan=False)+'\n')


def plane(raw,rgb,food,container):
    distance=cv2.distanceTransform((~food).astype('uint8'),cv2.DIST_L2,5)
    hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
    ring=container&(distance>=4)&(distance<=26)&(hsv[:,:,1]<75)&(hsv[:,:,2]>70)&(raw>1200)&(raw<=4000)
    yy,xx=np.nonzero(ring)
    if len(xx)<150:return None
    skip=max(1,len(xx)//4500);xx=xx[::skip];yy=yy[::skip]
    depth=raw[yy,xx].astype(float)/100
    A=np.stack([np.ones_like(xx), (xx-320)/320, (yy-240)/240],axis=1)
    keep=np.ones(len(depth),bool)
    for _ in range(4):
        if keep.sum()<100 or np.linalg.matrix_rank(A[keep])<3:return None
        coef=np.linalg.lstsq(A[keep],depth[keep],rcond=None)[0]
        err=depth-A@coef
        med=np.median(err[keep]);mad=np.median(np.abs(err[keep]-med))
        keep=np.abs(err-med)<=max(.20,2.5*1.4826*mad)
    if np.median(np.abs(err[keep]))>.65 or keep.mean()<.45:return None
    Y,X=np.indices(raw.shape)
    surface=coef[0]+coef[1]*(X-320)/320+coef[2]*(Y-240)/240
    if np.any((surface[food]<22)|(surface[food]>42)):return None
    return surface,{'plate_support_samples':int(keep.sum()),'fit_median_residual_cm':float(np.median(np.abs(err[keep])))}


def geom(raw,rgb,food,container):
    valid=(raw>=1200)&(raw<=4000)
    if food.sum()<400:return None,'food_area_under_400_pixels'
    if (valid&food).sum()/food.sum()<.70:return None,'less_than_70pc_depth_in_food'
    fitted=plane(raw,rgb,food,container)
    if fitted is None:return None,'plate_support_unavailable'
    ground,details=fitted
    z=raw.astype(float)/100
    area=AREA_AT_RIG*(z/RIG_CM)**2
    def volume(mask,baseline):
        sel=mask & valid
        return float(np.sum(np.maximum(0.,baseline-z)[sel]*area[sel]))
    base=volume(food,ground)
    if base<.1:return None,'near_zero_or_negative_food_height'
    sens={}
    for dx,dy in ((5,0),(-5,0),(0,5),(0,-5)):
        mask=cv2.warpAffine(food.astype('uint8'),np.float32([[1,0,dx],[0,1,dy]]),(raw.shape[1],raw.shape[0]),flags=cv2.INTER_NEAREST).astype(bool)
        sens[f'shift_{dx}_{dy}']=volume(mask,ground)
    disk=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(11,11))
    for op,fun in [('erode',cv2.erode),('dilate',cv2.dilate)]:
        sens[op+'_5']=volume(fun(food.astype('uint8'),disk).astype(bool),ground)
    return {**details,'mask_pixels':int(food.sum()),'valid_fraction':float((valid&food).sum()/food.sum()),
            'area_cm2':float(area[valid&food].sum()),'fixed_cm3':volume(food,RIG_CM),'plate_cm3':base,
            'local_support_cm':float(np.median(ground[food])),'sensitivity_cm3':sens},None


def main():
    rows=json.loads(COHORT.read_text())['rows'];model=json.loads((OUT/'model.json').read_text())
    protocol={'cohort_sha256':sha256(COHORT.read_bytes()).hexdigest(),'source_graph':model['model_sha256'],
              'projection':'Approximate z-dependent area 0.005957*(z_cm/35.9)^2, times positive food height. One baseline at fixed 35.9 cm; one unobserved local support approximated by robust depth plane from neutral non-food pixels 4–26 px outside the semantic food mask. Sum only source depth in [0.12,0.4] m. No hole interpolation or filled occluded food; no calibrated plate inner-bottom geometry or pixel-level extrinsics.',
              'selection':'Common rows with >=400 food pixels, >=70% valid food depth, >=150 neighbouring light/neutral samples, robust plane residual and extent checks, >0.1 cm³ volume. Independently fixed cohort, official train only. Compare all three features on same rows against the same training median; positive log1p univariate ridge (lambda=1; slope [0,2]); no development tuning. Alignment perturbations +/-5 px, erosion/dilation radius 5.',
              'success':'Require >=20 validation groups, coverage >=70%, and the local-background proxy reduces gram MAE by >=5% relative to each other arm including area only and training median. This remains research, not a physical-volume ground-truth test.','script_sha256':sha256(Path(__file__).read_bytes()).hexdigest()}
    labelmap=ROOT/'data/raw/nutrition5k_rgbd_v1/official_seefood_v1/labelmap.csv'
    assert sha256(labelmap.read_bytes()).hexdigest()=='134c1149cd51975915ce1b87742047b64a55ef8aaf91fbe160af889c0f79906d'
    protocol.update(labelmap_sha256=sha256(labelmap.read_bytes()).hexdigest(), segmentation='Immutable Google SeeFood label map defines food as 1–22 and 25. Exclude 0 background, 23 containers, 24 dining tools. Local support samples must be predicted food container (23). The preliminary nonzero-ID mask wrongly included plates; retained separately as an invalid diagnostic. Method correction from publisher label map, not from comparative gram outcomes.')
    p=OUT/'volume_protocol.json'
    if p.exists() and json.loads(p.read_text())!=protocol:raise ValueError('Protocol changed')
    if not p.exists():output(p,protocol)
    if (OUT/'volume_result.json').exists():raise FileExistsError('Already scored')
    verified={r['id']:r['mask_sha256'] for r in model['rows']}
    features={};rej={};preview=Image.new('RGB',(800,600),'white');draw=ImageDraw.Draw(preview)
    for i,r in enumerate(rows):
        assert r['official_split']=='train' and r['split'] in ('train','val')
        n=r['dish_id'];image=ROOT/r['rgb_path'];depth=ROOT/r['depth_path'];mask=OUT/'masks'/(n+'.png')
        assert sha256(image.read_bytes()).hexdigest()==r['rgb_sha256'] and sha256(mask.read_bytes()).hexdigest()==verified[n]
        assert base64.b64encode(md5(depth.read_bytes()).digest()).decode()==r['depth_md5_base64']
        rgb=np.asarray(Image.open(image).convert('RGB')); raw=np.array(Image.open(depth));classes=np.array(Image.open(mask));fg=(classes>0)&(classes!=23)&(classes!=24)
        assert raw.shape==fg.shape==rgb.shape[:2] and raw.dtype==np.uint16
        result,reason=geom(raw,rgb,fg,classes==23)
        if result is None:rej[n]=reason
        else: features[n]=result
        if i<12 and r['split']=='train':
            tile=Image.fromarray(np.where(fg[:,:,None],rgb,176).astype('uint8'));tile.thumbnail((195,167));x=(i%4)*200;y=(i//4)*200
            preview.paste(tile,(x,y));draw.text((x+4,y+155),n[-8:],fill='black')
    preview.save(OUT/'food_foreground_examples.jpg',quality=94)
    output(OUT/'food_depth_features.json',{'features':features,'excluded':rej})
    train=[r for r in rows if r['split']=='train' and r['dish_id'] in features]
    val=[r for r in rows if r['split']=='val' and r['dish_id'] in features]
    assert not ({r['group_id'] for r in train}&{r['group_id'] for r in val})
    def frame(records,k):return np.array([features[r['dish_id']][k] for r in records])
    y=np.log([r['total_mass_grams'] for r in train])
    locked={};pred={}
    for key in ARMS:
        x=np.log1p(frame(train,key));mu=x.mean();xc=x-mu
        coef=float(np.clip((xc@(y-y.mean()))/(1.+xc@xc),0,2))
        locked[key]={'slope':coef,'x_log_mean':float(mu),'y_log_mean':float(y.mean())}
        pred[key]=np.exp(y.mean()+coef*(np.log1p(frame(val,key))-mu))
    pred['train_median']=np.full(len(val),np.median(np.exp(y)))
    output(OUT/'frozen_fit.json',{'training_groups':len(train),'coefficients':locked,'training_median_g':float(np.median(np.exp(y)))})
    truth=np.array([r['total_mass_grams'] for r in val]);mets={}
    for k,v in pred.items():
        errors=np.abs(v-truth);mets[k]={'mae_g':float(errors.mean()),'median_ae_g':float(np.median(errors)),'p90_ae_g':float(np.quantile(errors,.9))}
    sensitivity={}
    for method in next(iter(features.values()))['sensitivity_cm3']:
        change=[abs(features[r['dish_id']]['sensitivity_cm3'][method]/features[r['dish_id']]['plate_cm3']-1.) for r in val]
        sensitivity[method]={'median_absolute_fraction':float(np.median(change)),'p90_absolute_fraction':float(np.quantile(change,.9))}
    result={'planned_train':sum(r['split']=='train' for r in rows),'planned_val':sum(r['split']=='val' for r in rows),
            'matched_train':len(train),'matched_val':len(val),'MAE_common_rows':mets,'sensitivity_validation':sensitivity,
            'passes_gate':bool(len(val)>=20 and len(val)/sum(r['split']=='val' for r in rows)>=.70 and all(mets['plate_cm3']['mae_g']<=.95*v['mae_g'] for k,v in mets.items() if k!='plate_cm3')),
            'predictions':[{ 'id':r['dish_id'],'grams':float(truth[i]),**{k:float(v[i]) for k,v in pred.items()}} for i,r in enumerate(val)]}
    output(OUT/'volume_result.json',result);print({k:v for k,v in result.items() if k!='predictions'})


if __name__=='__main__': main()
