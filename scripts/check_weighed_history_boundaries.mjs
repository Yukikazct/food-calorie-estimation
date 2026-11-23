// Independent Chrome acceptance of source identities, draft transitions and concurrent writes.
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {mkdir, writeFile} from 'node:fs/promises';
import {dirname, resolve} from 'node:path';
import {openBrowser} from './browser_client.mjs';

const url = process.env.FOOD_APP_URL || 'http://127.0.0.1:8780/';
const output = resolve(process.env.FOOD_HISTORY_BOUNDARY_REPORT ||
  'runs/portion_workflow_20261123/weighed_history/independent_qa.json');
const all = [];
const single = '#singlePersonal .weighed-history';
const a = '#mealItems .meal-item:first-child';
const b = '#mealItems .meal-item:nth-child(2)';
const pack = '#singleMenu .package-label';
const variant = '#singleMenu .usda-variant';
const q = s => 'document.querySelector(' + JSON.stringify(s) + ')';
const sourceA = 'fdc_2708615';
const sourceB = 'fdc_2708617';

async function runCase(name, fn) {
  const page = await openBrowser(url, {width:390, height:844});
  const {evaluate, choose, click, until} = page;
  const read = (selector, field) => evaluate(q(selector)+'.'+field);
  const input = (selector, val) => choose(selector,String(val),'input');
  const log = () => evaluate('JSON.parse(localStorage.getItem("foodcal_meals_v1") || "[]")');
  const buttons = (selector) => evaluate('Array.from('+q(selector)+'.querySelectorAll("button"), b=>b.textContent)');
  const ready = () => until("document.readyState === 'complete' && typeof info !== 'undefined' && info?.token && window.weighedHistory && !busy");
  const change = async (selector,val) => {
    await choose(selector,val); assert.equal(await read(selector,'value'),val,selector+' selection');
  };
  const pickVariant = async value => {
    await change(variant,value);
    assert.equal(await read('#food','value'), value || 'pizza');
  };
  const weigh = async (value,empty=60) => {
    await input('#grams-scale-gross',Number((empty + value).toFixed(2)));
    await input('#grams-scale-base',empty);await click('#singleForm .scale-use');
    assert.equal(Number(await read('#grams','value')),value);
    assert.equal(await evaluate('singlePortion.portionMethod'),'scale_net');
  };
  const save = async (mode='single') => {
    const before=(await log()).length;
    const calc=mode==='single'?'#estimate':'#estimateMeal';
    const submit=mode==='single'?'#saveSingleMeal':'#saveMeal';
    await click(calc);await until('!busy && !'+q(submit)+'.disabled');
    await click(submit);await until('readMealLog().length === '+(before+1));
    return (await log()).at(-1);
  };
  const packageForm = async (net) => {
    if (!await read(pack,'open')) await click(pack+' summary');
    for(const [field,value] of Object.entries({name:'同名燕麦脆片（验收）',energy:400,basis:100,net})) {
      await input(pack+'-'+field,value);
    }
    await change(pack+'-unit','kcal');await click(pack+'-activate');
    const id=await read('#food','value');
    assert.match(id,/^label_[0-9a-f]{32}$/);return id;
  };
  const recentPackage = async id => {
    if (await read(pack,'open')) await click(pack+' summary');
    await click(pack+' summary');
    await until('Array.from('+q(pack+'-recent-select')+'.options).some(o=>o.value===' +JSON.stringify(id)+')');
    await change(pack+'-recent-select',id);await click(pack+'-recent-use');assert.equal(await read('#food','value'),id);
  };
  const evidence={};
  try {
    await ready();await change('#recognitionProfile','food101');await change('#mode','single');
    await fn({page,choose,change,click,evaluate,until,read,input,log,buttons,ready,pickVariant,weigh,save,packageForm,recentPackage,evidence});
    assert.deepEqual(page.errors,[]);
    all.push({name,passed:true,evidence});
  } catch (err) {
    all.push({name,passed:false,error:String(err),evidence,browserErrors:page.errors.map(e=>e.text)});
  } finally {
    await page.close();
  }
}

await runCase('same_pizza_category_different_real_USDA_preparations',async t=>{
  await t.change('#food','pizza');await t.pickVariant(sourceA);
  await t.weigh(81.25);const thin=await t.save();
  await t.pickVariant(sourceB);
  assert.equal(await t.read(single,'hidden'),true);
  await t.weigh(149.75);const thick=await t.save();
  assert.equal(thin.items[0].class_name,sourceA);assert.equal(thick.items[0].class_name,sourceB);
  assert.notEqual(thin.items[0].name,thick.items[0].name);
  await t.pickVariant(sourceA);
  assert.deepEqual(await t.buttons(single),['用 81.25 克作本次参考']);
  await t.click(single+' button');
  assert.equal(await t.read('#grams','value'),'81.25');
  await t.pickVariant(sourceB);assert.equal(await t.read('#grams','value'),'');
  assert.deepEqual(await t.buttons(single),['用 149.75 克作本次参考']);
  await t.click(single+' button');await t.pickVariant('');
  assert.equal(await t.read('#grams','value'),'');assert.equal(await t.read(single,'hidden'),true);
  await t.pickVariant(sourceA);await t.click(single+' button');
  const copy=await t.save();
  assert.deepEqual([copy.items[0].class_name,copy.items[0].grams,copy.items[0].portion_method],[sourceA,81.25,'history_portion']);
  assert.deepEqual((await t.log()).slice(0,2),[thin,thick]);assert(await t.read('#saveSingleMeal','disabled'));
  const copyId=copy.id; await t.change('#recognitionProfile','chinese');
  assert.equal(await t.read('#grams','value'),'');assert(await t.read('#saveSingleMeal','disabled'));
  await t.change('#recognitionProfile','food101');await t.change('#food','pizza');await t.pickVariant(sourceA);
  assert.deepEqual(await t.buttons(single),['用 81.25 克作本次参考']);
  t.evidence.sources=[thin.items[0],thick.items[0]].map(i=>({id:i.class_name,name:i.name,weighed:i.grams}));
  t.evidence.copyRecorded=(await t.log()).some(e=>e.id===copyId && e.items[0].portion_method==='history_portion');
});

await runCase('same_packaged_name_and_density_distinct_net_sizes',async t=>{
  const idA=await t.packageForm(120);await t.weigh(47);const first=await t.save();
  const idB=await t.packageForm(160);assert.notEqual(idA,idB);assert(await t.read(single,'hidden'));
  await t.weigh(93);const second=await t.save();
  await t.page.call('Page.reload',{ignoreCache:true});await t.ready();await t.change('#mode','single');
  await t.recentPackage(idA);assert.deepEqual(await t.buttons(single),['用 47 克作本次参考']);await t.click(single+' button');
  await t.recentPackage(idB);assert.equal(await t.read('#grams','value'),'');
  assert.deepEqual(await t.buttons(single),['用 93 克作本次参考']);await t.click(single+' button');
  const copy=await t.save();assert.equal(copy.items[0].package_label.package_grams,160);assert.equal(copy.items[0].portion_method,'history_portion');
  assert.deepEqual([copy.items[0].grams,copy.items[0].kcal_low],[93,372]);
  assert.deepEqual((await t.log()).slice(0,2),[first,second]);
  // An existing ID with a changed package size has no claim on this food's weights.
  await t.evaluate(`{const e=readMealLog().find(e=>e.id===${JSON.stringify(second.id)}); const wrong=structuredClone(e);
    Object.assign(wrong,{id:'old-same-id-wrong-net',at:new Date().toISOString()});
    Object.assign(wrong.items[0],{grams:385,kcal_low:1540,kcal_high:1540});
    wrong.items[0].package_label.package_grams=200;writeMealLog([...readMealLog(),wrong])}`);
  assert.deepEqual(await t.buttons(single),['用 93 克作本次参考']);
  t.evidence.variants=[first.items[0],second.items[0]].map(i=>({id:i.class_name,name:i.name,net:i.package_label.package_grams,weighed:i.grams}));
  t.evidence.savedSnapshotMatchesChosenSpecification=copy.items[0].package_label.package_grams===160;
});

await runCase('multi_rerender_defer_change_food_and_detached_controls',async t=>{
  await t.change('#food','pizza');await t.weigh(110);const source=await t.save();
  await t.change('#mode','multi');await t.click('#addManualItem');await t.change(a+' .item-food','pizza');
  await t.click(a+' .weighed-history-use');await t.click(a+' .item-confirmed');
  await t.evaluate('window.detachedUse='+q(a+' .weighed-history-use'));
  await t.click('#addManualItem');
  assert.equal(await t.read(a+' .item-grams','value'),'110');assert(await t.read(a+' .item-confirmed','checked'));
  assert.equal(await t.evaluate('detachedUse.isConnected'),false);
  await t.evaluate('detachedUse.click()');assert(await t.read(a+' .item-confirmed','checked'));
  await t.change(b+' .item-food','waffles');await t.input(b+' .item-grams',32);await t.click(b+' .item-confirmed');
  await t.click(a+' .item-defer');assert(await t.read(a+' .item-defer','checked'));
  const partial=await t.save('multi');assert.equal(partial.partial,true);assert.equal(partial.excluded_count,1);
  assert.deepEqual(partial.items.map(i=>[i.class_name,i.grams]),[['waffles',32]]);
  await t.click(a+' .item-defer');assert.equal(await t.read(a+' .item-confirmed','checked'),false);
  await t.click(a+' .item-confirmed');await t.change(a+' .item-food','waffles');
  assert.equal(await t.read(a+' .item-grams','value'),'');assert(await t.read(a+' .weighed-history','hidden'));
  assert.equal(await t.read(b+' .item-grams','value'),'32');assert(await t.read(b+' .item-confirmed','checked'));
  await t.change(a+' .item-food','pizza');await t.click(a+' .weighed-history-use');await t.click(a+' .item-confirmed');const full=await t.save('multi');
  assert.equal(full.partial,false);assert.deepEqual(full.items.map(i=>[i.class_name,i.grams,i.portion_method]),
    [['pizza',110,'history_portion'],['waffles',32,'entered']]);
  await t.evaluate('window.confirm=()=>true');await t.click('.meal-log-delete[data-id="'+source.id+'"]');
  assert.equal(await t.read(a+' .item-grams','value'),'');assert(!await t.read(a+' .item-confirmed','checked'));
  assert.equal((await t.log()).find(e=>e.id===full.id).items[0].grams,110);
  Object.assign(t.evidence,{partialItemCount:partial.items.length,confirmationClearedOnUndo:true});
});

await runCase('old_excluded_or_mismatched_snapshots_never_override_measured_source',async t=>{
  await t.change('#food','pizza');await t.pickVariant(sourceA);await t.weigh(82);const original=await t.save();
  await t.evaluate(`{const real=readMealLog()[0]; const t=Date.now()-60000; real.at=new Date(t).toISOString();
    const extra=(offset,item,tag)=>({...real,id:tag,at:new Date(t+offset).toISOString(),items:[{...real.items[0],...item}]});
    writeMealLog([real,extra(1000,{status:'excluded',grams:251},'excluded'),
      extra(2000,{class_name:'fdc_2708617',grams:252,name:real.items[0].name},'different-fdc-same-display-name'),
      extra(3000,{class_name:undefined,grams:253},'legacy-no-stable-id'),
      extra(4000,{portion_method:'history_portion',grams:254},'estimated-copy'),
      extra(5000,{portion_method:'scale_net',grams:'255'},'string-weight'),
      extra(910000,{portion_method:'scale_net',grams:256},'future')])}`);
  assert.deepEqual(await t.buttons(single),['用 82 克作本次参考']);
  await t.click(single+' button');assert.equal(await t.read('#grams','value'),'82');
  await t.evaluate(`{const list=readMealLog(); const e=list.find(e=>e.id===${JSON.stringify(original.id)}); e.items[0].portion_method='manual_edit'; writeMealLog(list)}`);
  assert(await t.read(single,'hidden'));assert.equal(await t.read('#grams','value'),'');assert(await t.read('#saveSingleMeal','disabled'));
  t.evidence.badRowsChecked=6;
});

await runCase('weighed_net_bound_to_actual_food_before_saving',async t=>{
  await t.change('#food','pizza');await t.pickVariant(sourceA);await t.weigh(81.25,70);
  await t.pickVariant(sourceB);
  t.evidence.remainingValue=await t.read('#grams','value');
  t.evidence.remainingProvenance=await t.evaluate('singlePortion.portionMethod');
  assert.equal(t.evidence.remainingValue,'','A weighing made with a different selected FDC must require re-entry.');
  assert.notEqual(t.evidence.remainingProvenance,'scale_net');
  await t.change('#mode','multi');await t.click('#addManualItem');await t.change(a+' .item-food','pizza');
  const gramsId=await t.read(a+' .item-grams','id');
  await t.input('#'+gramsId+'-scale-gross',204.75);await t.input('#'+gramsId+'-scale-base',100);await t.click(a+' .scale-use');
  assert.equal(await t.read(a+' .item-grams','value'),'104.75');await t.change(a+' .item-food','waffles');
  assert.equal(await t.read(a+' .item-grams','value'),'');
});

await runCase('sequential_plate_weighing_and_manual_plate_measurement_bound_to_dish',async t=>{
  await t.change('#mode','multi');await t.click('#addManualItem');await t.change(a+' .item-food','pizza');
  await t.click('#addManualItem');await t.change(b+' .item-food','waffles');
  const id=await t.evaluate(q(a)+'.dataset.id');
  await t.click('#openPlateScale');await t.input('#plateScaleBase',100);await t.change('#plate-scale-dish-1',id);
  await t.input('#plate-scale-reading-1',201.25);await t.click('#plateScaleApply');
  assert.equal(await t.read(a+' .item-grams','value'),'101.25');assert.equal(await t.evaluate("items[0].portionMethod"),'plate_scale');
  await t.change(a+' .item-food','ice_cream');t.evidence.afterSequentialSwitch=await t.read(a+' .item-grams','value');
  assert.equal(t.evidence.afterSequentialSwitch,'','Sequentially measured pizza must not become ice cream.');
  await t.click('#openPlateTotal');await t.input('#plate-total-input',180);await t.input('#plate-total-dish-1',83);
  await t.click('#plateTotalDialog input[type=checkbox]');await t.click('.plate-total-preview');await t.until('!'+q('.plate-total-apply')+'.disabled');
  await t.click('.plate-total-apply');
  assert.equal(await t.evaluate("items[0].portionMethod"),'plate_measured');assert.equal(await t.read(a+' .item-grams','value'),'83');
  assert.equal(await t.read(b+' .item-grams','value'),'97');
  await t.change(a+' .item-food','pizza');assert.equal(await t.read(a+' .item-grams','value'),'');
  assert.equal(await t.read(b+' .item-grams','value'),'','Derived residual depends on the previous source food.');
  Object.assign(t.evidence,{manuallyMeasuredFoodChanged:true,derivedOtherItemInvalidated:true});
});

await runCase('stale_package_record_with_mismatching_display_name_or_impossible_energy',async t=>{
  await t.packageForm(120);await t.weigh(44);await t.save();
  await t.evaluate(`{const real=readMealLog()[0]; const t=Date.now()-60000; real.at=new Date(t).toISOString();
    const add=(id,dt,changes)=>({...real,id,at:new Date(t+dt).toISOString(),items:[{...real.items[0],...changes}]});
    writeMealLog([real,add('wrong-package-name',1000,{name:'另一种食物',grams:222,kcal_low:888,kcal_high:888}),
      add('physically-inconsistent-snapshot',2000,{grams:333,kcal_low:0,kcal_high:0})])}`);
  t.evidence.offered=await t.buttons(single);
  assert.deepEqual(t.evidence.offered,['用 44 克作本次参考'],'Discard original label/weight records that cannot reproduce their own nutrition snapshot.');
});

for(const mode of ['single','multi']) {
  await runCase('concurrent_source_deletion_during_save_lock_'+mode,async t=>{
    await t.change('#food','pizza');await t.weigh(110);const original=await t.save();
    // Reload resets the completed first draft while retaining the genuine measured diary entry.
    await t.page.call('Page.reload',{ignoreCache:true});await t.ready();await t.change('#recognitionProfile','food101');await t.change('#mode',mode);
    let grams,submit;
    if (mode==='single'){
      await t.change('#food','pizza');await t.click(single+' button');await t.click('#estimate');grams='#grams';submit='#saveSingleMeal';
    } else {
      await t.click('#addManualItem');await t.change(a+' .item-food','pizza');await t.click(a+' .weighed-history-use');await t.click(a+' .item-confirmed');
      await t.click('#estimateMeal');grams=a+' .item-grams';submit='#saveMeal';
    }
    await t.until('!busy && !'+q(submit)+'.disabled');
    await t.page.call('Runtime.evaluate',{expression:"window.peer=open(location.href,'source-removal-'+Date.now()); Boolean(peer)",userGesture:true});
    await t.until("peer.document.readyState==='complete' && peer.document.querySelector('#mealLog')");
    try{
      await t.evaluate("void peer.navigator.locks.request('foodcal_meals_v1', async () => {window.holding=true; await new Promise(r=>window.releaseLock=r)})");
      await t.until('window.holding');await t.click(submit);
      await t.until('savingMealModes.has('+JSON.stringify(mode)+')');
      await t.evaluate("peer.localStorage.removeItem('foodcal_meals_v1')");
      await t.until(q(grams)+".value === ''");await t.evaluate('releaseLock()');
      await t.until('!savingMealModes.has('+JSON.stringify(mode)+')');
      const after=await t.log();t.evidence.measuredSourceId=original.id;
      t.evidence.savedDuringInvalidation=after.map(e=>e.items.map(i=>[i.class_name,i.grams,i.portion_method]));
      assert.deepEqual(after,[],'Source deletion while waiting for diary lock must prevent the stale reference being saved.');
      assert(await t.read(submit,'disabled'));
    }finally{await t.evaluate('if(window.releaseLock)releaseLock();if(window.peer)peer.close()');}
  });
}
await runCase('unrelated_cross_tab_diary_save_does_not_discard_valid_pending_estimate',async t=>{
  await t.change('#food','pizza');await t.weigh(110);const source=await t.save();
  await t.page.call('Page.reload',{ignoreCache:true});await t.ready();await t.change('#recognitionProfile','food101');
  await t.change('#mode','single');await t.change('#food','pizza');await t.click(single+' button');await t.click('#estimate');
  await t.until('!busy && !'+q('#saveSingleMeal')+'.disabled');
  await t.page.call('Runtime.evaluate',{expression:"window.peer=open(location.href,'unrelated-diary-write'); Boolean(peer)",userGesture:true});
  await t.until("peer.document.readyState==='complete' && peer.document.querySelector('#mealLog')");
  try {
    await t.evaluate("void peer.navigator.locks.request('foodcal_meals_v1', async () => {window.holding=true; await new Promise(r=>window.releaseLock=r)})");
    await t.until('window.holding');await t.click('#saveSingleMeal');await t.until("savingMealModes.has('single')");
    await t.evaluate(`{const other=structuredClone(readMealLog()[0]);other.id='unrelated-item';
      other.items[0]={class_name:'waffles',name:'华夫饼',grams:60,portion_method:'entered',kcal_low:150,kcal_high:150};
      other.grams=60;other.kcal_low=other.kcal_high=150;peer.localStorage.setItem('foodcal_meals_v1',JSON.stringify([...readMealLog(),other]));}`);
    await t.until('readMealLog().length===2');
    await t.evaluate('releaseLock()');await t.until("!savingMealModes.has('single')");
    const result=await t.log();assert.equal(result.length,3);assert.equal(result.at(-1).items[0].portion_method,'history_portion');
    assert.equal(result.at(-1).items[0].grams,110);assert.deepEqual(result[0],source);assert.equal(result[1].id,'unrelated-item');
    t.evidence.savedIds=result.map(e=>e.id);
  } finally {await t.evaluate('if(window.releaseLock)releaseLock();if(window.peer)peer.close()');}
});
await mkdir(dirname(output),{recursive:true});
const scripts = {};
for(const route of ['app.js','weighed-history.js','package-labels.js']){
  const response=await fetch(new URL('/'+route,url));assert(response.ok);
  scripts[route]=createHash('sha256').update(Buffer.from(await response.arrayBuffer())).digest('hex');
}
const result={url,viewport:[390,844],isolatedChromeProfilePerCase:true,passed:all.every(r=>r.passed),
  sourceScriptHashes:scripts,checks:all};
await writeFile(output,JSON.stringify(result,null,2)+'\n');
console.log(JSON.stringify(all.map(r=>[r.name,r.passed,r.error])));
if(!result.passed) process.exitCode=1;
