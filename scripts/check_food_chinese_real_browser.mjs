// Real Chrome, real local Chinese classifier/localizer and measured-mass model.
// Public examples are illustrative integration checks, not accuracy estimates.
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {mkdir,readFile,writeFile} from 'node:fs/promises';
import {resolve,join} from 'node:path';
import {openBrowser} from './browser_client.mjs';

const url=process.env.FOOD_APP_URL || 'http://127.0.0.1:8780/';
const output=resolve(process.env.FOOD_CHINESE_REAL_OUTPUT || 'runs/setup/chinese_real_browser_v1');
const sources=JSON.parse(await readFile('data/raw/chinese_public_examples_v1/ATTRIBUTION.json','utf8'));
const sha=raw=>createHash('sha256').update(raw).digest('hex');
const examples=[['mapo_tofu','麻婆豆腐'],['kung_pao_chicken','宫保鸡丁']];
const selected=[];
for(const [id,name] of examples){
  const row=sources.find(item=>item.id===id);assert(row,`Missing attributed source: ${id}`);
  assert.equal(sha(await readFile(row.file)),row.sha256,`Source image changed: ${id}`);
  selected.push({...row,expected_visible_name:name});
}
await mkdir(output,{recursive:true});
const files=['foodcal/web.py','foodcal/static/app.js','foodcal/static/index.html','foodcal/chinese.py','foodcal/detection.py','foodcal/mass.py','models/chinese-food-resnet50/model.safetensors','models/food_mass/best.pt'];
const hashes=Object.fromEntries(await Promise.all(files.map(async path=>[path,sha(await readFile(path))])));
const protocol={created_utc:new Date().toISOString(),
  scope:'Actual Chrome integration on two fixed, attributed public examples; real local inference, no injected predictions. No independent accuracy, canteen performance or photo-specific mass error claim.',
  source_selection:'Previously frozen first Commons search results; no output-based image selection or threshold changes.',
  sources:selected,assets_sha256:hashes};
await writeFile(join(output,'protocol.json'),JSON.stringify(protocol,null,2)+'\n',{flag:'wx'});
const evidence={scope:protocol.scope,checks:[],examples:[],protocol_sha256:sha(await readFile(join(output,'protocol.json')))};
let browser;
try{
  browser=await openBrowser(url,{width:1250,height:1000});
  const {until,evaluate,choose,upload,click}=browser;
  await until("!document.querySelector('#status').textContent.includes('正在检查')");
  await choose('#recognitionProfile','chinese');
  await until("document.querySelector('#profileStatus').textContent.includes('114')");
  assert.equal(await evaluate("document.querySelector('#recognitionProfile').value"),'chinese');
  assert.equal(await evaluate("document.querySelector('#mode').value"),'multi');
  assert(await evaluate("!document.querySelector('#chinesePlateCard').hidden && document.querySelector('#chinesePlateCard').textContent.includes('总重')"));
  evidence.checks.push('default_chinese_multi_profile_and_weight_scope_visible');
  for(const row of selected){
    await upload('#photo',resolve(row.file));
    await until("!document.querySelector('#imageReference').hidden && document.querySelector('#imagePredictions').children.length===3 && /已定位|未能定位/.test(document.querySelector('#chinesePlateStatus').textContent) && !document.querySelector('#photo').disabled",90000);
    await click('#estimateMass');
    await until("document.querySelector('#massResult').textContent.includes('整餐约') && !document.querySelector('#photo').disabled",90000);
    const state=await evaluate(`({
      top_reference:document.querySelector('#imagePredictions li').textContent,
      references:[...document.querySelectorAll('#imagePredictions li')].map(node=>node.textContent),
      reference_scope:document.querySelector('#imageReference').textContent,
      mass_result:document.querySelector('#massResult').textContent,
      mass_note:document.querySelector('#massNote').textContent,
      image_visible:!document.querySelector('#imageStage').hidden,
      profile:document.querySelector('#recognitionProfile').value,
      portions:[...document.querySelectorAll('.meal-item')].map(node=>({
        grams:node.querySelector('.item-grams').value,
        confirmed:node.querySelector('.item-confirmed').checked,
        selected_class:node.querySelector('.item-food').value
      }))
    })`);
    assert(state.image_visible);
    assert(state.top_reference.startsWith(row.expected_visible_name),`Unexpected main-dish reference for ${row.id}: ${state.top_reference}`);
    assert.equal(state.profile,'chinese');
    assert(state.reference_scope.includes('不能当成三种食物'));
    assert(state.portions.every(item=>item.grams===''&&!item.confirmed&&item.selected_class===''));
    assert(state.mass_note.includes('未将总重分配'));
    assert(state.mass_note.includes('不是当前照片的误差范围'));
    evidence.examples.push({source_id:row.id,source_sha256:row.sha256,...state});
    await browser.capture(join(output,row.id+'.png'),true);
  }
  evidence.checks.push('real_full_image_reference_matches_each_source_named_main_dish',
    'automatic_chinese_plate_analysis_and_explicit_general_weight_reference',
    'mass_does_not_fill_or_confirm_individual_portions',
    'validation_average_error_is_not_presented_as_photo_error_interval');
  await choose('#recognitionProfile','food101');
  assert.equal(await evaluate("document.querySelector('#imageReference').hidden"),true);
  assert.equal(await evaluate("document.querySelector('#imagePredictions').children.length"),0);
  await until("!document.querySelector('#photo').disabled",60000);
  assert.equal(await evaluate("document.querySelector('#recognitionProfile').value"),'food101');
  assert((await evaluate("document.querySelector('#profileStatus').textContent")).includes('原十类'));
  evidence.checks.push('explicit_profile_switch_clears_chinese_reference');
  const requestProof=await evaluate(`(async()=>{
    const info=await(await fetch('/api/info')).json();
    const response=await fetch('/api/predict',{method:'POST',headers:{'Content-Type':'application/json','X-Food-Token':info.token},body:JSON.stringify({profile:'invalid',image:''})});
    return {invalid_profile_status:response.status,invalid_profile_error:(await response.json()).error,
      mass_model:{ready:info.mass_model.ready,state:info.mass_model.state,target_scope:info.mass_model.target_scope,metadata:info.mass_model.metadata},
      chinese_model:{ready:info.chinese_recognizer.ready,state:info.chinese_recognizer.state,metadata:info.chinese_recognizer.metadata}};
  })()`);
  assert.equal(requestProof.invalid_profile_status,400);
  assert(requestProof.invalid_profile_error.includes('识别范围'));
  assert.equal(requestProof.mass_model.state,'ready');
  assert.equal(requestProof.mass_model.target_scope,'meal_total');
  evidence.readiness=requestProof;
  evidence.checks.push('invalid_profile_is_rejected_without_old_classifier_fallback');
  assert.deepEqual(browser.errors,[]);
  evidence.passed=true;evidence.checked_utc=new Date().toISOString();
  await writeFile(join(output,'verification.json'),JSON.stringify(evidence,null,2)+'\n');
  process.stdout.write(JSON.stringify(evidence,null,2)+'\n');
}catch(error){
  evidence.passed=false;evidence.error=String(error);
  await browser?.capture(join(output,'failure.png'),true).catch(()=>{});
  await writeFile(join(output,'verification.json'),JSON.stringify(evidence,null,2)+'\n');
  throw error;
}finally{await browser?.close();}
