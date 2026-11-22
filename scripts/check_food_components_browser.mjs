// Real local Chrome and trained component model. Integration, not new accuracy.
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {mkdir,readFile,writeFile} from 'node:fs/promises';
import {resolve,join} from 'node:path';
import {openBrowser} from './browser_client.mjs';

const url=process.env.FOOD_APP_URL || 'http://127.0.0.1:8780/';
const output=resolve(process.env.FOOD_COMPONENT_BROWSER_OUTPUT || 'runs/setup/components_real_browser_v1');
const sha=raw=>createHash('sha256').update(raw).digest('hex');
const records=(await readFile('data/processed/nutrition5k_components_v1/records.jsonl','utf8')).trim().split('\n').map(line=>JSON.parse(line));
const val=records.filter(row=>row.split==='val').sort((a,b)=>a.dish_id.localeCompare(b.dish_id))[0];
const sources=[{id:val.dish_id,file:val.image_path,sha256:val.sha256},
  JSON.parse(await readFile('data/raw/chinese_public_examples_v1/ATTRIBUTION.json','utf8')).find(row=>row.id==='mapo_tofu')];
for(const row of sources)assert.equal(sha(await readFile(row.file)),row.sha256);
const files=['foodcal/components.py','foodcal/web.py','foodcal/static/app.js','foodcal/static/index.html','models/food_components/best.pt','models/food_mass/best.pt'];
const protocol={scope:'Real Chrome integration using local trained weights; no response injection. One fixed validation RGB plus an attributed Chinese JPEG. No new accuracy or per-dish weight claim.',
  source_selection:'First validation ID in lexical order and already-fixed public Mapo tofu example; no selection by predictions.',
  sources,hashes:Object.fromEntries(await Promise.all(files.map(async path=>[path,sha(await readFile(path))])))};
await mkdir(output,{recursive:true});
await writeFile(join(output,'protocol.json'),JSON.stringify(protocol,null,2)+'\n',{flag:'wx'});
const evidence={checks:[],examples:[],scope:protocol.scope};
let browser;
try{
  browser=await openBrowser(url,{width:1250,height:1100});
  const {evaluate,until,choose,upload,click}=browser;
  await until("!document.querySelector('#status').textContent.includes('正在检查')");
  await choose('#recognitionProfile','chinese');
  await until("document.querySelector('#profileStatus').textContent.includes('114')");
  await choose('#mode','single');
  for(const row of sources){
    await upload('#photo',resolve(row.file));
    await until("!document.querySelector('#photo').disabled && !document.querySelector('#estimateComponents').disabled",60000);
    assert.equal(await evaluate("document.querySelector('#componentMassResult').textContent"),'');
    assert((await evaluate("document.querySelector('#componentMassStatus').textContent")).includes('中餐自动'));
    await click('#estimateComponents');
    await until("document.querySelector('#componentMassResult').textContent.includes('研究预估总重约') && document.querySelector('#componentMassCard').getAttribute('aria-busy')==='false' && !document.querySelector('#photo').disabled",60000);
    const state=await evaluate(`({
      image_visible:!document.querySelector('#imageStage').hidden,
      result:document.querySelector('#componentMassResult').textContent,
      rows:[...document.querySelectorAll('#componentMassRows tr')].map(node=>node.textContent),
      residual:document.querySelector('#componentMassResidual').textContent,
      note:document.querySelector('#componentMassNote').textContent,
      caption:document.querySelector('#componentMassTable caption').textContent,
      scope:document.querySelector('#componentMassCard').textContent,
      single_grams:document.querySelector('#grams').value,
      portion_grams:[...document.querySelectorAll('.item-grams')].map(node=>node.value),
      status:document.querySelector('#componentMassStatus').textContent
    })`);
    assert(state.image_visible);
    assert(state.caption.includes('不是识别概率'));
    assert(state.scope.includes('不可作为逐菜重量'));
    assert(state.note.includes('不能替代称重'));
    assert(state.residual.includes('已包含'));
    assert.equal(state.single_grams,'');
    assert(state.portion_grams.every(value=>value===''));
    const proof=await evaluate(`(async()=>{const info=await(await fetch('/api/info')).json();return {
      state:info.component_mass_model.state,scope:info.component_mass_model.target_scope,
      sha256:info.component_mass_model.metadata.checkpoint_sha256,
      per_dish_mass_available:info.component_mass_model.metadata.per_dish_mass_available,
      per_box_mass_available:info.component_mass_model.metadata.per_box_mass_available,
      usage_status:info.component_mass_model.usage_status,
      automatic_chinese_mass_available:info.component_mass_model.automatic_chinese_mass_available,
      share_meaning:info.component_mass_model.metadata.share_meaning};})()`);
    assert.equal(proof.state,'ready');assert.equal(proof.scope,'ingredient_group_totals');
    assert.equal(proof.sha256,protocol.hashes['models/food_components/best.pt']);
    assert.equal(proof.per_dish_mass_available,false);assert.equal(proof.per_box_mass_available,false);
    assert.equal(proof.usage_status,'research_preview');assert.equal(proof.automatic_chinese_mass_available,false);
    evidence.examples.push({source_id:row.id,source_sha256:row.sha256,state,proof});
    await browser.capture(join(output,row.id+'.png'),true);
  }
  evidence.checks.push('PNG_and_JPEG_uploads_show_preview',
    'Chinese_upload_withholds_automatic_component_estimates_after_observed_domain_failures',
    'explicit_research_preview_runs_real_trained_component_model',
    'whole_image_group_scope_and_non_probability_shares_visible',
    'small_groups_residual_included_in_total',
    'individual_portion_grams_remain_empty',
    'single_food_grams_have_no_fabricated_100g_default',
    'runtime_reports_real_checkpoint_hash_and_no_dish_or_box_mass_claim',
    'replacement_image_completes_new_analysis');
  assert.deepEqual(browser.errors,[]);
  evidence.passed=true;
}catch(error){
  evidence.passed=false;evidence.error=String(error);
  await browser?.capture(join(output,'failure.png'),true).catch(()=>{});
  throw error;
}finally{
  evidence.checked_utc=new Date().toISOString();
  await writeFile(join(output,'verification.json'),JSON.stringify(evidence,null,2)+'\n');
  await browser?.close();
}
process.stdout.write(JSON.stringify(evidence,null,2)+'\n');
