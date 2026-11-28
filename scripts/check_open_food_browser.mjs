// Real local models and Chrome. These are integration checks, not accuracy.
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {mkdir,readFile,readdir,writeFile} from 'node:fs/promises';
import {resolve,join} from 'node:path';
import {openBrowser,pause} from './browser_client.mjs';

const url=process.env.FOOD_APP_URL || 'http://127.0.0.1:8780/';
const output=resolve(process.env.FOOD_OPEN_BROWSER_OUTPUT || 'runs/open_food_browser_v1');
const sha=raw=>createHash('sha256').update(raw).digest('hex');
await mkdir(output,{recursive:true});
const sources=[['mapo_tofu','data/raw/chinese_public_examples_v1/mapo_tofu.jpg','麻婆豆腐'],
  ['kung_pao_chicken','data/raw/chinese_public_examples_v1/kung_pao_chicken.jpg','宫保鸡丁'],
  ['rice_png','runs/open_food_browser_inputs_v1/rice.png','米饭']];
const protocol={scope:'Real Chrome and local Qwen/FPB upload integration on fixed public examples and a lossless PNG of the frozen FPB rice source. No accuracy, independent generalization or photo-specific uncertainty claim.',
  sources:await Promise.all(sources.map(async([id,file,expected])=>({id,file,expected_visible_name:expected,sha256:sha(await readFile(file))}))),
  hashes:Object.fromEntries(await Promise.all(['foodcal/web.py','foodcal/open_food.py','foodcal/instance_mass.py','foodcal/fpb.py','foodcal/static/app.js','foodcal/static/index.html'].map(async path=>[path,sha(await readFile(path))])))};
await writeFile(join(output,'protocol.json'),JSON.stringify(protocol,null,2)+'\n',{flag:'wx'});
const evidence={scope:protocol.scope,checks:[],examples:[],protocol_sha256:sha(await readFile(join(output,'protocol.json')))};
let browser;
try{
  browser=await openBrowser(url,{width:1300,height:1100,downloadPath:output});
  const {evaluate,until,upload,click,choose}=browser;
  await until("document.querySelector('#recognitionProfile').value==='open_food' && document.querySelector('#profileStatus').textContent.includes('本机')");
  assert.equal(await evaluate("document.querySelector('#mode').value"),'multi');
  evidence.checks.push('installed_open_model_is_default');
  await evaluate(`window.__observedDetections=[];window.__componentCalls=0;window.__realFetch=window.fetch;
    window.fetch=async(...args)=>{if(args[0]==='/api/estimate-components')window.__componentCalls++;
      const response=await window.__realFetch(...args);
      if(args[0]==='/api/detect')window.__observedDetections.push({status:response.status,result:await response.clone().json()});
      return response;};`);
  for(const [id,file,expected] of sources){
    const before = await evaluate("window.__observedDetections.length");
    await upload('#photo',resolve(file));
    await until(`window.__observedDetections.length > ${before} && !document.querySelector('#photo').disabled && !document.querySelector('#imageStage').hidden && document.querySelectorAll('.meal-item').length>0`,90000);
    const state=await evaluate(`({profile:document.querySelector('#recognitionProfile').value,
      preview_visible:!document.querySelector('#imageStage').hidden,
      names:[...document.querySelectorAll('.item-food')].map(select=>select.selectedOptions[0]?.textContent),
      predictions:[...document.querySelectorAll('.item-predictions')].map(node=>node.textContent),
      weights:[...document.querySelectorAll('.item-mass-estimate')].map(node=>node.textContent),
      grams:[...document.querySelectorAll('.item-grams')].map(node=>node.value),
      confirmed:[...document.querySelectorAll('.item-confirmed')].map(node=>node.checked),
      component_calls:window.__componentCalls,
      last_response:window.__observedDetections.at(-1),
      image_reference:document.querySelector('#imageReference').textContent})`);
    assert(state.preview_visible);
    assert(state.names.some(name=>name.includes(expected)));
    assert(state.predictions.every(text=>!text.includes('NaN')&&!text.includes('%')));
    assert(state.grams.every(value=>value===''));
    assert(state.confirmed.every(value=>value===false));
    assert.equal(state.component_calls,0);
    assert.equal(state.last_response.status,200);
    if(id==='mapo_tofu')assert(state.weights.every(text=>text.includes('暂未匹配')));
    if(id==='kung_pao_chicken'){
      assert(state.names.some(name=>name.includes('米饭')));
      const pins=await evaluate("[...document.querySelectorAll('#regionPins .region-pin')].map(pin=>pin.getAttribute('aria-controls'))");
      assert.equal(pins.length,state.names.length);
      await click('#regionPins .region-pin:nth-child(2)');
      assert.equal(await evaluate("document.activeElement.id"),pins[1]);
      assert.equal(await evaluate("document.querySelector('#undoPoint').disabled"),true);
      evidence.checks.push('photo_marker_opens_matching_portion_without_drawing_or_confirming');
    }
    if(id==='rice_png'){
      assert(state.weights.some(text=>/参考份量约 [\d.]+ 克/.test(text)));
      assert(state.last_response.result.regions.some(row=>row.mass_estimate?.source_class==='rice'));
    }
    evidence.examples.push({id,...state});
    await browser.capture(join(output,id+'.png'),true);
  }
  evidence.checks.push('jpeg_and_png_previews_and_real_multi_food_names','no_fabricated_probabilities_or_automatic_nutrition_confirmation',
    'incompatible_fpb_labels_are_not_used_for_chinese_weights','rice_instance_mass_is_displayed_without_user_grams','component_research_is_not_automatic_for_open_profile');
  await evaluate("document.querySelector('#annotationForm').open=true");
  await click('#exportAnnotation');
  await until("document.querySelector('#annotationStatus').textContent.includes('导出草稿') && !document.querySelector('#photo').disabled");
  let exported;
  for(let i=0;i<50;i++){
    exported=(await readdir(output)).find(file=>/^food-review-.*\.json$/.test(file));
    if(exported)break;
    await pause(100);
  }
  assert(exported);
  const annotation=JSON.parse(await readFile(join(output,exported),'utf8'));
  assert.equal(annotation.catalog_version,'open_food_v1');
  assert(annotation.open_food_catalog.every(food=>food.nutrition_ready===false));
  assert(annotation.portions.every(portion=>portion.grams===null&&!portion.nutrition_confirmed));
  const savedNames=await evaluate("[...document.querySelectorAll('.item-food')].map(select=>select.value)");
  await upload('#annotationFile',join(output,exported));
  await until("document.querySelector('#annotationStatus').textContent.includes('恢复记录') && !document.querySelector('#photo').disabled");
  assert.deepEqual(await evaluate("[...document.querySelectorAll('.item-food')].map(select=>select.value)"),savedNames);
  assert.match(await evaluate("document.querySelector('#mealItems').textContent"), /参考份量约 [\d.]+ 克（导入记录）/);
  const bad=structuredClone(annotation);bad.open_food_catalog[0].name+='错误';
  const invalid=join(output,'invalid-catalog-fixture.json');await writeFile(invalid,JSON.stringify(bad));
  await upload('#annotationFile',invalid);
  await until("document.querySelector('#annotationStatus').textContent.includes('导入未完成') && !document.querySelector('#photo').disabled");
  assert.deepEqual(await evaluate("[...document.querySelectorAll('.item-food')].map(select=>select.value)"),savedNames);
  evidence.checks.push('dynamic_catalog_export_import_preserves_names_and_estimate_provenance',
    'unverified_nutrition_and_estimated_mass_do_not_become_training_truth','invalid_catalog_import_preserves_current_items');
  const edited=structuredClone(annotation);
  edited.regions[0].polygon=[[.1,.1],[.3,.1],[.3,.3],[.1,.3]];
  const geometryFile=join(output,'edited-geometry-fixture.json');
  await writeFile(geometryFile,JSON.stringify(edited));
  await upload('#annotationFile',geometryFile);
  await until("document.querySelector('#annotationStatus').textContent.includes('恢复记录') && !document.querySelector('#photo').disabled");
  assert((await evaluate("document.querySelector('.item-mass-estimate').textContent")).includes('暂未匹配'));
  assert.equal(await evaluate("document.querySelector('.meal-item:first-child .region-detail .item-detection-note')?.textContent || ''"),'');
  evidence.checks.push('edited_annotation_geometry_does_not_restore_stale_instance_mass');
  await choose('#mode','single');
  await choose('#recognitionProfile','food101');
  assert.equal(await evaluate("document.querySelector('#food').options.length"),11);
  assert.equal(await evaluate("document.querySelectorAll('.meal-item').length"),0);
  await choose('#recognitionProfile','open_food');
  assert.equal(await evaluate("[...document.querySelector('#food').options].filter(option=>option.value.startsWith('open_food_')).length"),0);
  evidence.checks.push('profile_switch_clears_image_specific_open_catalog_and_keeps_food101');
  assert.deepEqual(browser.errors,[]);
  evidence.passed=true;
  process.stdout.write(JSON.stringify({passed:true,checks:evidence.checks},null,2)+'\n');
}catch(error){
  evidence.passed=false;evidence.error=String(error);
  await browser?.capture(join(output,'failure.png'),true).catch(()=>{});
  throw error;
}finally{
  await writeFile(join(output,'verification.json'),JSON.stringify(evidence,null,2)+'\n');
  await browser?.close();
}
