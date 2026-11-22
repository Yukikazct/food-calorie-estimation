// Actual Chrome acceptance against explicit artificial backend fixtures.
// This checks UI/API integration; no fixture score is model performance.
import {spawn} from 'node:child_process';
import {mkdtemp,mkdir,readFile,readdir,writeFile,rm} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join,resolve} from 'node:path';
import assert from 'node:assert/strict';
import {openBrowser,pause} from './browser_client.mjs';

const output=resolve(process.env.FOOD_CHINESE_BROWSER_OUTPUT || 'runs/setup/chinese_mass_browser_fixture_v1');
await mkdir(output,{recursive:true});
const temporary=await mkdtemp(join(tmpdir(),'food-chinese-fixture-'));
const image=join(temporary,'artificial-test-fixture.png');
const source=`
import sys
from types import SimpleNamespace
sys.path.insert(0,'tests')
from PIL import Image
from test_food_chinese_web import ChineseFixture,DetectorFixture,MassFixture
from foodcal.open_food import OpenFoodRecognizer
from foodcal.web import FoodApp,create_server
Image.new('RGB',(100,80),'red').save(sys.argv[1])
app=FoodApp(checkpoint='models/nonexistent-browser-fixture.pt',device='cpu',detector=DetectorFixture(),chinese_classifier=ChineseFixture(),mass_estimator=MassFixture(),open_recognizer=OpenFoodRecognizer('models/nonexistent-browser-open-fixture'),chinese_plate_estimator=SimpleNamespace(info=lambda: {'ready': False}))
server=create_server(app,0)
print(server.server_port,flush=True)
server.serve_forever()
`;
const server=spawn('.venv-sitting-posture/bin/python',['-u','-c',source,image],{stdio:['ignore','pipe','pipe']});
let stdout='',stderr='',browser;
server.stdout.on('data',data=>{stdout+=data;});server.stderr.on('data',data=>{stderr+=data;});
const evidence={scope:'Actual Chrome and local HTTP fixture integration only. Artificial images, Chinese labels and weight outputs are unit fixtures, never classification or mass performance.',checks:[]};
try {
  for(let i=0;i<150&&!/^\d+\n/.test(stdout);i++){if(server.exitCode!==null)throw Error(stderr);await pause(100);}
  const port=Number(stdout.split('\n')[0]);assert(port,'Fixture server failed: '+stderr);
  browser=await openBrowser(`http://127.0.0.1:${port}/`,{downloadPath:output});
  const {until,evaluate,choose,click,upload}=browser;
  await until("document.querySelector('#profileStatus').textContent.includes('114')");
  assert.equal(await evaluate("document.querySelector('#recognitionProfile').value"),'chinese');
  evidence.checks.push('ready_chinese_profile_is_default');
  await upload('#photo',image);
  await until("document.querySelector('#massResult').textContent.includes('322')&&!document.querySelector('#photo').disabled");
  assert.equal(await evaluate("document.querySelector('#imageStage').hidden"),false);
  assert((await evaluate("document.querySelector('#uploadStatus').textContent")).includes('100 × 80'));
  assert.equal(await evaluate("document.querySelectorAll('.meal-item').length"),2);
  assert((await evaluate("document.querySelector('.item-predictions').textContent")).includes('测试豆腐'));
  assert.equal(await evaluate("document.querySelector('.item-food').value"),'');
  evidence.checks.push('upload_preview_and_chinese_candidates_require_review');
  assert(await evaluate("[...document.querySelectorAll('.item-grams')].every(input=>input.value==='')"));
  evidence.mass_result=await evaluate("document.querySelector('#massResult').textContent");
  assert((await evaluate("document.querySelector('#massNote').textContent")).includes('未将总重分配'));
  evidence.checks.push('whole_meal_mass_is_separate_from_per_dish_grams');
  await choose('.meal-item:nth-child(1) .item-food','chinese_000');
  await choose('.meal-item:nth-child(2) .item-food','chinese_staple_rice');
  assert.equal(await evaluate("document.querySelector('.item-nutrition-pending').hidden"),false);
  assert.equal(await evaluate("document.querySelector('.item-grams').hidden"),true);
  assert.equal(await evaluate("document.querySelector('.item-confirmed').disabled"),true);
  await click('#estimateMeal');
  await until("document.querySelector('#mealResult').textContent==='暂无可估算的菜品'");
  assert((await evaluate("document.querySelector('#mealNote').textContent")).includes('2 份未估算'));
  evidence.checks.push('missing_nutrition_retains_chinese_names_without_zero_calories');
  await evaluate("document.querySelector('#annotationForm').open=true");await click('#exportAnnotation');
  await until("document.querySelector('#annotationStatus').textContent.includes('导出草稿')");
  let exported;
  for(let i=0;i<50;i++){exported=(await readdir(output)).find(name=>/^food-review-.*\.json$/.test(name));if(exported)break;await pause(100);}
  assert(exported);const annotation=JSON.parse(await readFile(join(output,exported),'utf8'));
  assert.equal(annotation.catalog_version,'chinese_food_v1');
  assert.deepEqual(annotation.portions.map(item=>item.class_name),['chinese_000','chinese_staple_rice']);
  assert(annotation.portions.every(item=>item.nutrition_confirmed===false&&item.grams===null));
  evidence.checks.push('chinese_annotation_exports_versioned_catalog_without_fake_mass_labels');
  const previous=evidence.mass_result;
  await evaluate("window.__realFetch=window.fetch;window.fetch=(url,options)=>url==='/api/estimate-mass'?new Promise(resolve=>{window.__lateMassResolve=resolve;}):window.__realFetch(url,options)");
  await click('#estimateMass');await until("!document.querySelector('#cancelRequest').hidden");await click('#cancelRequest');
  await evaluate("window.__lateMassResolve(new Response(JSON.stringify({grams_estimate:9999,mass_source:'model_prediction',target_scope:'meal_total'}),{status:200,headers:{'Content-Type':'application/json'}}));window.fetch=window.__realFetch;");
  await pause(100);assert.equal(await evaluate("document.querySelector('#massResult').textContent"),previous);
  evidence.checks.push('cancelled_late_mass_result_does_not_replace_existing_result');
  await choose('#recognitionProfile','food101');
  assert.equal(await evaluate("document.querySelectorAll('.meal-item').length"),0);
  assert((await evaluate("document.querySelector('#profileStatus').textContent")).includes('原十类'));
  evidence.checks.push('switch_profile_clears_stale_categories');
  const invalid=join(temporary,'corrupt.jpg');await writeFile(invalid,'not-an-image');await upload('#photo',invalid);
  await until("document.querySelector('#uploadStatus').className==='error'");
  assert((await evaluate("document.querySelector('#uploadStatus').textContent")).includes('无法读取'));
  evidence.checks.push('unreadable_jpeg_error_is_visible_next_to_upload');
  assert.deepEqual(browser.errors,[]);
  await browser.capture(join(output,'chinese_mass_workflow.png'),true);
  evidence.passed=true;await writeFile(join(output,'verification.json'),JSON.stringify(evidence,null,2)+'\n');
  process.stdout.write(JSON.stringify(evidence,null,2)+'\n');
} finally {
  await browser?.close();server.kill('SIGTERM');await rm(temporary,{recursive:true,force:true});
}
