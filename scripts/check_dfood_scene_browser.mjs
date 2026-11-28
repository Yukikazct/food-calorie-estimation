import assert from 'node:assert/strict';
import {mkdir, writeFile} from 'node:fs/promises';
import {basename, join, resolve} from 'node:path';
import {openBrowser} from './browser_client.mjs';

const url = process.env.FOOD_APP_URL || 'http://127.0.0.1:8780/';
const output = resolve(process.argv[2] || 'runs/dfood_accuracy_progress_20261128/scene_browser');
const browser = await openBrowser(url, {width:1440,height:900});
const {evaluate, until, choose, click, upload} = browser;
await mkdir(output, {recursive:true});
const selection = [
  {path:'data/processed/commercial_nutrients_2024_v1/photos/img-d38067cabca5.png', flag:true},
  {path:'data/processed/commercial_nutrients_2024_v1/photos/img-1bfc9a3be267.png', flag:true, recordTea:true},
  {path:'data/raw/dfood_tj_v3/portion_food_v1/photos/001793.png', flag:false},
];
const checks = [];
try {
  await until("typeof info !== 'undefined' && info?.region_bag_preview?.ready && info?.open_food_recognizer?.ready");
  await choose('#mode','single');
  await choose('#recognitionProfile','chinese');
  for (const sample of selection) {
    await upload('#photo',resolve(sample.path));
    await until('file?.name === '+JSON.stringify(basename(sample.path))
      +' && imageReady && !busy && !document.querySelector("#previewPlateDishes").disabled',95000);
    assert(await evaluate("document.querySelector('#regionBagSceneNote').hidden"));
    await click('#previewPlateDishes');
    await until("!busy && !document.querySelector('#regionBagEvidence').hidden",95000);
    const result = await evaluate(`({
      advisory:!document.querySelector('#regionBagSceneNote').hidden,
      candidates:[...document.querySelectorAll('#regionBagSuggestions .plate-candidate strong')].map(row=>row.textContent),
      items:items.length, total:document.querySelector('#mealResult').textContent
    })`);
    assert.equal(result.advisory,sample.flag);
    assert(result.candidates.length > 0, 'An advisory must preserve the candidate list');
    assert.equal(result.items,0);
    assert.equal(result.total,'');
    if (sample.flag) {
      await evaluate("document.querySelector('#regionBagSceneNote').scrollIntoView({block:'center'})");
      await browser.capture(join(output,'possible-drink.png'));
    }
    if (sample.recordTea) {
      await click('#regionBagAddDrink');
      const row = '.meal-item:last-child';
      assert.equal(await evaluate(`document.querySelector('${row} .menu-category').value`),'饮品');
      assert.equal(await evaluate(`document.querySelector('${row} .item-grams').value`),'');
      await choose(row+' .menu-query','绿茶（冲泡，不加糖）','input');
      await click(row+' .menu-choose');
      assert.equal(await evaluate(`document.querySelector('${row} .item-food').value`),'ingredient_fdc_171917');
      await choose(row+' .item-grams','240','input');
      await click('#estimateMeal');
      assert.equal(await evaluate("document.querySelector('#mealResult').textContent"),'');
      await click(row+' .item-confirmed');
      await click('#estimateMeal');
      result.manual_tea_test_grams = 240;
      result.manual_tea_result = await until("!busy && document.querySelector('#mealResult').textContent");
      assert.equal(result.manual_tea_result,'合计 2.4 千卡');
      assert(await evaluate(`document.querySelector('${row} .item-sources a').href.includes('fdc.nal.usda.gov')`));
      await browser.capture(join(output,'confirmed-tea.png'));
      await choose('#mode','single');
    }
    checks.push({...sample,...result});
  }
  assert.deepEqual(browser.errors,[]);
  await writeFile(join(output,'verification.json'),JSON.stringify({
    viewport:[1440,900], real_original_images:true, advisory_only:true, checks,
  },null,2)+'\n');
  console.log(checks);
} finally {
  await browser.close();
}
