import assert from 'node:assert/strict';
import {mkdir, writeFile} from 'node:fs/promises';
import {join, resolve} from 'node:path';
import {openBrowser} from './browser_client.mjs';

const output = resolve(process.env.FOOD_SCALE_OUTPUT || 'runs/portion_workflow_v3/plate_scale');
await mkdir(output,{recursive:true});
const browser = await openBrowser(process.env.FOOD_APP_URL || 'http://127.0.0.1:8780/',{width:390,height:844});
const {evaluate, until, click, choose, upload} = browser;
const field = async (selector, value) => choose(selector,String(value),'input');
const text = selector => evaluate(`document.querySelector(${JSON.stringify(selector)}).textContent`);
try {
  await until("typeof info !== 'undefined' && info?.open_food_recognizer?.ready && profile() === 'open_food'");
  assert(await evaluate("document.querySelector('#openPlateScale').disabled"));
  await upload('#photo',resolve('data/raw/chinese_public_examples_v1/kung_pao_chicken.jpg'));
  await until("document.querySelectorAll('.meal-item').length===2 && !busy",100000);
  const source = async id => {
    const selector = `.matched-source-use[data-food="${id}"]`;
    const item = await evaluate(`document.querySelector('${selector}').closest('.meal-item').dataset.id`);
    await click(selector);
    return item;
  };
  const chicken = await source('usda_chinese_kung_pao_chicken'), rice = await source('dfood_000');
  const row = id => `.meal-item[data-id="${id}"]`;
  const grams = id => evaluate(`document.querySelector('${row(id)} .item-grams').value`);
  const confirmed = id => evaluate(`document.querySelector('${row(id)} .item-confirmed').checked`);
  const step = async (n,id,value) => {
    await choose('#plate-scale-dish-'+n,id);
    await field('#plate-scale-reading-'+n,value);
  };
  await field(row(chicken)+' .item-grams',175);
  await click(row(chicken)+' .item-confirmed');
  await click('#openPlateScale');
  await field('#plateScaleBase',320.5);
  await step(1,chicken,500.5);
  await click('#plateScaleNext');
  await step(2,rice,570.5);
  await click('#plateScaleNext');
  await step(3,rice,620.5);
  assert.match(await text('#plateScaleSummary'), /180 克（原填 175 克）/);
  assert.match(await text('#plateScaleSummary'), /120 克/);
  await field('#plate-scale-reading-1',510.5);
  assert.match(await text('#plateScaleSummary'), /190 克/);
  assert.match(await text('#plateScaleSummary'), /110 克/);
  await field('#plate-scale-reading-1',500.5);
  await field('#plate-scale-reading-2',480);
  assert(await evaluate("document.querySelector('#plateScaleApply').disabled"));
  await field('#plate-scale-reading-2',570.5);
  await click('#plateScaleUndo');
  assert.match(await text('#plateScaleSummary'), /70 克/);
  await click('#plateScaleNext');
  await step(3,rice,620.5);
  await browser.capture(join(output,'mobile-additions.png'));
  assert(await evaluate("document.querySelector('#plateScaleDialog').scrollWidth<=document.querySelector('#plateScaleDialog').clientWidth+1"));
  await click('#plateScaleCancel');
  assert.equal(await grams(chicken),'175'); assert(await confirmed(chicken)); assert.equal(await grams(rice),'');
  await click('#openPlateScale');
  await choose('#plateScaleMode','remove');
  await field('#plateScaleBase',620.5);
  await step(1,chicken,440.5);
  await click('#plateScaleNext');
  await step(2,rice,320.5);
  assert.match(await text('#plateScaleSummary'),/120 克/);
  await click('#plateScaleApply');
  assert.equal(await grams(chicken),'180'); assert.equal(await grams(rice),'120');
  assert.equal(await confirmed(chicken),false); assert.equal(await confirmed(rice),false);
  await click(row(chicken)+' .item-confirmed'); await click(row(rice)+' .item-confirmed');
  await click('#estimateMeal');
  await until("document.querySelector('#mealResult').textContent==='合计 371.4 千卡' && !busy");
  const calories = await text('#mealResult');
  await click('#saveMeal');
  await until("document.querySelector('#mealLogList').textContent.includes('逐道实称')");
  assert.deepEqual(await evaluate("JSON.parse(localStorage.getItem('foodcal_meals_v1'))[0].items.map(i=>i.portion_method)"),
    ['plate_scale','plate_scale']);
  await click('#openPlateScale');
  await field('#plateScaleBase',0); await step(1,rice,119.75);
  await click('#plateScaleApply');
  assert.equal(await grams(rice),'119.75'); assert.equal(await grams(chicken),'180');
  assert.equal(await confirmed(rice),false); assert(await confirmed(chicken));
  assert.equal(await text('#mealResult'),'');
  assert.deepEqual(browser.errors,[]);
  await writeFile(join(output,'verification.json'),JSON.stringify({photo:'kung_pao_chicken.jpg',
    weights_are_entered_test_readings:true,adding:{base:320.5,after:[500.5,570.5,620.5],named_grams:[180,120]},
    removing:{base:620.5,after:[440.5,320.5],named_grams:[180,120]},
    nutrition_output:calories,decimal_grams:119.75,correction_updates_adjacent_weights:true,
    cancel_preserves_confirmed_portions:true,invalid_direction_blocked:true,unchanged_row_retains_confirmation:true,
    diary_distinguishes_measured_portions:true,
    viewport_width:390},null,2)+'\n');
  console.log('Verified mixed-plate scale workflow:',calories);
} finally {
  await browser.close();
}
