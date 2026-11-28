import assert from 'node:assert/strict';
import {mkdir, writeFile} from 'node:fs/promises';
import {join, resolve} from 'node:path';
import {openBrowser} from './browser_client.mjs';

const width = Number(process.argv[2] || 390);
const output = resolve('runs/fpb_menu_web_v1/browser-' + width);
await mkdir(output, {recursive:true});
const browser = await openBrowser(process.env.FOOD_APP_URL || 'http://127.0.0.1:8780/', {width,height:844});
const {evaluate, choose, click, upload, until, capture} = browser;
try {
  await until('typeof info !== "undefined" && info?.instance_mass_model?.fused_portion_available && profile() === "open_food"');
  await choose('#openDetector','fpb_portions');
  await upload('#photo', resolve('runs/open_food_browser_inputs_v1/rice.png'));
  await until('!busy && lastDetectionMetadata?.method === "fpb_portions"',95000);
  const summary = await evaluate('items.map(item => ({id:item.id, mass:item.regions[0].massEstimate, grams:item.grams, confirmed:item.confirmed}))');
  assert(summary.every(item => !item.confirmed && !item.grams));
  const rice = summary.find(item => item.mass?.source_class === 'rice');
  assert(rice && rice.mass.confirmed === false);
  const prefix = '.meal-item[data-id="' + rice.id + '"]';
  const field = prefix + ' .item-grams', confirm = prefix + ' .item-confirmed';
  const prop = (sel, key) => evaluate('document.querySelector('+JSON.stringify(sel)+').' + key);
  const expectedGrams = Number(rice.mass.estimated_g.toFixed(1));
  assert.equal(await prop(prefix+' .item-mass-estimate','textContent'), '参考份量约 '+expectedGrams+' 克');
  assert.equal(await prop(prefix+' .item-evidence','open'), false);
  await click(prefix+' .item-evidence > summary');
  const method = await prop(prefix+' .item-mass-note','textContent');
  assert(method.includes('FPB 原版 '+Number(rice.mass.original_g.toFixed(2))+' 克'));
  assert(method.includes('25%') && method.includes('75%'));
  assert(await evaluate('document.querySelector('+JSON.stringify(prefix+' .item-recheck')+').checkVisibility()'));
  await click(prefix+' .item-evidence > summary');
  assert.equal(await prop(prefix+' .item-use-photo-weight','hidden'),true);
  await click(prefix+' .matched-source-use[data-food="dfood_000"]');
  await click(prefix+' .item-use-photo-weight');
  const grams = expectedGrams;
  assert.equal(Number(await prop(field,'value')),grams);
  assert.equal(await prop(confirm,'checked'),false);
  await click(confirm);
  await click('#estimateMeal');
  await until('!busy && document.getElementById("mealResult").textContent.includes("千卡")');
  const kcal = Number((grams*1.16).toFixed(2));
  assert((await prop('#mealResult','textContent')).includes(kcal.toFixed(1)));
  await click('#saveMeal');
  await until('JSON.parse(localStorage.getItem("foodcal_meals_v1") || "[]").length > 0');
  const entry = await evaluate('JSON.parse(localStorage.getItem("foodcal_meals_v1"))[0].items[0]');
  assert.equal(entry.portion_method,'fused_photo_model');
  assert.equal(entry.kcal_low,kcal);
  assert.equal(entry.kcal_high,kcal);
  await evaluate('document.querySelector('+JSON.stringify(prefix+' .item-mass-estimate')+').scrollIntoView({block:"center"})');
  await capture(join(output,'portion.png'));
  await choose('#openDetector','open');
  await click('#detectFoods');
  assert.equal(await prop('#redetectConfirm','hidden'),false);
  await click('#cancelRedetect');
  assert.equal(Number(await prop(field,'value')),grams);
  assert.equal(await prop(confirm,'checked'),true);
  await choose(prefix+' .item-food','pizza');
  assert.equal(await prop(field,'value'),'');
  assert.equal(await prop(confirm,'checked'),false);
  const checks = {width, regions:summary.length, original_g:rice.mass.original_g, fused_g:rice.mass.estimated_g,
    adopted_g:grams, sourced_kcal:kcal, user_confirmed_before_saving:true, replace_cancellation_kept_meal:true,
    changed_dish_cleared_estimate:true};
  await writeFile(join(output,'verification.json'), JSON.stringify(checks, null, 2)+'\n');
  console.log(checks);
} finally {
  await browser.close();
}
