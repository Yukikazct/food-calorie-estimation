import assert from 'node:assert/strict';
import {mkdir, writeFile} from 'node:fs/promises';
import {join, resolve} from 'node:path';
import {openBrowser} from './browser_client.mjs';

const output = resolve(process.env.FOOD_PHOTO_COMPARE_OUTPUT || 'runs/personal_photo_comparison_v1/browser');
await mkdir(output, {recursive:true});
const browser = await openBrowser(process.env.FOOD_APP_URL || 'http://127.0.0.1:8780/', {width:390,height:844});
const {click,choose,evaluate,upload,until} = browser;
const node = selector => 'document.querySelector('+JSON.stringify(selector)+')';
const read = (selector,attr) => evaluate(node(selector)+'.'+attr);
const file = resolve('data/raw/chinese_public_examples_v1/kung_pao_chicken.jpg');
const checks = [];

async function selectRice(scope) {
  await click(scope+' .chinese-menu-search summary');
  await choose(scope+' .menu-query','米饭','input');
  await click(scope+' .menu-choose');
}
async function saveExample(n, vessel) {
  const panel = '#singlePersonal';
  await upload(panel+' .personal-portion-file',resolve('foodcal/static/portion-photos/rice-'+n+'.jpg'));
  await choose(panel+' .personal-portion-grams',String(n),'input');
  await choose(panel+' .personal-portion-vessel',vessel,'input');
  await click(panel+' .personal-portion-save');
  await until('Array.from('+node(panel)+'.querySelectorAll(".personal-portion-use")).some(b => b.textContent.includes("'+n+' 克"))');
}
async function selectReference(panel, grams) {
  const selector = panel+' .personal-reference-select';
  const key = await evaluate('Array.from('+node(selector)+'.options).find(o=>o.text.includes("'+grams+' 克")).value');
  await choose(selector,key);
  await until(node(panel+' .personal-saved-photo')+'.naturalWidth > 0');
}

try {
  await until("typeof info !== 'undefined' && info?.open_food_recognizer?.ready && profile() === 'open_food'");
  await choose('#mode','single'); await selectRice('#singleMenu');
  const single = '#singlePersonal .personal-portions';
  await click(single+' summary');
  await saveExample(100, '白碗'); await saveExample(155, '金属小盘');
  assert(await read(single+' .personal-portion-comparison','hidden'));
  assert.equal(await read('#grams','value'),'');
  checks.push('saving_reference_without_a_current_meal_does_not_suggest_a_weight');

  await choose('#mode','multi'); await upload('#photo',file);
  await until("document.querySelectorAll('.meal-item').length === 2 && !busy",100000);
  const riceId = await evaluate('document.querySelector(\'.matched-source-use[data-food="dfood_000"]\').closest(".meal-item").dataset.id');
  const row = '.meal-item[data-id="'+riceId+'"]';
  const chickenId = await evaluate('document.querySelector(\'.matched-source-use[data-food="usda_chinese_kung_pao_chicken"]\').closest(".meal-item").dataset.id');
  const other = '.meal-item[data-id="'+chickenId+'"]';
  await click(other+' .matched-source-use'); await choose(other+' .item-grams','180','input'); await click(other+' .item-confirmed');
  await click(row+' .matched-source-use');
  const panel = row+' .personal-portions', pair = panel+' .personal-photo-pair';
  await click(panel+' summary');
  await until('!'+node(panel+' .personal-portion-comparison')+'.hidden');
  assert.equal(await read(panel+' .personal-reference-select','value'),'');
  assert.equal(await evaluate(node(pair)+'.getClientRects().length'),0);
  await selectReference(panel,155);
  const cropDimensions = await evaluate('['+node(panel+' canvas')+'.width, '+node(panel+' canvas')+'.height]');
  const crop = await evaluate(node(panel+' canvas')+'.toDataURL()');
  assert.equal(await read(pair+' figcaption','textContent'),'本次照片 · 本菜区域');
  assert.equal(await read(pair+' figure:last-child figcaption','textContent'),'金属小盘 · 实称 155 克');
  assert.equal(await read(row+' .item-grams','value'),'');
  await click(panel+' .personal-view-full');
  const full = await evaluate(node(panel+' canvas')+'.toDataURL()');
  assert.notEqual(crop,full);
  assert.equal(await read(pair+' figcaption','textContent'),'本次照片 · 整餐');
  await click(panel+' .personal-view-full');
  assert.equal(await evaluate(node(panel+' canvas')+'.toDataURL()'),crop);
  await selectReference(panel,100);
  assert.equal(await read(row+' .item-grams','value'),'');
  assert.equal(await read(pair+' figure:last-child figcaption','textContent'),'白碗 · 实称 100 克');
  await selectReference(panel,155);
  const rects = await evaluate(`Array.from(${node(pair)}.querySelectorAll('figure'), figure => {
    const r = figure.getBoundingClientRect(); return {left:r.left,right:r.right,top:r.top};
  })`);
  assert.equal(rects.length,2); assert(Math.abs(rects[0].top-rects[1].top)<=1);
  assert(rects[0].left>=0 && rects[0].right<=rects[1].left && rects[1].right<=390);
  assert(await evaluate('document.documentElement.scrollWidth<=innerWidth'));
  await evaluate(node(pair)+'.scrollIntoView({block:"center"})');
  await browser.capture(join(output,'rice-region-reference-mobile.png'));
  await click(panel+' .personal-compare-use');
  assert.equal(await read(row+' .item-grams','value'),'155');
  assert(!await read(row+' .item-confirmed','checked'));
  assert(await read(other+' .item-confirmed','checked'));
  assert.equal(await read(other+' .item-grams','value'),'180');
  await click(row+' .item-confirmed'); await click('#estimateMeal');
  await until('document.querySelector("#mealResult").textContent === "合计 412.0 千卡" && !busy');
  checks.push('known_rice_region_and_both_saved_weights_show_side_by_side_on_390px',
    'switching_reference_and_whole_or_crop_keeps_weight_unchanged_until_explicit_apply',
    'adopting_155g_only_affects_the_selected_rice_row');

  await click('#addManualItem');
  const manual = '.meal-item:nth-child(3)';
  await selectRice(manual); const manualGuide = manual+' .personal-portions';
  await click(manualGuide+' summary'); await selectReference(manualGuide,100);
  assert.equal(await read(manualGuide+' .personal-photo-pair figcaption','textContent'),'本次照片 · 整餐');
  assert(await read(manualGuide+' .personal-view-full','hidden'));
  assert.equal(await evaluate(node(manualGuide+' canvas')+'.toDataURL()'),full);
  assert.equal(await read(manual+' .item-grams','value'),'');
  checks.push('manual_unlocated_dish_shows_labeled_full_meal_and_keeps_empty_weight');

  await choose('#mode','single');
  await until('!busy',100000);
  await selectRice('#singleMenu'); await click(single+' summary'); await selectReference(single,100);
  assert.equal(await read(single+' .personal-photo-pair figcaption','textContent'),'本次照片');
  assert(await read(single+' .personal-view-full','hidden'));
  assert.equal(await evaluate(node(single+' canvas')+'.toDataURL()'),full);
  await click(single+' .personal-compare-use');
  assert.equal(await read('#grams','value'),'100');
  await evaluate('Array.from('+node(single)+'.querySelectorAll(".personal-portion-card")).find(e => e.textContent.includes("白碗")).querySelector(".personal-portion-delete").click()');
  await until(node(single+' .personal-reference-select')+'.value === ""');
  assert.equal(await evaluate(node(single+' .personal-photo-pair')+'.getClientRects().length'),0);
  assert.equal(await read('#grams','value'),'100');
  checks.push('single_dish_shows_full_current_photo_and_deleted_reference_clears_only_the_comparison');
  assert.deepEqual(browser.errors,[]);
  await writeFile(join(output,'verification.json'),JSON.stringify({passed:true,viewport:[390,844],
    meal_photo:file, crop_dimensions:cropDimensions, checks, reference_grams:155, chicken_grams:180, total_kcal:412,
    scope:'Real local open-food recognition and two sourced rice example photos loaded through the personal reference form. User choices are demonstration inputs.'},null,2)+'\n');
  console.log(checks);
} finally {await browser.close();}
