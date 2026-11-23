import assert from 'node:assert/strict';
import {mkdir, writeFile} from 'node:fs/promises';
import {join, resolve} from 'node:path';
import {openBrowser} from './browser_client.mjs';

const output = resolve(process.env.FOOD_PIECE_OUTPUT || 'runs/piece_weights_v1/browser');
await mkdir(output, {recursive: true});
const browser = await openBrowser(process.env.FOOD_APP_URL || 'http://127.0.0.1:8780/', {width:390, height:844});
const {evaluate, click, choose, until} = browser;
const node = s => 'document.querySelector(' + JSON.stringify(s) + ')';
const read = (s, key) => evaluate(node(s) + '.' + key);
const entries = () => evaluate("JSON.parse(localStorage.getItem('foodcal_meals_v1') || '[]')");
const checks = [];

async function selectMenu(scope, name) {
  await click(scope + ' .chinese-menu-search summary');
  await choose(scope + ' .menu-query', name, 'input');
  await click(scope + ' .menu-choose');
}

async function setSample(panel, unit, count, mass, eaten) {
  if (!await read(panel, 'open')) await click(panel + ' summary');
  await choose(panel + ' .piece-unit', unit);
  await choose(panel + ' .piece-weighed', count, 'input');
  await choose(panel + ' .piece-net', mass, 'input');
  await choose(panel + ' .piece-eaten', eaten, 'input');
}

try {
  await until("typeof info !== 'undefined' && info?.chinese_reference_foods?.length && document.querySelector('#recognitionProfile').value !== 'food101'");
  await choose('#mode', 'single');
  const single = '#singleForm .piece-weights';
  await selectMenu('#singleMenu', '虾饺');
  await setSample(single, '个', '4', '128', '2.5');
  assert.equal(await read(single + ' .piece-result', 'textContent'), '平均每个 32 克，实吃约 80 克。');
  assert.equal(await read('#grams', 'value'), '');
  for (const [field, value] of [['weighed','0'], ['net','-12'], ['eaten',''], ['eaten','157'], ['eaten','0.00001']]) {
    const selector = single + ' .piece-' + field;
    const old = await read(selector, 'value');
    await choose(selector, value, 'input');
    assert(await read(single + ' .piece-use', 'disabled'));
    assert.equal(await read('#grams', 'value'), '');
    await choose(selector, old, 'input');
  }
  assert(await evaluate('document.documentElement.scrollWidth <= innerWidth'));
  await evaluate(node(single) + '.scrollIntoView({block:"center"})');
  await browser.capture(join(output, 'piece-preview-mobile.png'));
  await click(single + ' .piece-use');
  assert.equal(await read('#grams', 'value'), '80');
  await click('#estimate'); await until('document.querySelector("#result").textContent === "128.0 千卡"');
  await click('#saveSingleMeal');
  await until('document.querySelector(".meal-log-foods")?.textContent.includes("实称 4 个共 128 克，实吃 2.5 个")');
  let records = await entries();
  assert.equal(records.length, 1);
  const original = records[0].items[0];
  assert.equal(original.portion_method, 'piece_weight');
  assert.deepEqual(original.piece_weight, {unit:'个', weighed_count:4, net_grams:128, eaten_count:2.5});
  assert.equal(original.grams, 80);
  checks.push('real_single_dish_fractional_portion_preview_and_save', 'invalid_and_out_of_range_input_does_not_apply');

  await browser.call('Page.reload', {ignoreCache:true});
  await until('document.querySelector("#addManualItem:enabled") && document.querySelector(".meal-log-edit")');
  await choose('#mode','single');
  await selectMenu('#singleMenu', '荠菜肉圆');
  await click(single + ' summary');
  assert(await read(single + ' .piece-reuse', 'hidden'));
  await selectMenu('#singleMenu','虾饺');
  await click(single + ' summary');
  await until('!' + node(single + ' .piece-reuse') + '.hidden');
  assert.equal(await read(single + ' .piece-reuse','textContent'), '沿用上次实称 · 4 个共 128 克');
  await click(single + ' .piece-reuse');
  assert.equal(await read(single + ' .piece-weighed','value'), '4');
  assert.equal(await read(single + ' .piece-net','value'), '128');
  assert.equal(await read(single + ' .piece-eaten','value'), '');
  assert.equal(await read('#grams','value'), '');
  await choose(single + ' .piece-eaten','3','input');
  assert.equal(await read(single + ' .piece-result','textContent'), '平均每个 32 克，实吃约 96 克。');
  assert.equal(await read('#grams','value'), '');
  checks.push('only_same_recipe_can_reuse_saved_weighing_and_the_new_meal_has_no_default_quantity');
  if (!await read('#mealLog', 'open')) await click('#mealLog summary');
  assert((await read('.meal-log-foods','textContent')).includes('实称 4 个共 128 克，实吃 2.5 个'));
  await click('.meal-log-edit');
  await click('#mealLogEditSave');
  await until('document.querySelector("#mealLogEdit").hidden');
  assert.deepEqual((await entries())[0].items[0], original);
  await click('.meal-log-edit');
  await choose('#mealLogEditGrams','81','input'); await click('#mealLogEditSave');
  await until('document.querySelector("#mealLogEdit").hidden');
  records = await entries();
  assert.equal(records[0].items[0].portion_method, 'manual_edit');
  assert(!('piece_weight' in records[0].items[0]));
  assert.equal(records[0].kcal_low, 129.6);
  await click(single + ' .piece-reuse');
  assert(await read(single + ' .piece-reuse','hidden'));
  assert((await read(single + ' .piece-result','textContent')).includes('记录已变更'));
  checks.push('saved_math_survives_reload_and_unchanged_save', 'real_correction_replaces_the_old_portion_evidence');

  await choose('#mode', 'multi');
  await click('#addManualItem');
  const first = '.meal-item:nth-child(1)', second = '.meal-item:nth-child(2)';
  const firstPanel = first + ' .piece-weights', secondPanel = second + ' .piece-weights';
  await selectMenu(first, '荠菜肉圆');
  await setSample(firstPanel, '颗', '4', '136', '2.5');
  await click('#addManualItem'); // redraws the first row while its sample is still being entered
  assert.equal(await read(firstPanel + ' .piece-net', 'value'), '136');
  assert.equal(await read(firstPanel + ' .piece-eaten', 'value'), '2.5');
  assert.equal(await read(firstPanel + ' .piece-unit', 'value'), '颗');
  if (!await read(firstPanel, 'open')) await click(firstPanel + ' summary');
  await click(firstPanel + ' .piece-use');
  assert.equal(await read(first + ' .item-grams', 'value'), '85');
  assert(!await read(first + ' .item-confirmed', 'checked'));
  await click(first + ' .item-confirmed');
  await selectMenu(second, '葱油冬瓜');
  await setSample(secondPanel, '片', '3', '150', '2');
  await click(secondPanel + ' .piece-use');
  assert.equal(await read(second + ' .item-grams', 'value'), '100');
  assert.equal(await read(first + ' .item-grams', 'value'), '85');
  assert(await read(first + ' .item-confirmed', 'checked'));
  await click(second + ' .item-confirmed'); await click('#estimateMeal');
  await until('document.querySelector("#mealResult").textContent === "合计 307.5 千卡"');
  await click('#saveMeal'); await until('document.querySelectorAll(".meal-log-entry").length === 2');
  records = await entries();
  assert.deepEqual(records[1].items.map(i=>i.portion_method), ['piece_weight','piece_weight']);
  assert.deepEqual(records[1].items.map(i=>i.piece_weight.unit), ['颗','片']);
  await evaluate(node('#mealLogList')+'.scrollIntoView({block:"center"})');
  await browser.capture(join(output,'piece-diary-mobile.png'));
  await selectMenu(second, '米饭');
  assert.equal(await read(second + ' .item-grams', 'value'), '');
  assert.equal(await read(secondPanel + ' .piece-net', 'value'), '');
  assert.equal(await read(first + ' .item-grams', 'value'), '85');
  assert(await read(first + ' .item-confirmed', 'checked'));
  checks.push('redraw_preserves_piece_input_per_dish', 'mixed_meal_keeps_both_formulas_and_confirmations_separate',
    'changing_a_dish_clears_only_its_derived_grams_and_sample');
  assert.deepEqual(browser.errors, []);
  await writeFile(join(output, 'verification.json'), JSON.stringify({passed:true, viewport:[390,844], checks,
    single:{grams:80,kcal:128,source:original.piece_weight}, corrected_single:{grams:81,kcal:129.6},
    mixed:records[1].items.map(i=>({dish:i.name, grams:i.grams, source:i.piece_weight})), mixed_kcal:records[1].kcal_low,
    scope:'Weighed and eaten numbers are user-entered examples. Chrome drives the normal dish menu, portion controls, estimates, diary and edit flow.'},null,2)+'\n');
  console.log(checks);
} finally { await browser.close(); }
