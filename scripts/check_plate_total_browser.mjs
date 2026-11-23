import assert from 'node:assert/strict';
import {mkdir, writeFile} from 'node:fs/promises';
import {join, resolve} from 'node:path';
import {openBrowser} from './browser_client.mjs';

const output = resolve(process.env.FOOD_PLATE_TOTAL_OUTPUT || 'runs/portion_workflow_20261123/plate_total');
const browser = await openBrowser(process.env.FOOD_APP_URL || 'http://127.0.0.1:8780/', {width: 390, height: 844});
const {until, evaluate, click, choose, capture} = browser;
const set = (selector, value) => choose(selector, value, 'input');
const checked = selector => evaluate(`document.querySelector(${JSON.stringify(selector)}).checked`);
const value = selector => evaluate(`document.querySelector(${JSON.stringify(selector)}).value`);
const contents = selector => evaluate(`document.querySelector(${JSON.stringify(selector)}).textContent`);
const trigger = '#openPlateTotal', dialog = '#plateTotalDialog';
const preview = dialog + ' .plate-total-preview', apply = dialog + ' .plate-total-apply';
const status = dialog + ' .plate-total-status';
const first = '#mealItems .meal-item:first-child';
const second = '#mealItems .meal-item:nth-child(2)';
const checks = [];
try {
  await mkdir(output, {recursive: true});
  await until("typeof info !== 'undefined' && info?.token");
  await click('#addManualItem');
  await click('#addManualItem');
  assert(await evaluate("document.querySelector('#openPlateTotal').disabled"));
  await choose(first + ' .item-food', 'pizza');
  await choose(second + ' .item-food', 'french_fries');
  await set(first + ' .item-grams', '180');
  await click(first + ' .item-confirmed');
  await click(trigger);
  assert.equal(await value('#plate-total-dish-1'), '');
  assert.match(await evaluate("document.querySelector('#plate-total-dish-1').placeholder"), /原填 180 克/);
  await set('#plate-total-input', '160');
  await set('#plate-total-dish-1', '180');
  await click(dialog + ' input[type=checkbox]');
  assert.match(await contents(status), /剩余重量不足/);
  assert(await evaluate("document.querySelector('.plate-total-preview').disabled"));
  checks.push('requires_complete_dishes_and_rejects_inconsistent_scale_inputs');

  await set('#plate-total-input', '250.23');
  await set('#plate-total-dish-2', '70.23');
  assert.match(await contents(status), /一致/);
  await set('#plate-total-dish-2', '70');
  assert.match(await contents(status), /相差 0\.23 克/);
  await set('#plate-total-dish-2', '');
  await click(preview);
  await until("document.querySelector('.plate-total-results').children.length === 2");
  assert.match(await contents(dialog + ' .plate-total-results'), /差值 70\.23 克/);
  assert.equal(await value(second + ' .item-grams'), '');
  await capture(join(output, 'mobile-reconciliation.png'));
  await click(dialog + ' .plate-total-cancel');
  assert.equal(await value(second + ' .item-grams'), '');
  assert(await checked(first + ' .item-confirmed'));
  checks.push('exact_difference_is_a_preview_until_explicit_adoption');

  await click(trigger);
  await set('#plate-total-input', '250.23');
  await set('#plate-total-dish-1', '180');
  await click(dialog + ' input[type=checkbox]');
  await click(preview);
  await until("!document.querySelector('.plate-total-apply').disabled");
  await click(apply);
  assert.equal(await value(first + ' .item-grams'), '180');
  assert.equal(await value(second + ' .item-grams'), '70.23');
  assert(!(await checked(first + ' .item-confirmed')));
  assert(!(await checked(second + ' .item-confirmed')));
  await click(first + ' .item-confirmed');
  await click(second + ' .item-confirmed');
  await click('#estimateMeal');
  await until("document.querySelector('#mealResult').textContent.startsWith('合计 ')");
  await click('#saveMeal');
  await until("document.querySelector('#mealLogList .meal-log-entry')");
  const persisted = await evaluate("JSON.parse(localStorage.getItem('foodcal_meals_v1')).at(-1)");
  assert.equal(persisted.grams, 250.23);
  assert.equal(persisted.items[0].portion_method, 'plate_measured');
  assert.equal(persisted.items[1].portion_method, 'net_difference');
  assert.match(await contents('#mealLogList'), /实称净重差值/);
  checks.push('meal_total_is_conserved_and_diary_preserves_distinct_mass_origins');

  await set(first + ' .item-grams', '190');
  assert.equal(await value(first + ' .item-grams'), '190');
  assert.equal(await value(second + ' .item-grams'), '', 'a changed measured input invalidates its old net difference');
  assert(!(await checked(second + ' .item-confirmed')));
  assert.equal(await contents('#mealResult'), '');
  await click(first + ' .item-confirmed');
  await click('#estimateMeal');
  await until("document.querySelector('#message').textContent.includes('克数')");
  assert(await evaluate("document.querySelector('#saveMeal').disabled"));
  assert.deepEqual(await evaluate("JSON.parse(localStorage.getItem('foodcal_meals_v1')).at(-1)"), persisted);
  checks.push('editing_a_measured_weight_clears_the_dependent_difference_and_keeps_the_saved_meal');

  await choose(second + ' .item-food', 'pizza');
  assert.equal(await value(second + ' .item-grams'), '');
  assert.equal(await contents('#mealResult'), '');
  checks.push('food_change_clears_estimated_weight_and_total');

  // DFood-TJ development plate 001793. The net input is the sum of the published dish weights.
  await choose('#recognitionProfile', 'chinese');
  const meals = ['杂粮饭', '青菜', '清蒸肉丸', '白菜肉丸'];
  for (const [i, dish] of meals.entries()) {
    await click('#addManualItem');
    const row = `#mealItems .meal-item:nth-child(${i + 1})`;
    await click(row + ' .chinese-menu-search summary');
    await set(row + ' .menu-query', dish);
    await click(row + ' .menu-choose');
  }
  await click(trigger);
  await set('#plate-total-input', '568');
  await set('#plate-total-dish-1', '202');
  await set('#plate-total-dish-2', '125');
  await click(dialog + ' input[type=checkbox]');
  await click(preview);
  await until("document.querySelector('.plate-total-results').children.length === 4");
  assert.match(await contents(dialog + ' .plate-total-results'), /实称 202 克.*实称 125 克.*参考估计 99\.93 克.*参考估计 141\.07 克/);
  const evidence = await contents(dialog + ' .plate-total-evidence');
  assert.match(evidence, /覆盖 76\/99 餐，来自 12 位参与者/);
  assert.match(evidence, /11\.21 克.*26\.66 克.*DFood-TJ 实称数据来源/);
  await capture(join(output, 'mobile-conditional.png'));
  await click(apply);
  for (const [i, grams] of ['202', '125', '99.93', '141.07'].entries()) {
    const row = `#mealItems .meal-item:nth-child(${i + 1})`;
    assert.equal(await value(row + ' .item-grams'), grams);
    assert(!(await checked(row + ' .item-confirmed')));
    await click(row + ' .item-confirmed');
  }
  await click('#estimateMeal');
  await until("document.querySelector('#mealResult').textContent.startsWith('合计 ')");
  await click('#saveMeal');
  await until("document.querySelector('#mealLogList .meal-log-foods').textContent.includes('同菜样本估计')");
  const conditional = await evaluate("JSON.parse(localStorage.getItem('foodcal_meals_v1')).at(-1)");
  assert.equal(conditional.grams, 568);
  assert.deepEqual(conditional.items.map(item => item.portion_method),
    ['plate_measured', 'plate_measured', 'conditional_menu', 'conditional_menu']);
  checks.push('four_supported_plates_keep_weighed_inputs_and_match_fixed_development_replay');

  const previewSameTotal = async () => {
    await click(trigger);
    await set('#plate-total-input', '568');
    await click(dialog + ' input[type=checkbox]');
    await click(preview);
    await until("!document.querySelector('.plate-total-apply').disabled");
  };
  await previewSameTotal();
  await click(dialog + ' input[type=checkbox]');
  assert(await evaluate("document.querySelector('.plate-total-apply').disabled"));
  assert.equal(await contents(dialog + ' .plate-total-results'), '');
  await click(dialog + ' .plate-total-cancel');
  assert.equal(await value('#mealItems .meal-item:nth-child(3) .item-grams'), '99.93');
  assert(await checked(first + ' .item-confirmed'));
  checks.push('withdrawing_completeness_discards_candidate_and_cancel_leaves_previous_draft_intact');

  await click('#addManualItem');
  const rowAt = i => `#mealItems .meal-item:nth-child(${i})`;
  for (const [i, expected] of ['202', '125', '', ''].entries()) {
    assert.equal(await value(rowAt(i + 1) + ' .item-grams'), expected,
      'adding a dish invalidates all estimates from the previous four-dish list');
    if (!expected) assert(!(await checked(rowAt(i + 1) + ' .item-confirmed')));
  }
  await click(rowAt(5) + ' .item-remove');
  await previewSameTotal();
  await click(apply);
  await set(rowAt(3) + ' .item-grams', '95');
  assert.equal(await value(rowAt(3) + ' .item-grams'), '95');
  assert.equal(await value(rowAt(4) + ' .item-grams'), '');
  assert(!(await checked(rowAt(4) + ' .item-confirmed')));
  assert.equal(await value(first + ' .item-grams'), '202');
  assert.equal(await value(second + ' .item-grams'), '125');
  checks.push('menu_change_clears_all_conditional_weights_and_manual_override_retains_its_input_only');

  await previewSameTotal();
  await click(apply);
  await choose(rowAt(3) + ' .item-food', 'pizza');
  assert.equal(await value(rowAt(3) + ' .item-grams'), '');
  assert.equal(await value(rowAt(4) + ' .item-grams'), '');
  assert.equal(await value(first + ' .item-grams'), '202');
  assert(!(await checked(rowAt(4) + ' .item-confirmed')));
  await click(rowAt(3) + ' .chinese-menu-search summary');
  await set(rowAt(3) + ' .menu-query', '清蒸肉丸');
  await click(rowAt(3) + ' .menu-choose');
  await previewSameTotal();
  await click(apply);
  await click(rowAt(3) + ' .item-remove');
  assert.equal(await value(rowAt(3) + ' .item-grams'), '', 'removing a dish invalidates its sibling estimate');
  assert.equal(await value(second + ' .item-grams'), '125');
  checks.push('renaming_or_deleting_a_dish_clears_related_estimates_and_preserves_measured_rows');

  await choose(first + ' .item-food', 'pizza');
  await click(trigger);
  await set('#plate-total-input', '568');
  await click(dialog + ' input[type=checkbox]');
  await click(preview);
  await until("document.querySelector('.plate-total-status').textContent.includes('没有足够的实称中餐样本')");
  assert(await evaluate("document.querySelector('.plate-total-apply').disabled"));
  assert.equal(await contents(dialog + ' .plate-total-results'), '');
  assert.equal(browser.errors.length, 0);
  checks.push('unsupported_menu_returns_no_weights');
  await click(dialog + ' .plate-total-cancel');

  const storedMeal = id => evaluate(`JSON.parse(localStorage.foodcal_meals_v1).find(e=>e.id===${JSON.stringify(id)})`);
  const editSaved = async (entry, grams) => {
    await click(`.meal-log-edit[data-id="${entry.id}"]`);
    await set('#mealLogEditGrams', String(grams));
    await click('#mealLogEditSave');
    await until("document.querySelector('#mealLogEdit').hidden");
  };
  await editSaved(persisted, 180);
  assert.deepEqual(await storedMeal(persisted.id), persisted, 'no-op edits preserve original scale provenance');
  await editSaved(persisted, 230);
  const edited = await storedMeal(persisted.id);
  assert.equal(edited.grams, 300.23);
  assert.equal(edited.items[0].portion_method, 'manual_edit');
  assert.deepEqual(edited.items[1], {...persisted.items[1], portion_method:'prior_plate_estimate', original_portion_method:'net_difference'});
  assert.deepEqual(await storedMeal(conditional.id), conditional);
  await editSaved(conditional, 192);
  const recalculated = await storedMeal(conditional.id);
  assert.equal(recalculated.grams, 558);
  assert.deepEqual(recalculated.items[1], conditional.items[1]);
  for (const i of [2, 3]) {
    assert.deepEqual(recalculated.items[i], {...conditional.items[i], portion_method:'prior_plate_estimate', original_portion_method:'conditional_menu'});
  }
  await browser.call('Page.reload', {ignoreCache:true});
  await until("typeof info !== 'undefined' && info?.token");
  if (!await evaluate("document.querySelector('#mealLog').open")) await click('#mealLog summary');
  const entryRows = await evaluate("Array.from(document.querySelectorAll('.meal-log-entry'),row=>row.textContent)");
  assert.equal(entryRows.length,2);
  assert(entryRows.every(text => text.includes('沿用旧整盘估计，待复核')));
  assert(entryRows.every(text => !text.includes('整盘实称净重差值') && !text.includes('按整盘净重与同菜样本估计')));
  checks.push('saved_meal_edit_preserves_prior_grams_and_kcal_and_marks_all_stale_plate_origins_after_reload');
  await writeFile(join(output, 'verification.json'), JSON.stringify({viewport: 390, checks, persisted, conditional, evidence}, null, 2) + '\n');
  console.log(`Passed ${checks.length} weighed-plate browser checks`);
} finally {
  await browser.close();
}
