import assert from 'node:assert/strict';
import {mkdir, writeFile} from 'node:fs/promises';
import {join, resolve} from 'node:path';
import {openBrowser} from './browser_client.mjs';

const output = resolve(process.env.FOOD_WEIGHED_HISTORY_OUTPUT || 'runs/portion_workflow_20261123/weighed_history');
const browser = await openBrowser(process.env.FOOD_APP_URL || 'http://127.0.0.1:8780/', {width: 390, height: 844});
const {click, choose, evaluate, until, call} = browser;
const ready = () => until("document.readyState === 'complete' && typeof info !== 'undefined' && info?.token && window.weighedHistory");
const q = s => 'document.querySelector(' + JSON.stringify(s) + ')';
const input = (selector, n) => choose(selector, String(n), 'input');
const log = "JSON.parse(localStorage.getItem('foodcal_meals_v1') || '[]')";
const single = '#singlePersonal .weighed-history';
const first = '.meal-item:nth-child(1)', second = '.meal-item:nth-child(2)';
const checks = [];
try {
  await mkdir(output, {recursive: true});
  await ready();
  await choose('#recognitionProfile', 'food101');
  await choose('#mode', 'single');
  await choose('#food', 'pizza');
  assert(await evaluate(q(single) + '.hidden'));
  await input('#grams-scale-gross', 311.25);
  await input('#grams-scale-base', 190);
  await click('#singleForm .scale-use');
  assert.equal(await evaluate(q('#grams') + '.value'), '121.25');
  await click('#estimate');
  await until('!document.querySelector("#saveSingleMeal").disabled');
  await click('#saveSingleMeal');
  await until(log + '.length === 1');
  const original = (await evaluate(log))[0];
  assert.equal(original.items[0].portion_method, 'scale_net');
  await until('!' + q(single) + '.hidden');
  assert.match(await evaluate(q(single) + '.textContent'), /121\.25 克/);
  checks.push('real_single_dish_tare_saved_then_availability_refreshes_without_reselecting_food');

  await call('Page.reload', {ignoreCache:true});
  await ready();
  await choose('#recognitionProfile', 'food101');
  await choose('#mode', 'single');
  await choose('#food', 'pizza');
  assert.equal(await evaluate(q('#grams') + '.value'), '');
  await click(single + ' .weighed-history-use');
  assert.equal(await evaluate(q('#grams') + '.value'), '121.25');
  assert(await evaluate(q('#saveSingleMeal') + '.disabled'));
  await choose('#food', 'waffles');
  assert.equal(await evaluate(q('#grams') + '.value'), '');
  assert(await evaluate(q(single) + '.hidden'));
  checks.push('reload_never_applies_reference_automatically_explicit_choice_invalidates_estimate_and_switch_clears_grams');

  await choose('#mode', 'multi');
  await click('#addManualItem'); await choose(first + ' .item-food', 'pizza');
  await click('#addManualItem'); await choose(second + ' .item-food', 'waffles');
  await input(first + ' .item-grams', 90); await click(first + ' .item-confirmed');
  await input(second + ' .item-grams', 42); await click(second + ' .item-confirmed');
  await click(first + ' .weighed-history-use');
  assert.deepEqual(await evaluate("items.map(i => [i.className, i.grams, i.confirmed, i.portionMethod])"), [
    ['pizza','121.25',false,'history_portion'], ['waffles','42',true,'entered'],
  ]);
  await click('#estimateMeal');
  await until('document.querySelector("#message").textContent.includes("勾选确认")');
  assert(await evaluate(q('#saveMeal') + '.disabled'));
  assert(await evaluate('document.documentElement.scrollWidth <= innerWidth + 1'));
  await evaluate(q(first + ' .weighed-history') + '.scrollIntoView({block:"center"})');
  await browser.capture(join(output, 'measured-portion-mobile.png'));
  await click(first + ' .item-confirmed'); await click('#estimateMeal');
  await until('!document.querySelector("#saveMeal").disabled'); await click('#saveMeal');
  await until(log + '.length === 2');
  const after = await evaluate(log);
  assert.deepEqual(after[0],original); assert.equal(after[1].items[0].portion_method, 'history_portion');
  assert.equal(after[1].items[1].portion_method, 'entered');
  checks.push('one_mixed_dish_applied_with_other_dish_and_confirmation_intact_only_new_row_needs_reconfirmation',
    'saving_new_copy_uses_history_provenance_and_preserves_actual_weighing');

  const remove = '.meal-log-delete[data-id="' + original.id + '"]';
  await evaluate('window.confirm = () => true');
  await click(remove);
  await until(log + '.length === 1');
  assert.equal(await evaluate(q(first + ' .item-grams') + '.value'),'');
  assert.equal(await evaluate(q(first + ' .item-confirmed') + '.checked'),false);
  assert(await evaluate(q(first + ' .weighed-history') + '.hidden'));
  assert.equal(await evaluate(q(second + ' .item-grams') + '.value'),'42');
  assert.equal((await evaluate(log))[0].items[0].grams,121.25);
  checks.push('deleting_only_actual_source_clears_its_pending_reference_and_preserves_saved_copied_meal');

  // Deliberately include newer ineligible rows, ambiguous duplicate portions, an
  // older saved-last entry, a manual edit, a future record, and a same-name different ID.
  await evaluate(`window.testBase = Date.now() - 100000;
    window.rec = (id, seconds, items) => ({id, date:'2025-03-14', at:new Date(testBase + seconds*1000).toISOString(),
      grams:100, kcal_low:100, kcal_high:100, items});
    window.r = (class_name, grams, portion_method) => ({class_name,name:'测试同名菜',grams,portion_method,kcal_low:100,kcal_high:100});
    window.testRecords = [
      rec('latest-measured',30,[r('pizza',80,'plate_measured'),r('pizza',130.25,'plate_scale'),r('pizza',80,'plate_measured')]),
      rec('manual',70,[r('pizza',90,'manual_edit'),r('pizza',92,'entered'),r('pizza','89','plate_scale'),r('pizza',-4,'scale_net')]),
      rec('estimated',80,[r('pizza',97,'history_portion'),r('pizza',108,'conditional_menu'),r('pizza',109,'dish_median'),
        r('pizza',102,'public_photo'),r('pizza',100,'personal_photo'),r('pizza',98,'net_difference'),r('pizza',144,'piece_weight'),
        r('pizza',109,'serving'),r('pizza',838,'package_net'),r('pizza',5001,'scale_net'),r('waffles',301,'scale_net')]),
      rec('future',90000,[r('pizza',222,'scale_net')]),
      rec('older-appended-last',10,[r('pizza',60,'scale_net')]),
      rec('legacy',90,[{name:'披萨',grams:230,portion_method:'scale_net'}]),
    ]; writeMealLog(testRecords)`);
  const texts = () => evaluate('Array.from(' + q(first + ' .weighed-history') + ".querySelectorAll('button'), b => b.textContent)");
  assert.deepEqual(await texts(),['用 80 克作本次参考', '用 130.25 克作本次参考']);
  assert.match(await evaluate(q(first + ' .weighed-history') + '.textContent'), /同餐分开称了多份/);
  await click(first + ' .weighed-history-use:nth-child(2)');
  assert.equal(await evaluate(q(first + ' .item-grams') + '.value'),'130.25');
  await input(first + ' .item-grams', 132.5);
  await evaluate("writeMealLog(testRecords.filter(entry => entry.id !== 'latest-measured'))");
  assert.equal(await evaluate(q(first + ' .item-grams') + '.value'),'132.5');
  assert.deepEqual(await texts(),['用 60 克作本次参考']);
  checks.push('checks_exact_food_and_three_measured_methods_rejects_future_legacy_invalid_estimates_and_copies',
    'orders_by_real_timestamp_selects_distinct_weighed_servings_and_preserves_user_edits_when_source_changes');

  // Modify backing storage without emitting a same-window storage event; race the old button.
  await evaluate("window.testFiltered = testRecords.filter(e=>!['latest-measured','older-appended-last'].includes(e.id)); localStorage.setItem('foodcal_meals_v1',JSON.stringify(testFiltered))");
  await click(first + ' .weighed-history-use');
  assert.equal(await evaluate(q(first + ' .item-grams') + '.value'),'132.5');
  assert(await evaluate(q(first + ' .weighed-history') + '.hidden'));
  checks.push('stale_button_checks_latest_diary_before_applying');

  await call('Runtime.evaluate', {expression:"window.peer = open(location.href,'weighed-history-peer'); Boolean(peer)", userGesture:true});
  await until("peer.document.readyState === 'complete' && peer.location.origin === location.origin && peer.document.querySelector('#mealLog')");
  await evaluate("peer.localStorage.setItem('foodcal_meals_v1', JSON.stringify([rec('cross-tab', 50, [r('pizza', 77.5, 'scale_net')])]))");
  await until(q(first + ' .weighed-history') + ".textContent.includes('77.5 克')");
  await click(first + ' .weighed-history-use');
  assert.equal(await evaluate(q(first + ' .item-grams') + '.value'),'77.5');
  await evaluate("peer.localStorage.setItem('foodcal_meals_v1', JSON.stringify([rec('cross-tab', 50, [r('pizza', 81, 'manual_edit')])]))");
  await until(q(first + ' .weighed-history') + '.hidden && ' + q(first + ' .item-grams') + ".value===''");
  await evaluate('peer.close()');
  checks.push('real_second_tab_add_and_manual_edit_refresh_open_dish_and_invalidate_older_choice');

  assert.deepEqual(browser.errors, []);
  await writeFile(join(output, 'verification.json'), JSON.stringify({checks, mobile_viewport:[390,844],
    genuine_net_grams:121.25, before_tare:311.25, container_tare:190, script:'scripts/check_weighed_history_browser.mjs'},null,2)+'\n');
  console.log('Passed',checks.length,'weighed history scenarios');
} finally {
  await browser.close();
}
