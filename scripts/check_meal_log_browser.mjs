import assert from 'node:assert/strict';
import {mkdir, writeFile} from 'node:fs/promises';
import {join, resolve} from 'node:path';
import {openBrowser} from './browser_client.mjs';

const output = resolve(process.env.FOOD_MEAL_LOG_OUTPUT || 'runs/setup/meal_log_browser');
const browser = await openBrowser(process.env.FOOD_APP_URL || 'http://127.0.0.1:8780/');
const {call, capture, choose, click, evaluate, until, upload} = browser;
const checks = [];
const logKey = 'foodcal_meals_v1';
const stored = () => evaluate(`JSON.parse(localStorage.getItem(${JSON.stringify(logKey)}))`);
const draft = () => evaluate(`Array.from(document.querySelectorAll('.meal-item'), row => ({
  name: row.querySelector('.item-food').value,
  grams: row.querySelector('.item-grams').value,
  confirmed: row.querySelector('.item-confirmed').checked
}))`);
const first = '.meal-item:first-child';
async function saveNewMeal(selector) {
  const before = (await stored()).length;
  await click(selector);
  await until(`JSON.parse(localStorage.getItem('${logKey}')).length === ${before + 1}`);
}

try {
  await mkdir(output, {recursive: true});
  await call('Emulation.setTimezoneOverride', {timezoneId: 'Asia/Shanghai'});
  await until("typeof info !== 'undefined' && info?.chinese_reference_foods.some(food => food.name === '米饭')");
  const legacyDate = '2026-11-18';
  const legacy = {
    id: 'legacy-entry', date: legacyDate, at: '2026-11-18T04:15:00.000Z', partial: true,
    kcal_low: 234, kcal_high: 287, grams: 100, items: [
      {name: '披萨', grams: 100, kcal_low: 234, kcal_high: 287},
      {name: '历史条目无匹配', grams: 12, kcal_low: 0, kcal_high: 0},
    ],
  };
  await evaluate(`localStorage.setItem(${JSON.stringify(logKey)}, ${JSON.stringify(JSON.stringify([legacy]))})`);
  await click('#mealLog summary');
  await until(`Array.from(document.querySelector('#mealLogDate').options).some(option => option.value === '${legacyDate}')`);
  await choose('#mealLogDate', legacyDate);
  assert((await evaluate("document.querySelector('#mealLogSummary').textContent")).includes('已估算部分合计 234.0–287.0 千卡'));
  assert.equal(await evaluate("document.querySelector('#clearMealLog').hidden"), true);
  checks.push('previous_local_date_lists_partial_estimate_and_limits_bulk_delete_to_today');

  await choose('#mode', 'multi');
  await click('#addManualItem');
  await click(first + ' .chinese-menu-search summary');
  await choose(first + ' .menu-query', '米饭', 'input');
  await click(first + ' .menu-choose');
  await choose(first + ' .item-grams', '120', 'input');
  await click(first + ' .item-confirmed');
  await click('#addManualItem');
  await choose('.meal-item:nth-child(2) .item-food', 'waffles');
  await click('.meal-item:nth-child(2) .item-defer');
  await click('#estimateMeal');
  await until("document.querySelector('#mealResult').textContent === '部分合计 139.2 千卡'");
  await saveNewMeal('#saveMeal');
  await until("document.querySelector('#mealLogStatus').textContent.includes('已保存')");
  let entries = await stored();
  assert.equal(entries.length, 2);
  const saved = entries.at(-1);
  assert.equal(saved.partial, true);
  assert.equal(saved.excluded_count, 1);
  assert.deepEqual(saved.items.map(food => [food.class_name, food.grams]), [['dfood_000', 120]]);
  assert.equal(await evaluate("document.querySelector('#mealLogDate').value"), saved.date);
  assert((await evaluate("document.querySelector('#mealLogSummary').textContent")).includes('已估算部分合计 139.2 千卡'));
  await click('#estimateMeal');
  await until("document.querySelector('#mealNote').textContent.includes('已保存到饮食记录')");
  assert.equal(await evaluate("document.querySelector('#saveMeal').disabled"), true);
  assert.equal((await stored()).length, 2);
  checks.push('actual_partial_meal_saves_confirmed_rows_only_and_unchanged_recompute_cannot_duplicate');

  await click('.meal-log-reuse');
  assert.deepEqual(await draft(), [{name: 'dfood_000', grams: '', confirmed: false}]);
  assert.equal(await evaluate("document.querySelector('#mealResult').textContent"), '');
  assert.equal(await evaluate("document.querySelector('#saveMeal').disabled"), true);
  assert.equal((await stored()).length, 2);
  await choose(first + ' .item-grams', '100', 'input');
  await click('#estimateMeal');
  await until("document.querySelector('#message').textContent.includes('勾选确认')");
  assert.equal(await evaluate("document.querySelector('#mealResult').textContent"), '');
  checks.push('reuse_builds_fresh_unconfirmed_rows_with_no_inherited_grams_or_logging');
  await click(first + ' .item-confirmed');
  await click('#estimateMeal');
  await until("document.querySelector('#mealResult').textContent === '合计 116.0 千卡'");
  await saveNewMeal('#saveMeal');
  await until("document.querySelector('#mealLogSummary').textContent.includes('已估算部分合计 255.2 千卡')");
  const repeated = (await stored()).at(-1);
  assert.equal(repeated.partial, false);
  assert.equal(repeated.items[0].grams, 100);
  assert.equal((await stored()).length, 3);
  checks.push('newly_confirmed_reuse_can_be_saved_and_day_sum_includes_each_saved_meal_once');

  await call('Page.reload', {ignoreCache: true});
  await until("typeof info !== 'undefined' && info && document.querySelector('#mealLogDate').options.length === 2");
  assert.deepEqual(await draft(), []);
  assert.equal((await stored()).length, 3);
  await click('#mealLog summary');
  await choose('#mealLogDate', legacyDate);
  await choose('#mode', 'multi');
  await click('#addManualItem');
  await choose(first + ' .item-food', 'waffles');
  await choose(first + ' .item-grams', '55', 'input');
  await evaluate("window.testConfirm = window.confirm; window.confirm = () => false");
  await click('.meal-log-reuse');
  assert.deepEqual(await draft(), [{name: 'waffles', grams: '55', confirmed: false}]);
  await evaluate("window.confirm = () => true");
  await click('.meal-log-reuse');
  await evaluate("window.confirm = window.testConfirm");
  assert.deepEqual(await draft(), [{name: 'pizza', grams: '', confirmed: false}]);
  assert((await evaluate("document.querySelector('#message').textContent")).includes('1 份未匹配'));
  assert.equal((await stored()).length, 3);
  checks.push('history_persists_and_legacy_exact_match_reuses_after_draft_replacement_consent');

  await call('Emulation.setDeviceMetricsOverride', {width: 390, height: 844, deviceScaleFactor: 1, mobile: false});
  await evaluate("document.querySelector('#mealLog').scrollIntoView({block:'start'})");
  assert(await evaluate('document.documentElement.scrollWidth <= innerWidth + 1'));
  await capture(join(output, 'meal_log_mobile.png'));
  checks.push('meal_log_fits_mobile_width');
  await click('.meal-log-delete');
  await until(`JSON.parse(localStorage.getItem('${logKey}')).length === 2`);
  assert.equal(await evaluate("document.querySelector('#mealLogDate').value"), saved.date);
  entries = await stored();
  assert.deepEqual(entries.map(entry => entry.id), [saved.id, repeated.id]);
  checks.push('deleting_a_prior_meal_keeps_today_and_updates_date_options');

  await choose('#mode', 'single');
  await choose('#recognitionProfile', 'open_food');
  await click('#singleMenu summary');
  await choose('#singleMenu .menu-query', '番茄炒蛋', 'input');
  await click('#singleMenu .menu-suggestion');
  assert.equal(await evaluate("document.querySelector('#food').value"), '');
  await click('#singleMenu .menu-choose');
  const recommendedClass = await evaluate("document.querySelector('#food').value");
  assert(recommendedClass.startsWith('dfood_'));
  await choose('#grams', '100', 'input');
  assert.equal(await evaluate("document.querySelector('#saveSingleMeal').disabled"), true);
  await click('#estimate');
  await until("document.querySelector('#result').textContent.includes('千卡') && !document.querySelector('#saveSingleMeal').disabled");
  await saveNewMeal('#saveSingleMeal');
  const fromRecommendation = (await stored()).at(-1);
  assert.equal(fromRecommendation.items[0].class_name, recommendedClass);
  assert.equal(fromRecommendation.items[0].grams, 100);
  assert.equal(fromRecommendation.partial, false);
  await click('#estimate');
  await until("document.querySelector('#note').textContent.includes('已保存到饮食记录')");
  assert.equal(await evaluate("document.querySelector('#saveSingleMeal').disabled"), true);
  assert.equal((await stored()).length, 3);
  checks.push('single_open_mode_saves_only_explicitly_adopted_recommendation_and_prevents_repeated_save');

  await choose('#recognitionProfile', 'chinese');
  await choose('#food', 'ice_cream');
  await choose('#grams', '100', 'input');
  await click('#estimate');
  await until("!document.querySelector('#saveSingleMeal').disabled");
  await choose('#food', 'pizza');
  assert.equal(await evaluate("document.querySelector('#result').textContent"), '');
  assert.equal(await evaluate("document.querySelector('#saveSingleMeal').disabled"), true);
  await click('#estimate');
  await until("document.querySelector('#singleEnergyRange').innerText.includes('234.0–287.0 千卡') && !document.querySelector('#saveSingleMeal').disabled");
  await saveNewMeal('#saveSingleMeal');
  const changedFood = (await stored()).at(-1);
  assert.deepEqual(changedFood.items.map(item => [item.class_name, item.grams]), [['pizza', 100]]);
  assert.equal((await stored()).length, 4);
  await click('.meal-log-entry:first-child .meal-log-reuse');
  assert.equal(await evaluate("document.querySelector('#mode').value"), 'multi');
  assert.deepEqual(await draft(), [{name: 'pizza', grams: '', confirmed: false}]);
  assert.equal((await stored()).length, 4);
  checks.push('single_chinese_mode_invalidates_changed_selection_and_reuses_saved_dish_into_new_meal');

  let recognizedPhoto;
  if (process.env.FOOD_MEAL_LOG_TEST_IMAGE) {
    await choose('#recognitionProfile', 'food101');
    await choose('#mode', 'single');
    await upload('#photo', resolve(process.env.FOOD_MEAL_LOG_TEST_IMAGE));
    const candidate = '#predictions .choose-prediction[data-food="hamburger"]';
    await until(`document.querySelector(${JSON.stringify(candidate)}) && !document.querySelector('#estimate').disabled`, 45000);
    assert.equal(await evaluate("document.querySelector('#food').value"), '');
    assert.equal(await evaluate("document.querySelector('#grams').value"), '');
    assert.equal(await evaluate("document.querySelector('#saveSingleMeal').disabled"), true);
    assert.equal((await stored()).length, 4);
    recognizedPhoto = await evaluate("Array.from(document.querySelectorAll('#predictions li'), item => item.textContent.trim())");
    assert(recognizedPhoto[0].includes('汉堡'));
    await click(candidate);
    assert.equal(await evaluate("document.querySelector('#food').value"), 'hamburger');
    await choose('#grams', '100', 'input');
    await click('#estimate');
    await until("document.querySelector('#result').textContent.includes('千卡') && !document.querySelector('#saveSingleMeal').disabled");
    assert.equal((await stored()).length, 4);
    await saveNewMeal('#saveSingleMeal');
    const recognized = (await stored()).at(-1);
    assert.deepEqual(recognized.items.map(item => [item.class_name, item.grams]), [['hamburger', 100]]);
    assert.equal((await stored()).length, 5);
    checks.push('real_food101_photo_saves_only_after_explicit_candidate_choice_and_user_weight');
  }

  if (process.env.FOOD_MEAL_LOG_CHECK_USDA) {
    await until("info.usda_reference_foods.some(food => food.id === 'fdc_2708615')");
    await choose('#recognitionProfile', 'food101');
    await choose('#mode', 'single');
    await evaluate("document.querySelector('#photo').value = ''; document.querySelector('#photo').dispatchEvent(new Event('change'))");
    await choose('#food', 'pizza');
    await choose('#singleMenu .usda-variant', 'fdc_2708615');
    await choose('#singleMenu .usda-measure', '303671');
    await click('#singleMenu .usda-serving-use');
    await click('#estimate');
    await until("document.querySelector('#result').textContent === '228.8 千卡' && !document.querySelector('#saveSingleMeal').disabled");
    await saveNewMeal('#saveSingleMeal');
    const fdcMeal = (await stored()).at(-1);
    assert.deepEqual(fdcMeal.items.map(item => [item.class_name, item.grams, item.kcal_low]), [['fdc_2708615', 86, 228.76]]);
    await click('.meal-log-entry:first-child .meal-log-reuse');
    assert.deepEqual(await draft(), [{name: 'fdc_2708615', grams: '', confirmed: false}]);
    checks.push('saved_usda_recipe_reuses_the_exact_source_id_without_copying_its_serving');
  }

  assert.deepEqual(browser.errors, []);
  await writeFile(join(output, 'verification.json'), JSON.stringify({
    passed: true, scope: 'Real local API and Chrome with user-entered example portions and a seeded legacy log entry.',
    checks, recognizedPhoto,
  }, null, 2) + '\n', {flag: 'wx'});
} finally {
  await browser.close();
}
