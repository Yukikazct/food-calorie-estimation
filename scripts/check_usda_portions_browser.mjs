import assert from 'node:assert/strict';
import {mkdir, writeFile} from 'node:fs/promises';
import {join, resolve} from 'node:path';
import {openBrowser} from './browser_client.mjs';

const output = resolve(process.env.FOOD_USDA_OUTPUT || 'runs/usda_household_portions_v1');
const photo = resolve(process.argv[2] || 'data/raw/food-101/images/french_fries/1008163.jpg');
const width = Number(process.env.FOOD_USDA_WIDTH || 1200);
const browser = await openBrowser(process.env.FOOD_APP_URL || 'http://127.0.0.1:8780/', {width});
const {until, evaluate, click, choose, upload, capture} = browser;
const checks = [];
try {
  await until("typeof info !== 'undefined' && info?.usda_reference_foods?.length === 34 && info?.model_ready");
  await choose('#recognitionProfile', 'food101');
  await choose('#mode', 'single');
  assert(await evaluate("document.querySelector('#singleMenu .usda-serving').hidden"));
  await upload('#photo', photo);
  await until("!document.querySelector('#recognize').disabled");
  await click('#recognize');
  await until("document.querySelector('#predictions [data-food=french_fries]') && !document.querySelector('#recognize').disabled");
  assert.equal(await evaluate("document.querySelector('#food').value"), '');
  assert(await evaluate("document.querySelector('#singleMenu .usda-serving').hidden"));
  await click('#predictions [data-food=french_fries]');
  await until("document.querySelector('#food').value === 'french_fries' && !document.querySelector('#singleMenu .usda-serving').hidden");
  assert.equal(await evaluate("document.querySelector('#grams').value"), '');
  checks.push('selecting_real_food101_candidate_surfaces_only_matching_choices_without_applying_grams');
  await choose('#singleMenu .usda-variant', 'fdc_170698');
  await choose('#singleMenu .usda-measure', '87096');
  await click('#singleMenu .usda-serving button[data-count="0.5"]');
  assert.equal(await evaluate("document.querySelector('#singleMenu .usda-serving-count').value"), '0.5');
  assert.equal(await evaluate("document.querySelector('#grams').value"), '');
  assert.match(await evaluate("document.querySelector('#singleMenu .usda-serving-result').textContent"), /58\.5 克/);
  assert.match(await evaluate("document.querySelector('#singleMenu .usda-serving-source').href"), /\/170698\/nutrients$/);
  await click('#singleMenu .usda-serving-use');
  assert.equal(await evaluate("document.querySelector('#grams').value"), '58.5');
  await click('#estimate');
  await until("document.querySelector('#result').textContent === '182.5 千卡'");
  assert.match(await evaluate("document.querySelector('#sources a').href"), /\/170698\/nutrients$/);
  checks.push('explicit_adoption_of_half_medium_fries_matches_same_fdc_energy_and_link');
  await choose('#singleMenu .usda-variant', '');
  assert.equal(await evaluate("document.querySelector('#food').value"), 'french_fries');
  assert(await evaluate("document.querySelector('#singleMenu .usda-measures').hidden"));
  await click('#estimate');
  await until("document.querySelector('#singleEnergyRange').innerText.includes('86.6–182.5 千卡')");
  checks.push('legacy_generic_range_can_be_restored_with_same_explicit_grams');
  await choose('#food', 'pizza');
  assert.equal(await evaluate("document.querySelector('#grams').value"), '');
  checks.push('switching_to_another_dish_discards_previous_reference_grams');

  await evaluate("document.querySelector('#photo').value = ''; document.querySelector('#photo').dispatchEvent(new Event('change'));");
  await choose('#mode', 'multi');
  await click('#addManualItem');
  const row = '#mealItems .meal-item';
  await choose(row + ' .item-food', 'pizza');
  await choose(row + ' .usda-variant', 'fdc_2708615');
  await choose(row + ' .usda-measure', '303671');
  await click(row + ' .usda-serving button[data-count="2"]');
  await choose(row + ' .usda-serving-count', '0.75', 'input');
  assert.match(await evaluate(`document.querySelector('${row} .usda-serving-result').textContent`), /64\.5 克/);
  await click(row + ' .usda-serving button[data-count="1"]');
  await click(row + ' .usda-serving-use');
  assert.equal(await evaluate(`document.querySelector('${row} .item-grams').value`), '86');
  assert.equal(await evaluate(`document.querySelector('${row} .item-confirmed').checked`), false);
  await click(row + ' .item-confirmed');
  await click('#estimateMeal');
  await until("document.querySelector('#mealResult').textContent === '合计 228.8 千卡'");
  assert.match(await evaluate("document.querySelector('.item-sources a').href"), /\/2708615\/nutrients$/);
  checks.push('matched_serving_applied_per_item_still_requires_confirm_and_estimates_meal');
  assert(await evaluate('document.documentElement.scrollWidth <= document.documentElement.clientWidth'));
  assert.deepEqual(browser.errors, []);
  await mkdir(output, {recursive: true});
  await evaluate("document.querySelector('#portionPanel').scrollIntoView()");
  await capture(join(output, 'browser.png'));
  await writeFile(join(output, 'browser_verification.json'), JSON.stringify({status: 'passed', checks}, null, 2) + '\n');
  console.log(checks);
} catch (error) {
  console.error(await evaluate(`({
    profile: document.querySelector('#recognitionProfile')?.value,
    mode: document.querySelector('#mode')?.value,
    food: document.querySelector('#food')?.value,
    predictions: document.querySelector('#predictions')?.textContent,
    message: document.querySelector('#message')?.textContent,
    servingHidden: document.querySelector('#singleMenu .usda-serving')?.hidden,
  })`));
  throw error;
} finally {
  await browser.close();
}
