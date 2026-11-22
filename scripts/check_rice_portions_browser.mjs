import assert from 'node:assert/strict';
import {mkdir, writeFile} from 'node:fs/promises';
import {join, resolve} from 'node:path';
import {openBrowser} from './browser_client.mjs';

const output = resolve(process.env.FOOD_RICE_OUTPUT || 'runs/rice_portion_browser');
const photo = 'data/raw/chinese_public_examples_v1/kung_pao_chicken.jpg';
await mkdir(output, {recursive: true});
const browser = await openBrowser(process.env.FOOD_APP_URL || 'http://127.0.0.1:8780/', {width: 390, height: 844});
const {click, choose, evaluate, until, upload} = browser;
const checks = [];
try {
  await until("typeof info !== 'undefined' && info?.open_food_recognizer?.ready && profile() === 'open_food'");
  await upload('#photo', resolve(photo));
  await until("document.querySelectorAll('.meal-item').length === 2 && !busy", 100000);
  async function rowFor(food) {
    return evaluate(`document.querySelector('.matched-source-use[data-food="${food}"]').closest('.meal-item').dataset.id`);
  }
  const rice = `.meal-item[data-id="${await rowFor('dfood_000')}"]`;
  const chicken = `.meal-item[data-id="${await rowFor('usda_chinese_kung_pao_chicken')}"]`;
  assert.notEqual(rice, chicken);
  assert(await evaluate("Array.from(document.querySelectorAll('.portion-photos')).every(panel => panel.hidden)"));
  await click(chicken + ' .matched-source-use');
  await choose(chicken + ' .item-grams', '180', 'input');
  await click(chicken + ' .item-confirmed');
  await click(rice + ' .matched-source-use');
  assert.equal(await evaluate(`document.querySelector('${rice} .item-food').value`), 'dfood_000');
  assert.equal(await evaluate(`document.querySelector('${rice} .item-grams').value`), '');
  checks.push('photo_regions_offer_exact_sourced_choices_without_filling_grams');

  const riceGuide = rice + ' .portion-photos';
  await click(riceGuide + ' summary');
  await until(`document.querySelectorAll('${riceGuide} .portion-photo-use:not(:disabled)').length === 3`);
  assert.deepEqual(await evaluate(`Array.from(document.querySelectorAll('${riceGuide} img'), img => img.naturalWidth)`), [360, 360, 360]);
  assert.equal(await evaluate(`document.querySelector('${riceGuide} a').href`), 'https://doi.org/10.57760/sciencedb.28012');
  assert.equal(await evaluate('document.documentElement.scrollWidth <= innerWidth'), true);
  await evaluate(`document.querySelector('${riceGuide}').scrollIntoView({block: 'center'})`);
  await browser.capture(join(output, 'rice-portions-mobile.png'));
  await click(riceGuide + ' [data-grams="155"]');
  assert.equal(await evaluate(`document.querySelector('${rice} .item-grams').value`), '155');
  assert.equal(await evaluate(`document.querySelector('${rice} .item-confirmed').checked`), false);
  assert.equal(await evaluate(`document.querySelector('${chicken} .item-confirmed').checked`), true);
  await click(rice + ' .item-confirmed');
  await click('#estimateMeal');
  await until("document.querySelector('#mealResult').textContent === '合计 412.0 千卡' && !busy");
  await choose(rice + ' .item-grams', '120', 'input');
  assert.equal(await evaluate("document.querySelector('#mealResult').textContent"), '');
  await click(rice + ' .item-confirmed');
  await click('#estimateMeal');
  await until("document.querySelector('#mealResult').textContent === '合计 371.4 千卡' && !busy");
  checks.push('three_measured_photos_visible_on_mobile_and_isolated_to_rice',
    'explicit_155g_reference_and_manual_120g_overwrite_use_selected_energy');
  await click(riceGuide + ' [data-grams="100"]');
  await choose(rice + ' .item-food', 'pizza');
  assert.equal(await evaluate(`document.querySelector('${riceGuide}').hidden`), true);
  assert.equal(await evaluate(`document.querySelector('${rice} .item-grams').value`), '');
  checks.push('changing_dish_removes_reference_derived_grams');

  await browser.call('Page.reload', {ignoreCache: true});
  await until("typeof info !== 'undefined' && info?.model_ready && profile() === 'open_food'");
  await choose('#mode', 'single');
  await click('#singleMenu .chinese-menu-search summary');
  await choose('#singleMenu .menu-query', '米饭', 'input');
  await click('#singleMenu .menu-choose');
  await click('#singleMenu .portion-photos summary');
  await until("document.querySelector('#singleMenu [data-grams=\"219\"]:enabled')");
  await click('#singleMenu [data-grams="219"]');
  await click('#estimate');
  await until("document.querySelector('#result').textContent === '254.0 千卡' && !busy");
  checks.push('single_dish_estimate_also_uses_explicit_photo_portion');

  await choose('#mode', 'multi');
  await upload('#photo', resolve('data/raw/chinese_public_examples_v1/mapo_tofu.jpg'));
  await until("!busy && document.querySelector('.matched-source-use[data-food=\"omni_recipe_1\"]')", 100000);
  const tofuRow = `.meal-item[data-id="${await rowFor('omni_recipe_1')}"]`;
  const choices = await evaluate(`Array.from(document.querySelectorAll('${tofuRow} .matched-source-use'), b => b.textContent)`);
  assert(choices.some(label => label.includes('香港食物安全中心')));
  assert(choices.some(label => label.includes('OmniFood8K')));
  assert.equal(await evaluate(`document.querySelector('${tofuRow} .item-grams').value`), '');
  await click(tofuRow + ' [data-food="omni_recipe_1"]');
  assert.equal(await evaluate(`document.querySelector('${tofuRow} .item-food').value`), 'omni_recipe_1');
  assert(await evaluate(`document.querySelector('${tofuRow} .portion-photos').hidden`));
  checks.push('two_mapo_tofu_recipes_are_named_separately_and_only_chosen_recipe_is_applied');
  assert.deepEqual(browser.errors, []);
  await writeFile(join(output, 'verification.json'), JSON.stringify({
    passed: true, photo, checks, manual_chicken_grams: 180,
    rice_photo_reference_grams: 155, reference_meal_kcal: 412, corrected_rice_grams: 120, corrected_meal_kcal: 371.4,
    scope: 'Real local dish recognition and web controls. Portion choices in this workflow are demonstration inputs.',
  }, null, 2) + '\n');
  console.log(checks);
} finally {
  await browser.close();
}
