import assert from 'node:assert/strict';
import {mkdir, writeFile} from 'node:fs/promises';
import {join, resolve} from 'node:path';
import {openBrowser} from './browser_client.mjs';

const output = resolve(process.env.FOOD_PORTION_GALLERY_OUTPUT || 'runs/portion_photo_gallery_v2/browser');
const source = 'https://doi.org/10.57760/sciencedb.28012';
const referenceFoods = [
  ['dfood_000', '米饭', [100, 155, 219]],
  ['dfood_015', '杂粮饭', [156, 207, 289]],
  ['dfood_018', '青菜', [110, 132, 150]],
  ['dfood_019', '炒豆芽', [86, 105, 127]],
  ['dfood_029', '炒西葫芦', [106, 126, 149]],
  ['dfood_030', '葱油冬瓜', [113, 132, 146]],
  ['dfood_034', '荠菜肉圆', [81, 97, 123]],
  ['dfood_039', '清蒸肉丸', [68, 81, 99]],
  ['dfood_136', '蚝油西兰花', [112, 130, 150]],
];
await mkdir(output, {recursive: true});
const browser = await openBrowser(process.env.FOOD_APP_URL || 'http://127.0.0.1:8780/', {width: 390, height: 844});
const {evaluate, click, choose, until} = browser;
const selector = value => 'document.querySelector(' + JSON.stringify(value) + ')';
const read = (control, property) => evaluate(selector(control) + '.' + property);

async function pickFood(scope, name) {
  await until(selector(scope + ' .chinese-menu-search summary'));
  await click(scope + ' .chinese-menu-search summary');
  await choose(scope + ' .menu-query', name, 'input');
  await click(scope + ' .menu-choose');
}

async function openGuide(scope) {
  const guide = scope + ' .portion-photos';
  await click(guide + ' summary');
  await until('Array.from(' + selector(guide) + '.querySelectorAll(".portion-photo-use:enabled")).length === 3');
  return guide;
}

try {
  await until('typeof info !== "undefined" && info?.portion_photo_guides?.dfood_136 && document.querySelector("#mode:enabled") && document.querySelector("#recognitionProfile").value !== "food101"');
  await choose('#mode', 'single');
  const single = '#singleMenu';
  for (const [id, name, grams] of referenceFoods) {
    await pickFood(single, name);
    assert.equal(await read('#food', 'value'), id);
    assert.equal(await read('#grams', 'value'), '');
    const panel = selector(single + ' .portion-photos');
    assert(await evaluate('!' + panel + '.open && !' + panel + '.querySelector("img")'));
    assert.equal(await read(single + ' .portion-photos a', 'textContent'), '');
    const guide = await openGuide(single);
    const cards = await evaluate(`Array.from(${panel}.querySelectorAll(".portion-photo-use"), button => {
      const img = button.querySelector("img"), rect = button.getBoundingClientRect();
      return {grams: Number(button.dataset.grams), id: button.dataset.food, alt: img.alt,
        label: button.getAttribute("aria-label"), width: img.naturalWidth, height: img.naturalHeight,
        x: rect.left, y: rect.top, right: rect.right};
    })`);
    assert.deepEqual(cards.map(card => card.grams), grams);
    assert(cards.every(card => card.id === id && card.width === 360 && card.height === 360
      && card.label.includes(name) && card.label.includes(String(card.grams)) && card.alt.includes(name)
      && card.x >= 0 && card.right <= 390 && Math.abs(card.y - cards[0].y) <= 1));
    assert(cards[0].right <= cards[1].x && cards[1].right <= cards[2].x);
    assert.equal(await read(guide + ' a', 'href'), source);
    assert.equal(await read(guide + ' a', 'textContent'), 'DFood-TJ V3 · Jin 等');
    assert(await evaluate('document.documentElement.scrollWidth <= innerWidth'));
    if (id === 'dfood_034') {
      await evaluate(panel + '.scrollIntoView({block:"center"})');
      await browser.capture(join(output, 'single-meatballs-mobile.png'));
    }
    await click(guide + ' [data-grams="' + grams[1] + '"]');
    assert.equal(await read('#grams', 'value'), String(grams[1]));
  }
  await click('#estimate');
  await until('document.querySelector("#result").textContent === "61.6 千卡"');
  await pickFood(single, '菠菜');
  assert.equal(await read('#grams', 'value'), '');
  assert.equal(await read('#result', 'textContent'), '');
  assert(await read(single + ' .portion-photos', 'hidden'));
  assert(!await evaluate(selector(single + ' .portion-photos img')));

  await choose('#mode', 'multi');
  await click('#addManualItem'); await click('#addManualItem');
  const first = '.meal-item:nth-child(1)', second = '.meal-item:nth-child(2)';
  await pickFood(first, '清蒸肉丸');
  await pickFood(second, '葱油冬瓜');
  const firstGuide = await openGuide(first), secondGuide = await openGuide(second);
  await click(firstGuide + ' [data-grams="81"]');
  await click(first + ' .item-confirmed');
  await click(secondGuide + ' [data-grams="132"]');
  assert.equal(await read(first + ' .item-grams', 'value'), '81');
  assert(await read(first + ' .item-confirmed', 'checked'));
  assert(!await read(second + ' .item-confirmed', 'checked'));
  await click(second + ' .item-confirmed'); await click('#estimateMeal');
  await until('document.querySelector("#mealResult").textContent === "合计 242.6 千卡"');
  const dishResults = await evaluate('Array.from(document.querySelectorAll(".meal-item .item-note"), node => node.textContent)');
  assert.equal(dishResults.length, 2);
  assert.equal(await read(first + ' .item-sources a', 'href'), source);
  assert.equal(await read(second + ' .item-sources a', 'href'), source);
  await choose(second + ' .item-grams', '100', 'input');
  assert.equal(await read('#mealResult', 'textContent'), '');
  assert(await read(first + ' .item-confirmed', 'checked'));
  assert(!await read(second + ' .item-confirmed', 'checked'));
  await click(second + ' .item-confirmed'); await click('#estimateMeal');
  await until('document.querySelector("#mealResult").textContent === "合计 234.7 千卡"');
  await evaluate(selector(secondGuide) + '.scrollIntoView({block:"center"})');
  await browser.capture(join(output, 'mixed-meal-mobile.png'));
  assert.deepEqual(browser.errors, []);
  const result = {passed: true, viewport: [390, 844], reference_foods: referenceFoods, guide_source: source,
    checked: ['27 visible photos in ascending left-to-right weight order, source, alt text and labels',
      'changing a dish clears the previous image choice, visual cards, credits, and estimate',
      'unrepresented dish hides the guide', 'two mixed-meal rows preserve separate weights and confirmations'],
    meal: [{name:'清蒸肉丸', grams:81}, {name:'葱油冬瓜', grams:132}], total_kcal:242.6,
    corrected_winter_melon_grams:100, corrected_total_kcal:234.7, item_notes:dishResults};
  await writeFile(join(output, 'verification.json'), JSON.stringify(result, null, 2) + '\n');
  console.log('Verified 9 dishes, 27 photos and 2 recalculated mixed-meal totals.');
} finally {
  await browser.close();
}
