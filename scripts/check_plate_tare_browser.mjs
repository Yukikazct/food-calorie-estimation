import assert from 'node:assert/strict';
import {mkdir, writeFile} from 'node:fs/promises';
import {join, resolve} from 'node:path';
import {openBrowser} from './browser_client.mjs';

const output = resolve(process.env.FOOD_PLATE_TARE_OUTPUT || 'runs/portion_workflow_20261123/plate_tare');
const url = process.env.FOOD_APP_URL || 'http://127.0.0.1:8780/';
const browser = await openBrowser(url, {width: 390, height: 844});
const {choose, until, evaluate, click, capture} = browser;
const enter = (selector, value) => choose(selector, String(value), 'input');
const prop = (selector, name) =>
  evaluate(`document.querySelector(${JSON.stringify(selector)})[${JSON.stringify(name)}]`);
const contents = selector => prop(selector, 'textContent');
const mode = '#plate-total-weighing-mode';
const gross = '#plate-total-gross', tare = '#plate-total-tare', net = '#plate-total-input';
const reading = '#plate-total-net-reading';
const preview = '.plate-total-preview', apply = '.plate-total-apply', status = '.plate-total-status';
const rows = '.plate-total-results';
const item = i => `#mealItems .meal-item:nth-child(${i})`;
const checks = [];

async function previewDifference(grams) {
  assert.equal(await prop(preview, 'disabled'), false);
  await click(preview);
  await until("!document.querySelector('.plate-total-apply').disabled");
  const text = await contents(rows);
  assert(text.includes(`差值 ${new Intl.NumberFormat('zh-CN', {maximumFractionDigits: 2}).format(grams)} 克`), text);
  return text;
}

try {
  await mkdir(output, {recursive: true});
  await until("typeof info !== 'undefined' && info?.token");
  await click('#addManualItem');
  await click('#addManualItem');
  await choose(item(1) + ' .item-food', 'pizza');
  await choose(item(2) + ' .item-food', 'french_fries');
  await click('#openPlateTotal');
  assert.equal(await prop(mode, 'value'), 'net');
  await enter(net, 400);
  await choose(mode, 'gross');
  await enter(gross, 760.25);
  await enter(tare, 192.25);
  await enter('#plate-total-dish-1', 200.25);
  await click('#plateTotalDialog input[type="checkbox"]');
  const firstReading = await contents(reading);
  assert.match(firstReading, /568\s*克/);
  const firstPreview = await previewDifference(367.75);
  assert.equal(await prop(item(2) + ' .item-grams', 'value'), '');
  await capture(join(output, 'gross-tare-preview.png'));
  checks.push('760.25g gross minus 192.25g empty plate gives 568g, with a 367.75g preview after a 200.25g weighing');

  await enter(tare, 192.35);
  assert.equal(await prop(apply, 'disabled'), true);
  assert.equal(await contents(rows), '');
  await previewDifference(367.65);
  await enter(gross, 760.45);
  assert.equal(await prop(apply, 'disabled'), true);
  assert.equal(await contents(rows), '');
  await previewDifference(367.85);
  checks.push('editing either scale reading invalidates the previous preview until recalculation');

  for (const invalid of [760.45, 760.46]) {
    await enter(tare, invalid);
    assert.equal(await prop(preview, 'disabled'), true);
    assert.equal(await prop(apply, 'disabled'), true);
    assert.match(await contents(status), /连盘总重需要大于空盘重量/);
  }
  checks.push('empty plate equal to or heavier than the gross reading prevents adoption and preview');

  await enter(gross, 6000);
  await enter(tare, 1000);
  await previewDifference(4799.75);
  await enter(gross, 6000.01);
  assert.equal(await prop(preview, 'disabled'), true);
  assert.equal(await prop(apply, 'disabled'), true);
  assert.match(await contents(status), /5000 克以内/);
  checks.push('6000g gross is valid with a 1000g plate, and net 5000.01g is rejected');

  await choose(mode, 'net');
  assert.equal(await prop(net, 'value'), '400');
  const netPreview = await previewDifference(199.75);
  checks.push('switching to net mode ignores the invalid hidden gross reading and uses the net input');

  await choose(mode, 'gross');
  assert.equal(await prop(apply, 'disabled'), true);
  await enter(gross, 760.25);
  await enter(tare, 192.25);
  await previewDifference(367.75);
  await click(apply);
  assert.equal(await prop(item(1) + ' .item-grams', 'value'), '200.25');
  assert.equal(await prop(item(2) + ' .item-grams', 'value'), '367.75');
  for (const i of [1, 2]) {
    const field = item(i) + ' .item-confirmed';
    assert.equal(await prop(field, 'checked'), false);
    await click(field);
  }
  await click('#estimateMeal');
  await until("document.querySelector('#mealResult').textContent.startsWith('合计 ')");
  await click('#saveMeal');
  await until("document.querySelector('#mealLogList .meal-log-entry')");
  const stored = () => evaluate("JSON.parse(localStorage.getItem('foodcal_meals_v1')).at(-1)");
  const saved = await stored();
  assert.equal(saved.grams, 568);
  assert.deepEqual(saved.items.map(i => [i.grams, i.portion_method]), [[200.25, 'plate_measured'], [367.75, 'net_difference']]);
  assert.equal(saved.items.reduce((sum, i) => sum + Math.round(i.grams * 100), 0), 56800);
  await browser.call('Page.reload', {ignoreCache: true});
  await until("typeof info !== 'undefined' && info?.token");
  assert.deepEqual(await stored(), saved);
  if (!await prop('#mealLog', 'open')) await click('#mealLog summary');
  await evaluate("document.querySelector('#mealLogList').scrollIntoView({block: 'center'})");
  await capture(join(output, 'saved-tared-meal.png'));
  assert.equal(browser.errors.length, 0);
  checks.push('explicit adoption and confirmation persist the 568g diary total and both item origins after a reload');
  const result = {url, viewport: {width: 390, height: 844}, checks, firstReading, firstPreview, netPreview, saved};
  await writeFile(join(output, 'verification.json'), JSON.stringify(result, null, 2) + '\n');
  console.log(`Passed ${checks.length} tare workflow checks.`);
} finally {
  await browser.close();
}
