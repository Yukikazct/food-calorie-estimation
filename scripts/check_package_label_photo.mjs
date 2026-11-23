import assert from 'node:assert/strict';
import {mkdir, writeFile} from 'node:fs/promises';
import {join, resolve} from 'node:path';
import {openBrowser} from './browser_client.mjs';

const output = resolve(process.env.FOOD_LABEL_OCR_OUTPUT || 'runs/portion_workflow_20261123/package_ocr/browser');
const fixtures = resolve('data/raw/package_label_ocr_v1');
const browser = await openBrowser(process.env.FOOD_APP_URL || 'http://127.0.0.1:8780/', {width: 390, height: 844});
const {until, evaluate, click, choose, upload, capture} = browser;
const root = '#singleMenu .package-label';
const photo = root + '-photo';
const status = photo + '-status';
const value = selector => evaluate(`document.querySelector(${JSON.stringify(selector)}).value`);
const visible = selector => evaluate(`!document.querySelector(${JSON.stringify(selector)}).hidden`);
try {
  await mkdir(output, {recursive: true});
  await until("typeof info !== 'undefined' && info?.package_label_photo_ready");
  await choose('#mode', 'single');
  await click(root + ' > summary');
  await click(photo + ' summary');
  await choose(root + '-energy', '999', 'input');
  await upload(photo + '-file', join(fixtures, 'fda-lasagna.png'));
  await click(photo + '-read');
  await until(`document.querySelector(${JSON.stringify(status)}).textContent.includes('Calories 280')`);
  assert.equal(await value(root + '-energy'), '999');
  assert.equal(await value('#food'), '');
  await capture(join(output, 'label-preview.png'));
  await click(photo + '-use');
  assert.equal(await value(root + '-energy'), '280');
  assert.equal(await value(root + '-basis'), '227');
  assert.equal(await value(root + '-unit'), 'kcal');
  assert.equal(await value('#food'), '');
  await choose(root + '-name', 'FDA 示例千层面', 'input');
  await click(root + '-activate');
  await choose('#grams', '113.5', 'input');
  await click('#estimate');
  await until("document.querySelector('#result').textContent === '140.0 千卡'");
  await click('#saveSingleMeal');
  await until("document.querySelector('#mealLogList .meal-log-entry')");
  const diary = await evaluate("JSON.parse(localStorage.getItem('foodcal_meals_v1')).at(-1).items[0]");
  assert.equal(diary.package_label.energy, 280);
  assert.equal(diary.package_label.basis_grams, 227);
  assert.equal(diary.grams, 113.5);

  if (!(await evaluate(`document.querySelector(${JSON.stringify(photo)}).open`))) await click(photo + ' summary');
  await upload(photo + '-file', join(fixtures, 'fda-pretzels.png'));
  await click(photo + '-read');
  await until(`document.querySelector(${JSON.stringify(status)}).textContent.includes('没读到唯一')`);
  assert(!(await visible(photo + '-use')));
  assert.equal(await value(root + '-energy'), '280');
  assert.equal(browser.errors.length, 0);
  await writeFile(join(output, 'verification.json'), JSON.stringify({width:390, diary,
    positive:'FDA single-column lasagna example, 280 kcal per 227g',
    abstention:'FDA dual-column pretzel example', untouched_before_apply:true}, null, 2) + '\n');
  console.log('Package label OCR and dual-column abstention passed in Chrome');
} finally {
  await browser.close();
}
