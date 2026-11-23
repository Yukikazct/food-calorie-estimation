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
const crop = root + '-crop';
const value = selector => evaluate(`document.querySelector(${JSON.stringify(selector)}).value`);
const visible = selector => evaluate(`!document.querySelector(${JSON.stringify(selector)}).hidden`);
async function drawCrop(bounds) {
  const rect = await evaluate(`(() => {
    const image = document.querySelector(${JSON.stringify(crop + '-frame img')});
    image.scrollIntoView({block:'center'});
    const {left, top, width, height} = image.getBoundingClientRect();
    return {left, top, width, height};
  })()`);
  assert(rect.width > 100 && rect.height > 80);
  const [left, top, right, bottom] = bounds;
  const move = (type, fx, fy, buttons) => browser.call('Input.dispatchMouseEvent', {
    type, x: rect.left + fx * rect.width, y: rect.top + fy * rect.height,
    button:'left', buttons, clickCount:type === 'mouseMoved' ? 0 : 1,
  });
  await move('mousePressed', left, top, 1);
  await move('mouseMoved', right, bottom, 1);
  await move('mouseReleased', right, bottom, 0);
  assert(await visible(crop + '-box'));
  const fractions = await evaluate(`(() => {
    const s = document.querySelector(${JSON.stringify(crop + '-box')}).style;
    return [s.left,s.top,s.width,s.height].map(v => parseFloat(v)/100);
  })()`);
  const expected = [left,top,right-left,bottom-top];
  assert(fractions.every((n,i) => Math.abs(n-expected[i]) < .015));
  return fractions;
}
try {
  await mkdir(output, {recursive: true});
  await until("typeof info !== 'undefined' && info?.package_label_photo_ready");
  await choose('#mode', 'single');
  await click(root + ' > summary');
  await click(photo + ' summary');
  await choose(root + '-energy', '999', 'input');
  await upload(photo + '-file', join(fixtures, 'fda-lasagna.png'));
  await until(`!document.querySelector(${JSON.stringify(crop)}).hidden`);
  await click(crop + ' > summary');
  const blankBounds = await drawCrop([.03,.72,.24,.93]);
  await click(photo + '-read');
  await until(`document.querySelector(${JSON.stringify(status)}).textContent.includes('没读到唯一')`);
  assert(!(await visible(photo + '-use')));
  assert.equal(await value(root + '-energy'), '999');
  const nutritionBounds = await drawCrop([.30,.02,.68,.90]);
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
  await until(`!document.querySelector(${JSON.stringify(crop)}).hidden`);
  assert(!(await visible(crop + '-box')));
  assert(!(await visible(crop + '-reset')));
  assert(!(await evaluate(`document.querySelector(${JSON.stringify(crop)}).open`)));
  await click(photo + '-read');
  await until("document.querySelector('.package-label-photo-column').options.length === 2");
  assert(await visible(photo + '-columns'));
  assert(await evaluate(`document.querySelector(${JSON.stringify(photo + '-use')}).disabled`));
  assert.equal(await value(root + '-energy'), '280');
  assert.equal(await value(root + '-net'), '');
  await choose(photo + '-column', '0');
  await until(`document.querySelector(${JSON.stringify(status)}).textContent.includes('Calories 110')`);
  await capture(join(output, 'dual-column-selection.png'));
  await click(photo + '-use');
  assert.equal(await value(root + '-energy'), '110');
  assert.equal(await value(root + '-basis'), '28');
  assert.equal(await value(root + '-net'), '');
  assert.equal(await value('#food'), diary.class_name);
  await choose(root + '-name', 'FDA 示例椒盐卷饼', 'input');
  await click(root + '-activate');
  await choose('#grams', '14', 'input');
  await click('#estimate');
  await until("document.querySelector('#result').textContent === '55.0 千卡'");
  await click('#saveSingleMeal');
  await until("document.querySelectorAll('#mealLogList .meal-log-entry').length === 2");
  const selectedColumn = await evaluate("JSON.parse(localStorage.getItem('foodcal_meals_v1')).at(-1).items[0]");
  assert.deepEqual(selectedColumn.package_label,
    {name: 'FDA 示例椒盐卷饼', energy: 110, unit: 'kcal', basis_grams: 28, package_grams: null});
  assert.equal(selectedColumn.kcal_low, 55);
  assert.equal(browser.errors.length, 0);
  await writeFile(join(output, 'verification.json'), JSON.stringify({width:390, diary, selectedColumn,
    single:'FDA single-column lasagna example, 280 kcal per 227g',
    dual:'FDA pretzel label: per-serving 110 kcal per 28g. The container column has no gram mass.',
    crop:{blank:blankBounds, nutritionPanel:nutritionBounds, blankAbstained:true, resetOnFileChange:true},
    untouched_before_apply:true}, null, 2) + '\n');
  console.log('Single-column and verified dual-column package label OCR passed in Chrome');
} finally {
  await browser.close();
}
