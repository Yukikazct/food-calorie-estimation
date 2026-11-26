import assert from 'node:assert/strict';
import {mkdir, readFile, writeFile} from 'node:fs/promises';
import {join, resolve} from 'node:path';
import {openBrowser} from './browser_client.mjs';

const base = process.env.FOOD_APP_URL || 'http://127.0.0.1:8780';
const out = resolve(process.argv[2] || 'runs/named_portion_browser');
const path = resolve('data/raw/dfood_tj_v3/portion_food_v1/photos/001793.png');
const food = 'dfood_015', name = '杂粮饭';
const menu = JSON.parse(await readFile('data/chinese_portion_menu.json', 'utf8'));
const per100 = menu.foods.find(r => r.id === 15).kcal_per_100g;
await mkdir(out, {recursive:true});
const browser = await openBrowser(base, {width:390, height:844});
const {click, choose, upload, until, evaluate} = browser;
const row = '.meal-item:first-child ';
async function pick(selector, dish) {
  await click(selector + '.chinese-menu-search summary');
  await choose(selector + '.menu-query', dish, 'input');
  await click(selector + '.menu-choose');
}
try {
  await until("typeof info !== 'undefined' && info?.named_portion_reference?.ready && !busy");
  await choose('#recognitionProfile', 'chinese');
  await choose('#mode','multi');
  await upload('#photo', path);
  await until("imageReady && !busy && !pendingDetection && !pendingMass && !detecting", 95000);
  while (await evaluate("Boolean(document.querySelector('.item-remove'))")) await click('.item-remove');
  await click('#addManualItem');
  await pick(row, name);
  await click(row + '.named-portion-find');
  await until("!busy && !document.querySelector('.named-portion-apply').hidden", 95000);
  const text = await evaluate("document.querySelector('.named-portion-status').textContent");
  assert(text.includes('136–237 克') && text.includes('191 克'), text);
  assert.equal(await evaluate("document.querySelector('.item-grams').value"),'');
  await click(row + '.named-portion-apply');
  assert.equal(await evaluate("document.querySelector('.item-grams').value"),'191');
  assert.equal(await evaluate("document.querySelector('.item-confirmed').checked"),false);
  await click('#estimateMeal');
  assert.equal(await evaluate("document.querySelector('#mealResult').textContent"),'');
  await click(row + '.item-confirmed');
  await click('#estimateMeal');
  const expected = (191*per100/100).toFixed(1) + ' 千卡';
  await until("document.querySelector('#mealResult').textContent === " + JSON.stringify('合计 '+expected) + " && !busy");
  assert((await evaluate("document.querySelector('.item-subtotal').textContent")).includes('同菜实称参考'));
  await click('#saveMeal');
  const archived = await until("JSON.parse(localStorage.getItem('foodcal_meals_v1') || '[]').at(-1)?.items[0]");
  assert.equal(archived.portion_method,'retrieved_portion');
  assert.equal(archived.class_name,food);
  await evaluate("document.querySelector('.named-portion').scrollIntoView({block:'center'})");
  await browser.capture(join(out,'named-portion-mobile.png'));
  await click('#addManualItem');
  await pick('.meal-item:last-child ',name);
  assert.equal(await evaluate("document.querySelector('.named-portion-find').disabled"),true);
  await click('#estimateMeal');
  assert.equal(await evaluate("document.querySelector('#mealResult').textContent"),'');
  await click('.meal-item:last-child .item-remove');
  await choose(row+'.item-grams','100','input');
  await click(row + '.item-confirmed');
  await click('#estimateMeal');
  await until("document.querySelector('#mealResult').textContent === " + JSON.stringify('合计 '+per100.toFixed(1)+' 千卡') + " && !busy");
  assert.equal(await evaluate("document.querySelector('.item-subtotal').textContent.includes('同菜实称参考')"),false);
  assert.equal(await evaluate("document.documentElement.scrollWidth <= innerWidth"),true);
  assert.deepEqual(browser.errors,[]);
  await writeFile(join(out,'verification.json'),JSON.stringify({image:path, class_name:food, query:text, adopted_g:191,
    source_per_100g:per100, shown:expected, corrected_g:100, corrected_kcal:per100,
    diary_origin:archived.portion_method, required_confirmation:true, duplicate_protected:true},null,2)+'\n');
  console.log(text, expected);
} finally { await browser.close(); }
