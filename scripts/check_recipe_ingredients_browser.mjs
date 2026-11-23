import assert from 'node:assert/strict';
import {mkdir, writeFile} from 'node:fs/promises';
import {join, resolve} from 'node:path';
import {openBrowser} from './browser_client.mjs';

const output = resolve(process.env.FOOD_INGREDIENT_CHECK_OUTPUT || 'runs/portion_workflow_20261123/recipe_ingredients/browser');
const browser = await openBrowser(process.env.FOOD_APP_URL || 'http://127.0.0.1:8780/');
const {choose, click, evaluate, until} = browser;
const query = selector => 'document.querySelector(' + JSON.stringify(selector) + ')';
const text = selector => evaluate(query(selector) + '.textContent');
const value = selector => evaluate(query(selector) + '.value');
const enter = (selector, contents) => choose(selector, contents, 'input');
const base = '#singleMenu .recipe-builder';
const ingredient = index => base + ` .recipe-ingredient:nth-child(${index})`;

try {
  await mkdir(output, {recursive:true});
  await until("typeof info !== 'undefined' && info?.recipe_ingredient_foods?.length");
  await choose('#recognitionProfile', 'open_food');
  await choose('#mode','single');
  await click('#singleMenu .chinese-menu-search summary');
  await enter('#singleMenu .menu-query','生大米');
  await until(query('#singleMenu .menu-result') + "?.textContent.includes('生米')");
  await click('#singleMenu .menu-result');
  await click('#singleMenu .menu-choose');
  assert.equal(await value('#food'), 'ingredient_fdc_169756');
  await enter('#grams','100');
  await click('#estimate');
  await until(query('#result') + ".textContent === '365.0 千卡'");
  const rawRice = await text('#result');
  const cookedRice = await evaluate("info.recipe_ingredient_foods.find(food => food.id === 'ingredient_fdc_169757')");
  assert.equal(cookedRice.kcal_per_100g_low, 130);
  assert.match(cookedRice.name, /煮熟/);

  await click(base + ' summary');
  await enter(base + ' .recipe-name', '家常炒鸡胸');
  await enter(base + ' .recipe-yield', '230');
  const constituents = [
    {search:'生鸡胸', id:'ingredient_fdc_171077', grams:'250'},
    {search:'花生油', id:'ingredient_cfs_peanut_oil', grams:'10'},
    {search:'白糖', id:'ingredient_fdc_169655', grams:'8'},
  ];
  for (const [index, part] of constituents.entries()) {
    if (index > 0) await click(base + ' .recipe-add');
    const row = ingredient(index + 1);
    await enter(row + ' .recipe-search', part.search);
    await choose(row + ' .recipe-food', part.id);
    assert.equal(await value(row + ' .recipe-food'), part.id);
    await enter(row + ' .recipe-grams', part.grams);
  }
  await click(base + ' .recipe-use');
  await until(query('#food') + ".value.startsWith('recipe_')");
  assert.equal(await value('#grams'), '');
  await enter('#grams', '115');
  await click('#estimate');
  await until(query('#result') + ".textContent === '210.5 千卡'");
  assert.match(await text('#note'), /230 克，421\.0 千卡/);
  const sources = await evaluate("Array.from(document.querySelectorAll('#sources a'), link => ({text:link.textContent, href:link.href}))");
  assert(sources.some(source => /E88/.test(source.text) && source.href.includes('cfs.gov.hk')));
  assert(sources.some(source => /171077/.test(source.text) && source.href.includes('usda.gov')));
  await until("!document.querySelector('#saveSingleMeal').disabled");
  await click('#saveSingleMeal');
  await until(query('#mealLogList .meal-log-entry') + "?.textContent.includes('家常炒鸡胸')");
  const entry = await evaluate("JSON.parse(localStorage.getItem('foodcal_meals_v1'))[0]");
  assert.equal(entry.grams, 115);
  assert.equal(entry.kcal_low, 210.48);
  assert.deepEqual(entry.items[0].recipe.ingredients.map(food => food.class_name), constituents.map(part => part.id));
  assert.equal(browser.errors.length,0);
  await writeFile(join(output, 'verification.json'), JSON.stringify({rawRice, cookedRice, entry, sources}, null, 2) + '\n');
  console.log('Real ingredient references and the homemade meal passed in Chrome');
} finally {
  await browser.close();
}
