import assert from 'node:assert/strict';
import {mkdir, readFile, writeFile} from 'node:fs/promises';
import {join, resolve} from 'node:path';
import {openBrowser} from './browser_client.mjs';

const url = process.env.FOOD_APP_URL || 'http://127.0.0.1:8780/';
const output = resolve(process.argv[2] || 'runs/fpb_preparation_references_v1/browser');
const ingredients = JSON.parse(await readFile('data/recipe_ingredients.json','utf8')).entries;
const fixtures = [
  ['eaaa56011a3b448bed4e.jpg', 'croissant', 'ingredient_cfs_croissant'],
  ['677d18ab1dc92d87d851.jpg', 'butter', 'ingredient_cfs_butter'],
  ['398ee1af52ffcb09dc01.jpg', 'almond', 'ingredient_fdc_170567'],
];
await mkdir(output, {recursive:true});
const browser = await openBrowser(url,{width:1440,height:900});
const {evaluate, choose, click, upload, until} = browser;
const node = selector => 'document.querySelector('+JSON.stringify(selector)+')';
const findings = [];
try {
  await until("typeof info !== 'undefined' && info?.instance_mass_model?.fpb_menu_available && !busy");
  await choose('#recognitionProfile','open_food');
  await choose('#mode','multi');
  await choose('#openDetector','fpb_portions');
  for (const [photo, sourceClass, reference] of fixtures) {
    await upload('#photo', resolve('data/raw/fpb_instance_mass_v2',photo));
    await until('file?.name === '+JSON.stringify(photo)+' && !busy && lastDetectionMetadata?.method === "fpb_portions"', 95000);
    const resolved = await evaluate(`items.map(item=>({
      id:item.id, detected:item.regions[0]?.massEstimate?.source_class,
      source:item.regions[0]?.massEstimate?.preparation_reference_id,
      estimate:item.regions[0]?.massEstimate?.estimated_g, grams:item.grams, confirmed:item.confirmed
    }))`);
    assert(resolved.every(entry => !entry.grams && !entry.confirmed));
    const row = resolved.find(entry => entry.detected === sourceClass);
    assert.equal(row?.source, reference);
    const item = '.meal-item[data-id=' + JSON.stringify(row.id) + ']';
    const field = item + ' .item-grams', check = item + ' .item-confirmed', select = item + ' .item-food';
    const choice = item + ' .matched-source-use[data-food=' + JSON.stringify(reference) + ']';
    const prop = (sel, key) => evaluate(node(sel)+'.'+key);
    assert.equal(await prop(item+' .item-use-photo-weight','hidden'),true);
    assert.match(await prop(choice,'textContent'),/核对并采用/);
    assert((await prop(choice,'textContent')).includes(ingredients[reference].name_zh));
    await click(choice);
    assert.equal(await prop(select,'value'),reference);
    assert.equal(await prop(field,'value'),'');
    assert.equal(await prop(check,'checked'),false);
    await click(item+' .item-use-photo-weight');
    const grams = Number(await prop(field,'value'));
    assert.equal(grams,Number(row.estimate.toFixed(1)));
    assert.equal(await prop(check,'checked'),false);
    await click('#estimateMeal');
    await until('!busy');
    assert.equal(await prop('#mealResult','textContent'),'');
    await click(check);
    await click('#estimateMeal');
    await until("!busy && document.querySelector('#mealResult').textContent.includes('千卡')");
    const printed = await prop('#mealResult','textContent');
    const expected = grams * ingredients[reference].kcal_per_100g_low / 100;
    assert(Math.abs(Number(printed.match(/[0-9.]+/)[0])-expected) < .051);
    const links = await evaluate('Array.from('+node(item+' .item-sources')+'.querySelectorAll("a"), a=>a.href)');
    assert(ingredients[reference].source_urls.every(source => links.includes(encodeURI(decodeURI(source)))));
    const pistachio = resolved.find(entry => entry.detected === 'pistachio');
    if (sourceClass === 'almond') {
      assert(pistachio);
      assert.equal(pistachio.source,undefined);
      assert.match(printed,/部分合计/);
      await evaluate(node(item)+'.scrollIntoView({block:"center"})');
      await browser.capture(join(output,'almond-and-unconfirmed.png'));
    }
    await choose(select,'pizza');
    assert.equal(await prop(field,'value'),'');
    assert.equal(await prop(check,'checked'),false);
    assert.equal(await prop(item+' .item-use-photo-weight','hidden'),true);
    findings.push({photo, source_class:sourceClass, reference, grams, printed, links});
  }
  assert.deepEqual(browser.errors,[]);
  await writeFile(join(output,'verification.json'),JSON.stringify({
    viewport:[1440,900], scope:'真实训练照片功能验收，不计识别泛化成绩', cases:findings,
    calories_require_explicit_confirmation:true, unrelated_source_clears_weight:true,
    in_shell_pistachio_has_no_preparation_mapping:true,
  },null,2)+'\n');
  console.log(findings);
} finally {
  await browser.close();
}
