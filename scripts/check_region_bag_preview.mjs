import assert from 'node:assert/strict';
import {mkdir, readFile, writeFile} from 'node:fs/promises';
import {join, resolve} from 'node:path';
import {openBrowser} from './browser_client.mjs';

const base = process.env.FOOD_APP_URL || 'http://127.0.0.1:8780/';
const output = resolve(process.argv[2] || 'runs/dfood_region_bag_web_v1');
const read = async file => JSON.parse(await readFile(file, 'utf8'));
const records = await read('data/processed/chinese_portions_v2/photos.json');
const menu = await read('data/processed/chinese_portions_v2/menu.json');
const photo = '001793';
const official = records.find(row => row.id === photo).portions;
const truth = official.map(row => ({...menu.find(food => food.id === row.food_id), grams:row.grams}));
await mkdir(output, {recursive:true});
const browser = await openBrowser(base, {width:390,height:844});
const {choose,click,evaluate,until,upload} = browser;
const rows = '.meal-item';
const preview = '#regionBagSuggestions';
const row = i => rows + ':nth-child(' + (i+1) + ')';
const byFood = id => preview + ' [data-food="' + id + '"]';
const node = s => 'document.querySelector(' + JSON.stringify(s) + ')';
async function setName(i, name) {
  const search = row(i) + ' .chinese-menu-search';
  if (!await evaluate(node(search)+'.open')) await click(search+' summary');
  await choose(search+' .menu-query',name,'input');
  await click(search+' .menu-choose');
}
try {
  await until('typeof info !== "undefined" && info?.region_bag_preview?.ready && !busy');
  const model = await evaluate('info.region_bag_preview.model || "region_bags"');
  const frozen = model === 'set_prediction'
    ? (await readFile('runs/dfood_set_prediction_v1/rgb/responses.jsonl','utf8')).trim().split('\n')
      .map(line=>JSON.parse(line)).find(r=>r.photo===photo)
    : await read('runs/dfood_region_bag_cli_v1/development_rgb_example.json');
  if (model === 'set_prediction') assert.match(await evaluate(node('#regionBagValidation')+'.textContent'), /192 份/);
  await choose('#mode','single');
  await choose('#recognitionProfile','chinese');
  await upload('#photo',resolve('data/raw/dfood_tj_v3/portion_food_v1/photos/'+photo+'.png'));
  await until('imageReady && !busy && !'+node('#previewPlateDishes')+'.disabled',90000);
  assert.equal(await evaluate("performance.getEntriesByType('resource').filter(r=>r.name.endsWith('/api/preview-plate-dishes')).length"),0);
  await click('#previewPlateDishes');
  await until('!busy && !'+node('#regionBagMissing')+'.hidden',95000);
  const seen = await evaluate("Array.from(document.querySelectorAll('#regionBagSuggestions .plate-candidate'), el=>({name:el.querySelector('strong').textContent, class_name:el.querySelector('button').dataset.food, grams:Number(el.querySelector('span').textContent.match(/参考 ([0-9.]+) 克/)[1])}))");
  assert.deepEqual(seen, frozen.candidates.map(r=>({name:r.name,class_name:r.class_name ?? 'dfood_'+String(r.food_id).padStart(3,'0'),grams:r.estimated_g})));
  assert.equal(await evaluate('items.length'),0);
  assert.equal(await evaluate(node('#mealResult')+'.textContent'),'');
  await evaluate(node('#regionBagCard')+'.scrollIntoView()');
  await browser.capture(join(output,'suggestions-mobile.png'));
  const reported = new Set(seen.map(v=>v.name));
  const actual = new Set(truth.map(v=>v.name));
  const falsePositive = seen.filter(x=>!actual.has(x.name));
  const misses = truth.filter(x=>!reported.has(x.name));
  assert.equal(falsePositive.length,1);
  assert.equal(misses.length,2);
  // Preserve a real false positive in the screenshot, then exercise the normal controls to correct it.
  for (const [i, candidate] of seen.entries()) {
    await click(byFood(candidate.class_name));
    assert.equal(await evaluate(node(byFood(candidate.class_name))+'.disabled'),true);
    assert.equal(await evaluate(node(row(i)+' .item-confirmed')+'.checked'),false);
    assert.equal(Number(await evaluate(node(row(i)+' .item-grams')+'.value')),candidate.grams);
  }
  await click('#estimateMeal');
  await until('!busy');
  assert.equal(await evaluate(node('#mealResult')+'.textContent'),'');
  const wrongIndex = seen.indexOf(falsePositive[0]);
  const repair = misses.find(x=>x.name==='白菜肉丸');
  await setName(wrongIndex, repair.name);
  assert.equal(await evaluate(node(row(wrongIndex)+' .item-grams')+'.value'),'');
  await click('#regionBagMissing');
  const add = misses.find(x=>x.name!==repair.name);
  await setName(seen.length,add.name);
  const names = seen.map((x,i)=>i===wrongIndex?repair.name:x.name).concat(add.name);
  for (const [i,name] of names.entries()) {
    const actualDish = truth.find(x=>x.name===name);
    await choose(row(i)+' .item-grams',String(actualDish.grams),'input');
    await click(row(i)+' .item-confirmed');
  }
  await click('#estimateMeal');
  await until('!busy && '+node('#mealResult')+'.textContent.includes("合计")');
  const measured = truth.reduce((total,row)=>total+row.grams*row.kcal_per_100g/100,0);
  const displayed = await evaluate(node('#mealResult')+'.textContent');
  assert(Math.abs(Number(displayed.match(/[0-9.]+/)[0])-measured)<.051);
  await evaluate(node('#mealResult')+'.scrollIntoView({block:"center"})');
  await browser.capture(join(output,'confirmed-mobile.png'));
  assert(await evaluate('document.documentElement.scrollWidth <= innerWidth'));
  await choose('#mode','single');
  await upload('#photo',resolve('foodcal/static/meal-example.jpg'));
  await until("file?.name === 'meal-example.jpg' && imageReady && document.querySelector('#uploadStatus').textContent.includes('已载入')");
  assert.equal(await evaluate(node(preview)+'.children.length'),0);
  assert.equal(await evaluate(node('#mealResult')+'.textContent'),'');
  assert.deepEqual(browser.errors,[]);
  const report = {model,photo,role:'historical development',proposed:seen,extra:falsePositive.map(x=>x.name),
    missed:misses.map(x=>x.name),corrected_with_official_grams:truth.map(({name,grams})=>({name,grams})),
    displayed,computed_kcal:measured,only_on_user_request:true,unconfirmed_blocked:true,
    changed_name_cleared_grams:true,replaced_photo_cleared_results:true};
  await writeFile(join(output,'verification.json'),JSON.stringify(report,null,2)+'\n');
  console.log(report);
} finally {
  await browser.close();
}
