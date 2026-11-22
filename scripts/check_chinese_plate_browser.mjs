import assert from 'node:assert/strict';
import {mkdir, readFile, writeFile} from 'node:fs/promises';
import {join, resolve} from 'node:path';
import {openBrowser} from './browser_client.mjs';

const output = resolve(process.env.FOOD_PLATE_OUTPUT || 'runs/setup/chinese_plate_live');
const url = process.env.FOOD_APP_URL || 'http://127.0.0.1:8780/';
const read = async path => JSON.parse(await readFile(path, 'utf8'));
const config = await read('models/chinese-plate/config.json');
const menu = (await read('data/chinese_portion_menu.json')).foods;
const photos = await read('data/processed/chinese_portions_v2/photos.json');
const split = await read('runs/chinese_portion_study_v1/menu/splits.json');
const ranks = (await readFile('runs/chinese_portion_study_v1/depth/development_names.csv','utf8')).trim().split(/\r?\n/);
const located = new Set(ranks.slice(1).map(line => line.split(',')[0]));
const development = new Set(split.development);
const code = id => 'dfood_' + String(id).padStart(3,'0');
const present = photos.filter(r => development.has(r.id) && located.has(r.id));
const row = present.find(r => r.portions.some(p => code(p.food_id) in config.portion_radii)) || present[0];
const item = row.portions.find(p => code(p.food_id) in config.portion_radii) || row.portions[0];
const name = menu.find(f => f.id === item.food_id).name;
await mkdir(output,{recursive:true});
const browser = await openBrowser(url);
const {evaluate, until, choose, click, upload, capture} = browser;
const checks = [];
const content = selector => evaluate(`document.querySelector(${JSON.stringify(selector)}).textContent`);
try {
  await until("!document.querySelector('#chinesePlateCard').hidden");
  await choose('#mode','single');
  await upload('#photo',resolve('data/raw/dfood_tj_v3/portion_food_v1/photos',row.id+'.png'));
  await until("!document.querySelector('#analyzeChinesePlate').disabled",90000);
  await click('#analyzeChinesePlate');
  await until("document.querySelector('#chinesePlateStatus').textContent.includes('已定位')",90000);
  assert.equal(await evaluate("document.querySelector('#grams').value"),'');
  assert.equal(await evaluate("document.querySelector('#food').value"),'');
  assert.equal(await content('#result'),'');
  checks.push('real_photo_does_not_fill_mass_choose_food_or_compute_calories');
  if (config.heads.total) assert((await content('#chinesePlateTotal')).includes('经验范围'));
  else assert.equal(await content('#chinesePlateTotal'),'');
  await choose('#chinesePlateDish',name,'input');
  if (code(item.food_id) in config.portion_radii) {
    assert((await content('#chinesePlateDishResult')).includes(name+' · 全盘合计约'));
    checks.push('named_portion_states_whole_plate_scope');
  }
  if (code(item.food_id) in config.references) assert((await content('#chinesePlateSample')).includes('实称样本'));
  assert((await content('#chinesePlateValidation')).includes(String(config.held_out.photos)+' 张照片'));
  const suggestions = await evaluate("Array.from(document.querySelectorAll('#chinesePlateSuggestions button'),b=>b.textContent)");
  if (config.heads.presence) {
    assert.equal(suggestions.length,3);
    await click('#chinesePlateSuggestions button');
    assert.equal(await evaluate("document.querySelector('#chinesePlateDish').value"),suggestions[0]);
    await click('#singleMenu summary');
    await until("document.querySelector('#singleMenu .menu-suggestion')");
    await click('#singleMenu .menu-suggestion');
    assert.equal(await evaluate("document.querySelector('#food').value"),'');
    await click('#singleMenu .menu-choose');
    const selected = menu.find(f => f.name === suggestions[0]);
    assert.equal(await evaluate("document.querySelector('#food').value"),code(selected.id));
    assert.equal(await evaluate("document.querySelector('#grams').value"),'');
    checks.push('menu_suggestion_requires_explicit_choice_and_manual_grams');
  } else assert.deepEqual(suggestions,[]);
  await evaluate("document.querySelector('#chinesePlateCard').scrollIntoView({block:'start'})");
  await capture(join(output,'desktop.png'));
  await browser.call('Emulation.setDeviceMetricsOverride',{width:390,height:844,deviceScaleFactor:1,mobile:false});
  assert(await evaluate("document.documentElement.scrollWidth <= innerWidth+1"));
  await capture(join(output,'mobile.png'));
  await upload('#photo',resolve('foodcal/static/meal-example.jpg'));
  await until("document.querySelector('#uploadStatus').textContent.includes('meal-example.jpg') && !document.querySelector('#chinesePlateTotal').textContent");
  assert.equal(await content('#chinesePlateDishResult'),'');
  assert.equal(await content('#chinesePlateSuggestions'),'');
  checks.push('replacement_photo_clears_previous_plate_advice','mobile_width_and_desktop_render');
  assert.deepEqual(browser.errors,[]);
  await writeFile(join(output,'verification.json'),JSON.stringify({passed:true,photo:row.id,name,suggestions,checks},null,2)+'\n',{flag:'wx'});
} finally {
  await browser.close();
}
