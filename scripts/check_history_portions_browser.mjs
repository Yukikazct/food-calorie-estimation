import assert from 'node:assert/strict';
import {mkdir, writeFile} from 'node:fs/promises';
import {join, resolve} from 'node:path';
import {openBrowser} from './browser_client.mjs';

const output = resolve(process.env.FOOD_HISTORY_PORTIONS_OUTPUT || 'runs/portion_workflow_20261123/history_portions');
const browser = await openBrowser(process.env.FOOD_APP_URL || 'http://127.0.0.1:8780/', {width:390, height:844});
const {click, choose, evaluate, until, call} = browser;
const ready = () => until("document.readyState === 'complete' && typeof info !== 'undefined' && info?.token");
const field = (selector, value) => choose(selector, String(value), 'input');
const query = selector => `document.querySelector(${JSON.stringify(selector)})`;
const log = "JSON.parse(localStorage.getItem('foodcal_meals_v1') || '[]')";
const items = () => evaluate(`Array.from(document.querySelectorAll('.meal-item'), row => ({
  id:row.querySelector('.item-food').value, grams:row.querySelector('.item-grams').value,
  confirmed:row.querySelector('.item-confirmed').checked, hint:!!row.querySelector('.history-portion-hint')
}))`);
const reuse = id => `.meal-log-reuse[data-portions="true"][data-id="${id}"]`;
const notes = () => evaluate("document.querySelector('#message').textContent");
const first = '.meal-item:nth-child(1)', second = '.meal-item:nth-child(2)';
const checks = [];
try {
  await mkdir(output, {recursive:true});
  await ready();
  await choose('#mode','multi');
  await click('#addManualItem');
  await click(first + ' .chinese-menu-search summary'); await field(first + ' .menu-query','米饭'); await click(first + ' .menu-choose');
  await click(first + ' .portion-photos summary');
  const photo = first + ' .portion-photo-use[data-grams="155"]:enabled';
  await until(query(photo)); await click(photo); await click(first + ' .item-confirmed');
  await click('#addManualItem');
  const panel = second + ' .package-label';
  await click(panel + ' summary'); await field(panel + '-name','测试原味酸奶');
  await field(panel + '-energy',418.4); await field(panel + '-basis',50); await field(panel + '-net',120);
  await click(panel + '-activate'); await field(second + ' .item-grams',60); await click(second + ' .item-confirmed');
  await click('#addManualItem'); await choose('.meal-item:nth-child(3) .item-food','waffles'); await click('.meal-item:nth-child(3) .item-defer');
  await click('#estimateMeal'); await until("!document.querySelector('#saveMeal').disabled"); await click('#saveMeal'); await until(`${log}.length===1`);
  const saved = (await evaluate(log))[0];
  assert.equal(saved.partial,true); assert.equal(saved.excluded_count,1);
  assert.deepEqual(saved.items.map(i=>i.grams),[155,60]); assert.equal(saved.items[0].portion_method,'public_photo');
  const packageId = saved.items[1].class_name;
  assert.match(packageId,/^label_/); assert(saved.items[1].package_label);

  await call('Page.reload',{ignoreCache:true}); await ready(); await click('#mealLog summary'); await until(query(reuse(saved.id)));
  assert(await evaluate("document.documentElement.scrollWidth<=innerWidth+1"));
  await click(reuse(saved.id));
  assert.deepEqual(await items(),[
    {id:'dfood_000',grams:'155',confirmed:false,hint:true},
    {id:packageId,grams:'60',confirmed:false,hint:true},
  ]);
  assert.match(await notes(),/上次记录/); assert.match(await notes(),/未估算的食物/);
  await evaluate(query(first + ' .item-grams') + '.scrollIntoView({block:"center"})');
  await browser.capture(join(output,'history-portion-mobile.png'));
  await click('#estimateMeal'); await until("document.querySelector('#message').textContent.includes('勾选确认')");
  assert(await evaluate("document.querySelector('#saveMeal').disabled")); assert.deepEqual(await evaluate(log),[saved]);
  checks.push('reload_then_reuse_only_included_dishes_with_exact_label_and_unconfirmed_editable_grams');

  await field(first + ' .item-grams',120); assert.equal((await items())[0].hint,false);
  await click(first + ' .item-confirmed'); await click(second + ' .item-confirmed');
  await click('#estimateMeal'); await until("document.querySelector('#mealResult').textContent==='合计 259.2 千卡'");
  await click('#saveMeal'); await until(`${log}.length===2`);
  const [original,copy] = await evaluate(log);
  assert.deepEqual(original,saved); assert.notEqual(copy.id,saved.id); assert.equal(copy.partial,false);
  assert.deepEqual(copy.items.map(i=>[i.grams,i.kcal_low,i.portion_method]),[[120,139.2,'entered'],[60,120,'history_portion']]);
  assert.deepEqual(copy.items[1].package_label,saved.items[1].package_label);
  await call('Page.reload',{ignoreCache:true}); await ready(); await click('#mealLog summary');
  await until("document.querySelector('#mealLogList').textContent.includes('上次记录的份量参考')");
  await click(reuse(copy.id)); await choose(second + ' .item-food','pizza');
  assert.deepEqual((await items())[1],{id:'pizza',grams:'',confirmed:false,hint:false});
  checks.push('edited_grams_recalculate_as_entered_and_unchanged_history_is_labeled_after_reload',
    'choosing_a_different_food_clears_its_historical_grams');

  const legacy = {id:'legacy-history-reference', date:'2025-03-14', at:'2025-03-14T04:00:00Z', grams:150,
    kcal_low:100,kcal_high:120,partial:true,excluded_count:1,
    items:[{name:'披萨',grams:93.5},{name:'旧记录中无此菜',grams:50},{name:'汉堡',grams:-2}]};
  await evaluate(`localStorage.setItem('foodcal_meals_v1',JSON.stringify([${JSON.stringify(legacy)},...${log}]))`);
  await call('Page.reload',{ignoreCache:true}); await ready(); await click('#mealLog summary');
  await choose('#mealLogDate',legacy.date); await click(reuse(legacy.id));
  assert.deepEqual(await items(),[{id:'pizza',grams:'93.5',confirmed:false,hint:true},{id:'hamburger',grams:'',confirmed:false,hint:false}]);
  assert.match(await notes(),/1 份未匹配/);
  assert.equal((await evaluate(log)).length,3);
  checks.push('old_date_skips_unknown_dishes_and_leaves_invalid_grams_blank');
  assert.deepEqual(browser.errors,[]);
  await writeFile(join(output,'verification.json'),JSON.stringify({passed:true,viewport:[390,844],checks,
    source:{rice_g:155,package_g:60,excluded:1},new_meal:{rice_g:120,package_g:60,kcal:259.2}},null,2)+'\n');
  console.log(`Passed ${checks.length} history portion checks`);
} finally {await browser.close();}
