import assert from 'node:assert/strict';
import {mkdir, writeFile} from 'node:fs/promises';
import {join, resolve} from 'node:path';
import {openBrowser} from './browser_client.mjs';

const output = resolve(process.env.FOOD_EDIT_OUTPUT || 'runs/setup/meal_log_edits');
const browser = await openBrowser(process.env.FOOD_APP_URL || 'http://127.0.0.1:8780/', {width:390, height:844});
const {until, evaluate, click, choose, capture, call} = browser;
const checks = [], key = 'foodcal_meals_v1';
const records = `JSON.parse(localStorage.getItem('${key}') || '[]')`;
const stored = () => evaluate(records);
const editButton = id => `.meal-log-edit[data-id="${id}"]`;
const edit = async (id, grams, index = '0') => {
  await click(editButton(id));
  await choose('#mealLogEditItem', index);
  await choose('#mealLogEditGrams', String(grams), 'input');
};
const submit = async () => {
  await click('#mealLogEditSave');
  await until("document.querySelector('#mealLogEdit').hidden && document.querySelector('#mealLogStatus').textContent.includes('份量已保存')");
};
const saveNew = async selector => {
  const count = (await stored()).length;
  await click(selector);
  await until(`${records}.length === ${count + 1}`);
  return (await stored()).at(-1);
};
const daySummary = () => evaluate("document.querySelector('#mealLogSummary').textContent");
const status = () => evaluate("document.querySelector('#mealLogStatus').textContent");
const draft = () => evaluate("Array.from(document.querySelectorAll('.meal-item'), row => [row.querySelector('.item-food').value,row.querySelector('.item-grams').value,row.querySelector('.item-confirmed').checked])");
try {
  await mkdir(output, {recursive:true});
  await until("typeof info !== 'undefined' && info?.usda_reference_foods?.length");
  await choose('#mode','single');
  await choose('#food','pizza');
  await choose('#singleMenu .usda-variant','fdc_2708615');
  await choose('#grams','86','input'); await click('#estimate');
  await until("!document.querySelector('#saveSingleMeal').disabled");
  const single = await saveNew('#saveSingleMeal');
  await edit(single.id,43); await submit();
  let entries = await stored(), row = entries[0];
  assert.equal(entries.length,1); assert.equal(row.id,single.id);
  assert.equal(row.date,single.date); assert.equal(row.at,single.at);
  assert.deepEqual(row.items.map(i => [i.class_name,i.grams,i.kcal_low]),[['fdc_2708615',43,114.38]]);
  assert.equal(row.kcal_high,114.38); assert.match(await daySummary(),/114\.4 千卡/);
  assert.equal(await evaluate("document.querySelector('#grams').value"),'86');
  await click('#estimate'); await until("document.querySelector('#note').textContent.includes('已保存到饮食记录')");
  assert.equal(await evaluate("document.querySelector('#saveSingleMeal').disabled"),true);
  checks.push('single_exact_usda_source_recalculated_in_place_without_duplicate_or_draft_change');

  await choose('#mode','multi');
  await click('#addManualItem');
  const first = '.meal-item:first-child', second = '.meal-item:nth-child(2)', third = '.meal-item:nth-child(3)';
  await click(first+' .chinese-menu-search summary'); await choose(first+' .menu-query','米饭','input'); await click(first+' .menu-choose');
  await choose(first+' .item-grams','100','input'); await click(first+' .item-confirmed');
  await click('#addManualItem'); await choose(second+' .item-food','pizza'); await choose(second+' .item-grams','55','input'); await click(second+' .item-confirmed');
  await click('#addManualItem'); await choose(third+' .item-food','waffles'); await click(third+' .item-defer');
  await click('#estimateMeal'); await until("!document.querySelector('#saveMeal').disabled");
  const multi = await saveNew('#saveMeal');
  await choose(first+' .item-grams','75','input');
  const unfinished = await draft();
  await edit(multi.id,85,'1'); await click('#mealLogEditCancel');
  assert.deepEqual((await stored())[1],multi);
  await edit(multi.id,85,'1'); await submit();
  row=(await stored())[1];
  assert.equal(row.partial,true); assert.equal(row.excluded_count,1);
  assert.equal(row.date,multi.date); assert.equal(row.at,multi.at);
  assert.equal(row.grams,185); assert.deepEqual(row.items[0],multi.items[0]);
  assert.deepEqual([row.kcal_low,row.kcal_high],[314.9,359.95]);
  assert.match(await daySummary(),/部分合计 429\.3–474\.3 千卡/);
  assert.deepEqual(await draft(),unfinished);
  checks.push('one_item_changes_in_partial_meal_and_daily_range_without_discarding_an_unfinished_draft_or_exclusions');

  const past = {id:'mixed-legacy-edit',date:'2025-10-01',at:'2025-10-01T04:10:00Z',partial:true,excluded_count:2,
    kcal_low:126,kcal_high:136,grams:120,items:[
      {class_name:'dfood_000',name:'米饭',grams:100,kcal_low:116,kcal_high:116},
      {name:'旧来源不明',grams:20,kcal_low:10,kcal_high:20,original_note:'保留'}
    ]};
  const unidentified = {...past,id:'name-only',items:[{name:'米饭',grams:100,kcal_low:116,kcal_high:116}]};
  await evaluate(`localStorage.setItem('${key}',JSON.stringify([...${records},${JSON.stringify(past)},${JSON.stringify(unidentified)}]))`);
  await click('#mealLog summary'); await click('#mealLog summary');
  await until("Array.from(document.querySelector('#mealLogDate').options).some(o=>o.value === '2025-10-01')");
  await choose('#mealLogDate',past.date);
  assert.equal(await evaluate(`document.querySelector(${JSON.stringify(editButton(unidentified.id))})`),null);
  await edit(past.id,50);
  assert.equal(await evaluate("document.querySelector('#mealLogEditItem').options.length"),1);
  await submit();
  row=(await stored()).find(e=>e.id===past.id);
  assert.deepEqual([row.grams,row.kcal_low,row.kcal_high,row.date,row.at],[70,68,78,past.date,past.at]);
  assert.deepEqual(row.items[1],past.items[1]);
  assert.equal(row.excluded_count,2); assert.equal(row.partial,true);
  checks.push('legacy_missing_source_stays_uneditable_and_untouched_history_is_preserved');

  await choose('#mealLogDate',single.date);
  await edit(single.id,52);
  await evaluate("window.originalFetch = window.fetch; window.fetch = (url,...rest) => url === '/api/estimate-meal' ? Promise.resolve(new Response(JSON.stringify({error:'试验中断'}),{status:503})) : originalFetch(url,...rest)");
  await click('#mealLogEditSave'); await until("document.querySelector('#mealLogStatus').textContent.includes('未保存')");
  assert.equal((await stored())[0].grams,43);
  assert.equal(await evaluate("document.querySelector('#mealLogEditGrams').value"),'52');
  await evaluate("window.fetch = originalFetch");
  await evaluate("window.setStorage = Storage.prototype.setItem; Storage.prototype.setItem = function(k,v) { if (k === 'foodcal_meals_v1') throw new DOMException('Storage full', 'QuotaExceededError'); return setStorage.call(this,k,v); }");
  await click('#mealLogEditSave'); await until("document.querySelector('#mealLogStatus').textContent.includes('无法写入本机存储')");
  assert.equal((await stored())[0].grams,43);
  await evaluate("Storage.prototype.setItem = setStorage");
  await submit(); assert.equal((await stored())[0].grams,52);
  checks.push('failed_calculation_or_storage_write_keeps_original_and_allows_retry');
  await edit(multi.id,90);
  await choose('#mealLogEditGrams','0','input'); await click('#mealLogEditSave');
  assert.match(await status(),/请输入/); assert.deepEqual((await stored())[1].items[0],multi.items[0]);
  await click('#mealLogEditCancel');

  await call('Runtime.evaluate',{expression:"window.editPeer = window.open(location.href,'edit-peer'); Boolean(editPeer)",userGesture:true});
  await until("editPeer && editPeer.document?.readyState === 'complete' && editPeer.document.querySelector('#mealLogList .meal-log-edit')");
  await evaluate("editPeer.document.querySelector('#mealLog summary').click()");
  const delay = async () => {
    await evaluate(`window.fetch = async (url, options) => {
      const response = await originalFetch(url,options);
      if(url==='/api/estimate-meal') await new Promise(resolve=>{window.releaseEdit=resolve});
      return response;
    };`);
    await click('#mealLogEditSave'); await until("typeof releaseEdit === 'function'");
  };
  const release = () => evaluate("window.fetch=originalFetch; releaseEdit(); delete window.releaseEdit;");
  await edit(single.id,65); await delay();
  await evaluate(`editPeer.document.querySelector(${JSON.stringify(editButton(multi.id))}).click();
    const choice = editPeer.document.querySelector('#mealLogEditItem'); choice.value='1'; choice.dispatchEvent(new Event('change'));
    editPeer.document.querySelector('#mealLogEditGrams').value='66'; editPeer.document.querySelector('#mealLogEditSave').click();`);
  await until(`${records}[1].items[1].grams === 66`); await release();
  await until(`${records}[0].grams === 65`);
  assert.equal((await stored())[1].items[1].grams,66);
  checks.push('simultaneous_edits_to_different_meals_keep_both_changes');
  await edit(single.id,78); await delay();
  await evaluate(`editPeer.document.querySelector(${JSON.stringify(editButton(single.id))}).click(); editPeer.document.querySelector('#mealLogEditGrams').value='60'; editPeer.document.querySelector('#mealLogEditSave').click();`);
  await until(`${records}[0].grams === 60 && document.querySelector('#mealLogEdit').hidden`);
  await release(); assert.equal((await stored())[0].grams,60);
  checks.push('other_real_tab_edit_wins_over_pending_stale_response');
  await edit(single.id,75); await delay();
  await evaluate(`editPeer.document.querySelector('.meal-log-delete[data-id="${single.id}"]').click()`);
  await until(`!${records}.some(e=>e.id==='${single.id}') && document.querySelector('#mealLogEdit').hidden`);
  await release(); assert.equal((await stored()).some(e=>e.id===single.id),false);
  checks.push('other_tab_delete_cancels_pending_edit_without_restoring_meal');
  await edit(multi.id,120); await delay();
  await click('#mealLog summary'); await until("document.querySelector('#mealLogEdit').hidden");
  await release(); assert.equal((await stored()).find(e=>e.id===multi.id).items[0].grams,100);
  assert.deepEqual(await draft(),unfinished);
  checks.push('closing_log_discards_pending_edit_without_changing_record_or_draft');
  await click('#mealLog summary'); await edit(multi.id,95);
  await evaluate("document.querySelector('#mealLogEdit').scrollIntoView({block:'start'})");
  assert(await evaluate("document.documentElement.scrollWidth<=innerWidth+1"));
  await capture(join(output,'edit_partial_meal_mobile.png'));
  await evaluate("editPeer.close()");
  assert.deepEqual(browser.errors,[]);
  await writeFile(join(output,'verification.json'),JSON.stringify({passed:true,checks},null,2)+'\n');
  console.log(checks);
} finally {await browser.close();}
