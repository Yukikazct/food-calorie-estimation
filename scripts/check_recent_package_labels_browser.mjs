import assert from 'node:assert/strict';
import {mkdir, writeFile} from 'node:fs/promises';
import {join, resolve} from 'node:path';
import {openBrowser} from './browser_client.mjs';

const dir = resolve(process.env.FOOD_RECENT_LABEL_OUTPUT || 'runs/recent_package_labels_v1/browser');
await mkdir(dir,{recursive:true});
const browser = await openBrowser(process.env.FOOD_APP_URL || 'http://127.0.0.1:8780/', {width:390,height:844});
const {click,choose,evaluate,until} = browser;
const node = s => 'document.querySelector('+JSON.stringify(s)+')';
const read = (s,key) => evaluate(node(s)+'.'+key);
const log = () => evaluate("JSON.parse(localStorage.getItem('foodcal_meals_v1') || '[]')");
const ready = () => until("document.readyState === 'complete' && typeof info !== 'undefined' && info?.token && !busy");
const single = '#singleMenu .package-label';
const checks=[];
const name = '海盐饼干（验收录入）';

async function openPanel(s) {
  if (!await read(s,'open')) await click(s+' summary');
}
async function saveManual(unit,energy,basis,net,grams,expected,productName=name) {
  await openPanel(single);
  for (const [field,val] of Object.entries({name:productName,energy,basis,net})) {
    await choose(single+' .package-label-'+field,String(val),'input');
  }
  await choose(single+' .package-label-unit',unit); await click(single+' .package-label-activate');
  await choose('#grams',String(grams),'input'); await click('#estimate');
  await until(node('#result')+'.textContent === '+JSON.stringify(expected+' 千卡')+' && !busy');
  const before = (await log()).length;
  await click('#saveSingleMeal');
  await until("JSON.parse(localStorage.getItem('foodcal_meals_v1') || '[]').length === "+(before+1));
  return (await log()).at(-1).items[0];
}
async function recent(s,id) {
  await openPanel(s);
  const select=s+' .package-label-recent-select';
  await until('Array.from('+node(select)+'.options).some(o=>o.value === '+JSON.stringify(id)+')');
  await choose(select,id);
  assert(!await read(s+' .package-label-recent-use','disabled'));
  await click(s+' .package-label-recent-use');
}
try {
  await ready(); await choose('#mode','single'); await openPanel(single);
  assert(await read(single+' .package-label-recent','hidden'));
  const first=await saveManual('kJ',418.4,50,120,30,'60.0');
  const second=await saveManual('kcal',160,40,80,20,'80.0');
  const latest=await saveManual('kJ',418.4,50,120,40,'80.0');
  assert.notEqual(first.class_name,latest.class_name);
  assert.deepEqual(first.package_label,latest.package_label);
  assert.notDeepEqual(second.package_label,latest.package_label);
  checks.push('typed_and_saved_three_real_diary_entries_including_duplicate_and_variant');

  await browser.call('Page.reload',{ignoreCache:true}); await ready(); await choose('#mode','single');
  await choose('#food','pizza'); await choose('#grams','99','input');
  await openPanel(single);
  const selector=single+' .package-label-recent-select';
  await until(node(selector)+'.options.length === 3');
  const options=await evaluate('Array.from('+node(selector)+'.options).slice(1).map(o=>[o.value,o.textContent])');
  assert.deepEqual(options,[[latest.class_name,name+' · 每 50 克含 418.4 千焦 · 每包 120 克'],
    [second.class_name,name+' · 每 40 克含 160 千卡 · 每包 80 克']]);
  await choose(selector,latest.class_name);
  assert.equal(await read('#food','value'),'pizza');
  assert.equal(await read('#grams','value'),'99');
  await evaluate(node(single+' .package-label-recent')+'.scrollIntoView({block:"center"})');
  assert(await evaluate('document.documentElement.scrollWidth<=innerWidth'));
  await browser.capture(join(dir,'same-name-labels-mobile.png'));
  await click(single+' .package-label-recent-use');
  assert.equal(await read('#food','value'),latest.class_name);
  assert.equal(await read('#grams','value'),'');
  assert.equal(await read(single+' .package-label-count','value'),'');
  assert(await read(single+' .package-label-portion-use','disabled'));
  assert.equal(await read(single+' .package-label-unit','value'),'kJ');
  await choose(single+' .package-label-count','0.25','input'); await click(single+' .package-label-portion-use');
  assert.equal(await read('#grams','value'),'30');
  await click('#estimate'); await until(node('#result')+'.textContent === "60.0 千卡" && !busy');
  checks.push('independent_of_photo_or_recognition_and_identical_snapshots_are_deduplicated',
    'preview_distinguishes_both_energies_and_packages_without_changing_food_or_grams',
    'adoption_discards_previous_amount_and_requires_a_new_count_or_weight');
  await recent(single,second.class_name);
  assert.equal(await read('#grams','value'),'');
  assert.equal(await read(single+' .package-label-count','value'),'');
  assert.equal(await read(single+' .package-label-unit','value'),'kcal');
  assert((await evaluate('Array.from(document.querySelector("#food").options).filter(o=>o.value.startsWith("label_")).map(o=>o.textContent)'))
    .some(text=>text.includes('每 40 克含 160 千卡') && text.includes('每包 80 克')));

  await choose('#mode','multi'); await click('#addManualItem');
  const rowA='.meal-item:nth-child(1)', rowB='.meal-item:nth-child(2)';
  const panelA=rowA+' .package-label', panelB=rowB+' .package-label';
  await recent(panelA,latest.class_name); await click('#addManualItem');
  await openPanel(panelA);
  assert.equal(await read(panelA+' .package-label-count','value'),'');
  assert.equal(await read(rowA+' .item-grams','value'),'');
  await choose(panelA+' .package-label-count','0.25','input');
  await click(panelA+' .package-label-portion-use'); await click(rowA+' .item-confirmed');
  await recent(panelB,second.class_name); await choose(panelB+' .package-label-count','0.5','input');
  await click(panelB+' .package-label-portion-use'); await click(rowB+' .item-confirmed');
  assert(await read(rowA+' .item-confirmed','checked')); assert.equal(await read(rowA+' .item-grams','value'),'30');
  assert.equal(await read(rowB+' .item-grams','value'),'40');
  await click('#estimateMeal'); await until(node('#mealResult')+'.textContent === "合计 220.0 千卡" && !busy');
  await click('#saveMeal'); await until("JSON.parse(localStorage.foodcal_meals_v1).length === 4");
  let diary=await log();
  assert.deepEqual(diary[3].items.map(i=>i.package_label),[latest.package_label,second.package_label]);
  assert.deepEqual(diary[3].items.map(i=>i.class_name),[latest.class_name,second.class_name]);
  checks.push('mixed_same_name_variants_keep_their_own_recipe_id_label_weight_and_energy');

  // A stale selection after genuine diary deletion must preserve the current row.
  await openPanel(panelA); await choose(panelA+' .package-label-recent-select',second.class_name);
  for (const entry of diary.filter(e=>e.items.some(i=>i.class_name===second.class_name))) {
    await click('.meal-log-delete[data-id="'+entry.id+'"]');
    await until("!JSON.parse(localStorage.foodcal_meals_v1).some(e=>e.id==="+JSON.stringify(entry.id)+")");
  }
  await click(panelA+' .package-label-recent-use');
  assert((await read(panelA+' .package-label-status','textContent')).includes('已变更或删除'));
  assert.equal(await read(rowA+' .item-food','value'),latest.class_name);
  assert.equal(await read(rowA+' .item-grams','value'),'30');
  assert(await read(rowA+' .item-confirmed','checked'));
  checks.push('stale_deleted_reference_never_overwrites_the_current_row');

  await choose('#mode','single');
  const tea=await saveManual('kcal',0,100,'',80,'0.0','无糖冷泡茶');
  const extraIds=[tea.class_name];
  for (let i=1; i<=5; i++) {
    const record=await saveManual('kcal',30+i,100,250,100,(30+i)+'.0','酸奶 '+i);
    extraIds.push(record.class_name);
  }
  await click(single+' summary'); await openPanel(single);
  await until('!'+node(single+' .package-label-recent-filter')+'.hidden');
  await choose(single+' .package-label-recent-filter','冷泡','input');
  assert.equal(await read(selector,'length'),2);
  await recent(single,tea.class_name);
  assert(await read(single+' .package-label-portion','hidden'));
  assert.equal(await read('#grams','value'),'');
  await choose('#grams','50','input'); await click('#estimate');
  await until(node('#result')+'.textContent === "0.0 千卡" && !busy');
  checks.push('name_search_matches_zero_energy_labels_and_absent_package_size_requires_direct_grams');

  // Corrupted local snapshots are checked separately from the genuine diary flow above.
  await evaluate(`{
    const entries=JSON.parse(localStorage.foodcal_meals_v1), item=entries[0].items[0];
    const invalid=(digits,changes) => ({...item,class_name:'label_'+digits.repeat(32),...changes});
    const bad=[
      invalid('a',{name:'不匹配的食品名'}), invalid('b',{kcal_low:0,kcal_high:0}),
      invalid('c',{package_label:{...item.package_label,basis_grams:0}}),
      {...item,class_name:'pizza'}, invalid('e',{}),
      invalid('e',{package_label:{...item.package_label,package_grams:300}})
    ];
    entries[0].items.push(...bad); localStorage.foodcal_meals_v1=JSON.stringify(entries);
  }`);
  await choose('#mode','multi');
  if (await read(panelA,'open')) await click(panelA+' summary');
  await openPanel(panelA);
  await until(node(panelA+' .package-label-recent-select')+'.options.length === 8');
  const finalChoices=await evaluate('Array.from('+node(panelA+' .package-label-recent-select')+'.options).slice(1).map(o=>o.value)');
  assert.deepEqual([...finalChoices].sort(),[latest.class_name,...extraIds].sort());
  checks.push('malformed_missing_mismatched_and_conflicting_recipe_snapshots_are_excluded');
  assert.deepEqual(browser.errors,[]);
  await writeFile(join(dir,'verification.json'),JSON.stringify({passed:true,viewport:[390,844],checks,
    labels:[latest.package_label,second.package_label],mixed_grams:[30,40],mixed_kcal:220,
    scope:'Label numbers are test inputs entered by hand in a clean Chrome profile. An additional malformed-storage test is isolated at the end.'},null,2)+'\n');
  console.log(checks);
}finally{await browser.close();}
