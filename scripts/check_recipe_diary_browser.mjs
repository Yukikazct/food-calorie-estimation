import assert from 'node:assert/strict';
import {mkdir, writeFile} from 'node:fs/promises';
import {join, resolve} from 'node:path';
import {openBrowser} from './browser_client.mjs';

const output = resolve(process.env.FOOD_RECIPE_UI_OUTPUT || 'runs/portion_workflow_20261123/recipe_builder');
const browser = await openBrowser(process.env.FOOD_APP_URL || 'http://127.0.0.1:8780/');
const {click, choose, evaluate, until, call} = browser;
const single = '#singleMenu .recipe-builder';
const first = '.meal-item:nth-child(1)', second = '.meal-item:nth-child(2)';
const multiRecipe = first + ' .recipe-builder';
const q = s => 'document.querySelector(' + JSON.stringify(s) + ')';
const field = (s,value) => choose(s,String(value),'input');
const row = (panel,index) => panel + ' .recipe-ingredient:nth-child(' + index + ')';
const diary = "JSON.parse(localStorage.getItem('foodcal_meals_v1') || '[]')";
const ready = () => until("document.readyState === 'complete' && typeof info !== 'undefined' && info?.token && window.recipeBuilder");
const checks = [];
async function open(panel) {
  if (!await evaluate(q(panel) + '.open')) await click(panel+' summary');
  await until(q(panel+' .recipe-food') + '?.options.length > 1');
}
async function ingredient(panel, index, food, grams) {
  const part=row(panel,index);
  await field(part+' .recipe-search', food);
  await choose(part+' .recipe-food', food);
  await field(part+' .recipe-grams', grams);
}
try {
  await mkdir(output,{recursive:true});
  await ready();
  await choose('#recognitionProfile','food101'); await choose('#mode','single');
  await choose('#food','pizza'); await field('#grams',185);
  await open(single);
  assert(await evaluate(q(single+' .recipe-food')+'.options.length > 587'));
  await field(single+' .recipe-name','家常双拼饭'); await field(single+' .recipe-yield',400);
  await ingredient(single,1,'dfood_000',200);
  await click(single+' .recipe-add'); await ingredient(single,2,'dfood_000',100);
  await click(single+' .recipe-use'); await until(q(single+' .recipe-status')+".textContent.includes('合并用量')");
  assert.equal(await evaluate(q('#food')+'.value'),'pizza');
  assert.equal(await evaluate(q('#grams')+'.value'),'185');
  await ingredient(single,2,'dfood_015',5000.1);
  await click(single+' .recipe-use'); await until(q(single+' .recipe-status')+".textContent.includes('5000')");
  await field(row(single,2)+' .recipe-grams',100);
  await field(single+' .recipe-yield',1);
  await click(single+' .recipe-use'); await until(q(single+' .recipe-status')+".textContent.includes('1000')");
  assert.equal(await evaluate(q('#food')+'.value'),'pizza');
  await field(single+' .recipe-yield',400); await click(single+' .recipe-use');
  await until(q('#food')+".value.startsWith('recipe_') && !busy");
  const originalId = await evaluate(q('#food')+'.value');
  assert.match(originalId,/^recipe_[0-9a-f]{32}$/);
  assert.equal(await evaluate(q('#grams')+'.value'),'');
  checks.push('duplicate_and_over_limit_ingredient_or_implausible_yield_refused_without_changing_previous_food_or_grams',
    'selecting_verified_recipe_clears_previous_food_weight_does_not_use_entire_yield');

  await field('#grams',401); await click('#estimate');
  await until(q('#message')+".textContent.includes('不能超过整锅')");
  assert(await evaluate(q('#saveSingleMeal')+'.disabled'));
  await field('#grams',160); await click(single+' .recipe-use');
  await until(q(single+' .recipe-status')+".textContent.includes('已采用') && !busy");
  assert.equal(await evaluate(q('#food')+'.value'),originalId);
  assert.equal(await evaluate(q('#grams')+'.value'),'160');
  await click('#estimate'); await until('!' + q('#saveSingleMeal') + '.disabled');
  assert.equal(await evaluate(q('#result')+'.textContent'),'139.8 千卡');
  assert.match(await evaluate(q('#note')+'.textContent'),/400 克.*349\.5 千卡/);
  assert.equal(await evaluate('document.querySelectorAll("#sources .recipe-source").length'),2);
  assert(await evaluate('document.querySelectorAll("#sources a").length >= 1'));
  await evaluate(q('#result')+'.scrollIntoView({block:"center"})');
  await browser.capture(join(output,'recipe-eaten-portion.png'));
  await click('#saveSingleMeal'); await until(diary+'.length === 1');
  const original = (await evaluate(diary))[0];
  const recipe = {name:'家常双拼饭',yield_grams:400,ingredients:[{class_name:'dfood_000',grams:200},{class_name:'dfood_015',grams:100}]};
  assert.deepEqual(original.items[0].recipe,recipe);
  assert.equal(original.items[0].class_name,originalId); assert.equal(original.items[0].kcal_low,139.8);
  checks.push('same_recipe_reapply_retains_eaten_weight_larger_than_batch_rejected_160g_of_400g_is_139_8_kcal',
    'single_diary_saves_recipe_snapshot_and_visible_per_ingredient_source');

  await call('Page.reload',{ignoreCache:true}); await ready(); await click('#mealLog summary');
  const edit='.meal-log-edit[data-id="'+original.id+'"]';
  await until(q(edit)); await click(edit); await field('#mealLogEditGrams',80); await click('#mealLogEditSave');
  await until(diary+'[0].items[0].grams === 80');
  const changed = (await evaluate(diary))[0];
  assert.deepEqual(changed.items[0].recipe,recipe);
  assert.equal(changed.items[0].class_name,originalId);
  assert.equal(changed.items[0].kcal_low,69.9); assert.equal(changed.kcal_low,69.9);
  const reuse='.meal-log-reuse[data-portions="true"][data-id="'+original.id+'"]';
  await click(reuse); await until(q(first+' .item-food')+'.value === '+JSON.stringify(originalId));
  assert.equal(await evaluate(q(first+' .item-grams')+'.value'),'80');
  assert.equal(await evaluate(q(first+' .item-confirmed')+'.checked'),false);
  await open(multiRecipe);
  assert.equal(await evaluate(q(multiRecipe+' .recipe-name')+'.value'),'家常双拼饭');
  assert.equal(await evaluate(q(multiRecipe+' .recipe-yield')+'.value'),'400');
  assert.deepEqual(await evaluate('Array.from('+q(multiRecipe)+".querySelectorAll('.recipe-food'),n=>n.value)"),['dfood_000','dfood_015']);
  checks.push('page_reload_recomputes_diary_edit_from_saved_recipe_then_reuses_recipe_and_grams_in_mixed_draft_unconfirmed');

  await field(multiRecipe+' .recipe-yield',500);
  await click(multiRecipe+' .recipe-use');
  await until(q(first+' .item-food')+".value.startsWith('recipe_') && "+q(first+' .item-food')+'.value !== '+JSON.stringify(originalId)+' && !busy');
  const revisedId = await evaluate(q(first+' .item-food')+'.value');
  assert.equal(await evaluate(q(first+' .item-grams')+'.value'),'');
  assert.equal(await evaluate(q(first+' .item-confirmed')+'.checked'),false);
  await field(first+' .item-grams',100); await click(first+' .item-confirmed');
  await click('#addManualItem'); await choose(second+' .item-food','waffles');
  await field(second+' .item-grams',50); await click(second+' .item-confirmed');
  await click('#estimateMeal'); await until('!'+q('#saveMeal')+'.disabled');
  await click('#saveMeal'); await until(diary+'.length===2');
  const [previous, mixed] = await evaluate(diary);
  assert.deepEqual(previous,changed);
  assert.equal(mixed.items[0].class_name,revisedId); assert.notEqual(revisedId,originalId);
  assert.equal(mixed.items[0].recipe.name,previous.items[0].recipe.name);
  assert.equal(mixed.items[0].recipe.yield_grams,500); assert.equal(mixed.items[0].kcal_low,69.9);
  assert.equal(mixed.items[1].class_name,'waffles');
  assert.equal(mixed.kcal_low,Math.round((69.9+mixed.items[1].kcal_low)*100)/100);
  assert.equal(mixed.kcal_high,Math.round((69.9+mixed.items[1].kcal_high)*100)/100);
  checks.push('editing_same_name_recipe_assigns_distinct_source_clears_stale_grams_keeps_original_saved_recipe',
    'mixed_meal_combines_actual_recipe_fraction_with_an_independently_confirmed_food');
  const book = "JSON.parse(localStorage.getItem('foodcal_recipes_v1') || '[]')";
  assert.equal(await evaluate(book + '.length'),2);
  await call('Page.reload',{ignoreCache:true}); await ready(); await choose('#mode','single'); await open(single);
  const shelf=single+' .recipe-saved-choice', fromShelf=single+' .recipe-saved-use';
  assert.equal(await evaluate(q(shelf)+'.options.length'),3);
  await choose(shelf,originalId);
  assert.equal(await evaluate(q('#food')+'.value'),'');
  assert.match(await evaluate(q(single+' .recipe-saved-detail')+'.textContent'),/米饭 200 克/);
  await click(fromShelf); await until(q('#food')+'.value === '+JSON.stringify(originalId));
  assert.equal(await evaluate(q('#grams')+'.value'),'');
  await field('#grams',83);
  await choose(shelf,revisedId); await click(single+' .recipe-saved-edit');
  assert.equal(await evaluate(q('#food')+'.value'),originalId);
  assert.equal(await evaluate(q('#grams')+'.value'),'83');
  assert.equal(await evaluate(q(single+' .recipe-yield')+'.value'),'500');
  await field(row(single,2)+' .recipe-grams',120);
  await click(single+' .recipe-use'); await until(book+'.length === 3 && !busy');
  const shelfOnlyId=await evaluate(q('#food')+'.value');
  assert(![originalId,revisedId].includes(shelfOnlyId));
  assert.equal(await evaluate(q('#grams')+'.value'),'');
  assert.equal(await evaluate(diary+'.length'),2);
  await call('Page.reload',{ignoreCache:true}); await ready();
  await choose('#mode','single'); await open(single);
  await choose(shelf,shelfOnlyId);
  assert.match(await evaluate(q(single+' .recipe-saved-detail')+'.textContent'),/杂粮饭 120 克/);
  const options=await evaluate('Array.from('+q(shelf)+'.options,o=>[o.value,o.textContent])');
  assert.notEqual(options.find(o=>o[0]===shelfOnlyId)[1],options.find(o=>o[0]===revisedId)[1]);
  assert.match(options.find(o=>o[0]===shelfOnlyId)[1],/杂粮饭 120 克/);
  assert.match(options.find(o=>o[0]===revisedId)[1],/杂粮饭 100 克/);
  await click(fromShelf); await until(q('#food')+'.value === '+JSON.stringify(shelfOnlyId));
  await click(single+' .recipe-saved-edit'); await click(single+' .recipe-use');
  await until(q(single+' .recipe-status')+".textContent.includes('已采用')");
  assert.equal(await evaluate(book+'.length'),3);
  assert.equal(await evaluate(q('#food')+'.value'),shelfOnlyId);
  checks.push('recipe_shelf_persists_without_a_diary_entry_pick_never_fills_consumed_grams',
    'editing_saved_recipe_alone_leaves_active_food_and_grams_unchanged_saves_revision_as_new_id_unchanged_edit_reuses_id');

  await click(single+' .recipe-saved-edit'); await field(single+' .recipe-name','未提交的周末配方');
  await field(row(single,1)+' .recipe-grams',213);
  await choose(shelf,revisedId);
  await call('Runtime.evaluate',{expression:"window.recipePeer=open(location.href,'recipe-peer'); Boolean(recipePeer)",userGesture:true});
  await until("recipePeer?.document.readyState === 'complete' && recipePeer.document.querySelector('#singleMenu .recipe-builder') && recipePeer.document.querySelector('#recognitionProfile').options.length >= 2");
  await evaluate("const peerForm=recipePeer.document.querySelector('#singleMenu .recipe-builder'); peerForm.open=true;");
  await until("recipePeer.document.querySelector('#singleMenu .recipe-saved-choice')?.options.length===4");
  await evaluate("const peerShelf=recipePeer.document.querySelector('#singleMenu .recipe-saved-choice'); peerShelf.value="+JSON.stringify(originalId)+"; peerShelf.dispatchEvent(new recipePeer.Event('change',{bubbles:true})); recipePeer.document.querySelector('#singleMenu .recipe-saved-remove').click()");
  await until(book+'.length===2 && '+q(shelf)+'.options.length===3');
  assert.equal(await evaluate(q(shelf)+'.value'),revisedId);
  assert.equal(await evaluate(q(single+' .recipe-name')+'.value'),'未提交的周末配方');
  assert.equal(await evaluate(q(row(single,1)+' .recipe-grams')+'.value'),'213');
  await click(fromShelf); await until(q('#food')+'.value === '+JSON.stringify(revisedId));
  assert.equal(await evaluate(q(single+' .recipe-name')+'.value'),'未提交的周末配方');
  await click(single+' summary'); await click(single+' summary');
  await until(q(single)+'.open');
  assert.equal(await evaluate(q(single+' .recipe-name')+'.value'),'未提交的周末配方');
  assert.equal(await evaluate(q(row(single,1)+' .recipe-grams')+'.value'),'213');
  await evaluate('recipePeer.close()');
  assert.deepEqual((await evaluate(diary))[0].items[0].recipe,recipe);
  checks.push('cross_tab_shelf_removal_updates_available_choices_preserves_selected_shelf_item_and_unsaved_ingredient_draft',
    'adopting_a_saved_recipe_or_reopening_panel_preserves_in_progress_new_recipe_draft');
  await call('Page.reload',{ignoreCache:true}); await ready();
  await click('#mealLog summary'); await until(q(edit)); await click(edit);
  await field('#mealLogEditGrams',100); await click('#mealLogEditSave');
  await until(diary+'[0].items[0].grams===100');
  assert.equal((await evaluate(diary))[0].items[0].kcal_low,87.38);
  assert(!(await evaluate(book)).some(record=>record.id===originalId));
  checks.push('removing_recipe_from_shelf_leaves_original_diary_snapshot_editable_after_reload_without_refavoriting');
  assert.deepEqual(browser.errors,[]);
  await writeFile(join(output,'diary_verification.json'),JSON.stringify({checks,actual_recipe:recipe,
    source_densities_kcal_per_100g:{dfood_000:116,dfood_015:117.5},batch_kcal:349.5,
    original_single:{grams:160,kcal:139.8},diary_edit:{grams:80,kcal:69.9},
    revised_batch_g:500,revised_recipe_portion_g:100,revised_recipe_kcal:69.9,
    mixed_meal_kcal:[mixed.kcal_low,mixed.kcal_high], original_id:originalId, revised_id:revisedId,
    api:'real localhost app and diary; UI only for creating and editing culinary records'},null,2)+'\n');
  console.log('Passed',checks.length,'recipe diary integration scenarios');
} finally { await browser.close(); }
