import assert from 'node:assert/strict';
import {mkdir, writeFile} from 'node:fs/promises';
import {join, resolve} from 'node:path';
import {openBrowser} from './browser_client.mjs';

const output=resolve(process.env.FOOD_RECIPE_UI_OUTPUT || 'runs/portion_workflow_20261123/recipe_builder');
const browser=await openBrowser(process.env.FOOD_APP_URL || 'http://127.0.0.1:8780/');
const {click,choose,evaluate,until,call}=browser;
const q=s=>'document.querySelector('+JSON.stringify(s)+')';
const field=(s,n)=>choose(s,String(n),'input');
const diary="JSON.parse(localStorage.getItem('foodcal_meals_v1')||'[]')";
const single='#singlePersonal .recipe-servings', builder='#singleMenu .recipe-builder';
const left='.meal-item:nth-child(1)', right='.meal-item:nth-child(2)', mixed=left+' .recipe-servings';
const ready=()=>until("document.readyState==='complete' && typeof info!=='undefined' && info?.token && window.recipeServings");
const checks=[];
try {
  await mkdir(output,{recursive:true}); await ready();
  await choose('#recognitionProfile','food101'); await choose('#mode','single'); await choose('#food','pizza');
  assert.equal(await evaluate(q(single)),null);
  await click(builder+' summary'); await until(q(builder+' .recipe-food')+'?.options.length>1');
  await field(builder+' .recipe-name','六等份米饭'); await field(builder+' .recipe-yield',720);
  await field(builder+' .recipe-search','dfood_000'); await choose(builder+' .recipe-food','dfood_000');
  await field(builder+' .recipe-grams',600); await click(builder+' .recipe-use');
  await until(q('#food')+".value.startsWith('recipe_') && !busy");
  const recipeId=await evaluate(q('#food')+'.value');
  await field('#grams',44); await click(single+' summary');
  await field(single+' .recipe-total-parts',0.5); await field(single+' .recipe-eaten-parts',1);
  assert(await evaluate(q(single+' .recipe-portion-use')+'.disabled'));
  assert.match(await evaluate(q(single+' .recipe-portion-preview')+'.textContent'),/正整数/);
  await field(single+' .recipe-total-parts',6); await field(single+' .recipe-eaten-parts',6.1);
  assert(await evaluate(q(single+' .recipe-portion-use')+'.disabled'));
  await field(single+' .recipe-eaten-parts',0);
  assert(await evaluate(q(single+' .recipe-portion-use')+'.disabled'));
  await field(single+' .recipe-eaten-parts',1.5);
  assert.match(await evaluate(q(single+' .recipe-portion-preview')+'.textContent'),/180 克/);
  assert.equal(await evaluate(q('#grams')+'.value'),'44');
  await click(single+' .recipe-portion-use');
  assert.equal(await evaluate(q('#grams')+'.value'),'180');
  assert.equal(await evaluate('singlePortion.portionMethod'),'recipe_servings');
  await click('#estimate'); await until('!'+q('#saveSingleMeal')+'.disabled');
  assert.equal(await evaluate(q('#result')+'.textContent'),'174.0 千卡');
  await click('#saveSingleMeal'); await until(diary+'.length===1');
  const original=(await evaluate(diary))[0];
  assert.deepEqual(original.items[0].recipe_servings,{yield_grams:720,total_parts:6,eaten_parts:1.5});
  assert.equal(original.items[0].portion_method,'recipe_servings');
  assert.match(await evaluate(q('#mealLogList')+'.textContent'),/配方等份换算.*720 克分成 6 等份，本次吃了 1.5 份/);
  assert(await evaluate(q('#singlePersonal .weighed-history')+'.hidden'));
  checks.push('whole_720g_six_parts_eaten_1_5_only_explicit_apply_sets_180g_and_174kcal',
    'invalid_fractional_or_zero_total_excess_eaten_and_zero_eaten_keep_prior_grams',
    'diary_preserves_batch_total_parts_and_eaten_parts_excludes_converted_grams_from_actual_weighing_history');

  await field('#grams',97);
  assert.equal(await evaluate('singlePortion.portionMethod'),'entered');
  assert.equal(await evaluate('singlePortion.recipeServings'),null);
  assert.equal(await evaluate(q(single+' .recipe-total-parts')+'.value'),'');
  assert.equal(await evaluate(q(single+' .recipe-eaten-parts')+'.value'),'');
  await click('#estimate'); await until('!'+q('#saveSingleMeal')+'.disabled'); await click('#saveSingleMeal');
  await until(diary+'.length===2');
  const manual=(await evaluate(diary))[1];
  assert.equal(manual.items[0].portion_method,'entered');
  assert(!('recipe_servings' in manual.items[0]));
  await field(single+' .recipe-total-parts',6); await field(single+' .recipe-eaten-parts',1);
  await click(single+' .recipe-portion-use'); await choose('#food','waffles');
  assert.equal(await evaluate(q('#grams')+'.value'),''); assert.equal(await evaluate(q(single)),null);
  assert.equal(await evaluate('singlePortion.recipeServings'),null);
  const limits=await evaluate(`[
    [{yield_grams:20000,total_parts:4,eaten_parts:1},20000],
    [{yield_grams:20000,total_parts:3,eaten_parts:1},20000],
    [{yield_grams:20,total_parts:3,eaten_parts:1},20],
    [{yield_grams:0.015,total_parts:1,eaten_parts:1},0.015],
    [{yield_grams:200,total_parts:2,eaten_parts:1},190],
    [{yield_grams:200,total_parts:2,eaten_parts:'1'},200],
  ].map(([v,y])=>window.recipeServings.grams(v,{yield_grams:y}))`);
  assert.deepEqual(limits,[5000,null,6.67,0.015,null,null]);
  checks.push('manual_draft_correction_removes_serving_provenance_and_entering_another_food_discards_old_grams',
    '5000g_boundary_fractional_rounding_small_positive_yield_and_wrong_recipe_evidence_checked');

  await call('Page.reload',{ignoreCache:true}); await ready(); await click('#mealLog summary');
  const edit='.meal-log-edit[data-id="'+original.id+'"]';
  await until(q(edit)); await click(edit); await field('#mealLogEditGrams',180); await click('#mealLogEditSave');
  await until('document.querySelector("#mealLogEdit").hidden');
  assert.deepEqual((await evaluate(diary))[0].items[0].recipe_servings,original.items[0].recipe_servings);
  await click(edit); await field('#mealLogEditGrams',150); await click('#mealLogEditSave');
  await until(diary+'[0].items[0].grams===150');
  const correction=(await evaluate(diary))[0];
  assert.equal(correction.items[0].portion_method,'manual_edit');
  assert.equal(correction.items[0].kcal_low,145);
  assert(!('recipe_servings' in correction.items[0]));
  checks.push('editing_diary_same_grams_keeps_fraction_evidence_changing_grams_recalculates_and_replaces_provenance');
  const reuse='.meal-log-reuse[data-portions="true"][data-id="'+original.id+'"]';
  await click(reuse); await until(q(left+' .item-food')+'.value === '+JSON.stringify(recipeId));
  assert.equal(await evaluate(q(left+' .item-grams')+'.value'),'150'); assert.equal(await evaluate(q(left+' .item-confirmed')+'.checked'),false);
  await click(left+' .item-confirmed');
  await click('#addManualItem'); await choose(right+' .item-food','waffles');
  await field(right+' .item-grams',42); await click(right+' .item-confirmed');
  await click(mixed+' summary'); await field(mixed+' .recipe-total-parts',4); await field(mixed+' .recipe-eaten-parts',0.5);
  assert.equal(await evaluate(q(left+' .item-grams')+'.value'),'150');
  await click(mixed+' .recipe-portion-use');
  assert.equal(await evaluate(q(left+' .item-grams')+'.value'),'90'); assert.equal(await evaluate(q(left+' .item-confirmed')+'.checked'),false);
  assert.equal(await evaluate(q(right+' .item-confirmed')+'.checked'),true); assert.equal(await evaluate(q(right+' .item-grams')+'.value'),'42');
  await click('#estimateMeal'); await until(q('#message')+".textContent.includes('勾选确认')");
  assert(await evaluate(q('#saveMeal')+'.disabled'));
  await click(left+' .item-confirmed'); await click('#estimateMeal'); await until('!'+q('#saveMeal')+'.disabled');
  await click('#saveMeal'); await until(diary+'.length===3');
  const saved=(await evaluate(diary))[2];
  assert.equal(saved.items[0].grams,90); assert.equal(saved.items[0].kcal_low,87);
  assert.equal(saved.items[0].portion_method,'recipe_servings'); assert.equal(saved.items[1].portion_method,'entered');
  assert.deepEqual(saved.items[0].recipe_servings,{yield_grams:720,total_parts:4,eaten_parts:0.5});
  await evaluate(q(mixed)+'.scrollIntoView({block:"center"})'); await browser.capture(join(output,'recipe-equal-servings.png'));
  checks.push('mixed_recipe_720g_four_parts_half_part_90g_87kcal_reconfirms_only_target_and_retains_other_dish');

  const localBuilder=left+' .recipe-builder';
  await click(localBuilder+' summary'); await until(q(localBuilder+' .recipe-food')+'?.options.length>1');
  await field(localBuilder+' .recipe-yield',360); await click(localBuilder+' .recipe-use');
  await until(q(left+' .item-food')+".value.startsWith('recipe_') && "+q(left+' .item-food')+'.value !== '+JSON.stringify(recipeId)+' && !busy');
  assert.equal(await evaluate(q(left+' .item-grams')+'.value'),''); assert.equal(await evaluate(q(left+' .item-confirmed')+'.checked'),false);
  assert.equal(await evaluate(q(mixed+' .recipe-total-parts')+'.value'),'');
  assert.equal(await evaluate(q(mixed+' .recipe-eaten-parts')+'.value'),'');
  assert.equal(await evaluate(q(right+' .item-grams')+'.value'),'42');
  checks.push('same_named_revised_recipe_drops_old_fraction_and_grams_in_mixed_row_without_affecting_other_row');
  assert.deepEqual(browser.errors,[]);
  await writeFile(join(output,'servings_verification.json'),JSON.stringify({checks,recipe_id:recipeId,yield_grams:720,batch_kcal:696,
    single:{total_parts:6,eaten_parts:1.5,grams:180,kcal:174},
    mixed:{total_parts:4,eaten_parts:.5,grams:90,kcal:87}, corrected_diary:{grams:150,kcal:145}},null,2)+'\n');
  console.log('Passed',checks.length,'recipe equal-servings integration checks');
} finally {await browser.close();}
