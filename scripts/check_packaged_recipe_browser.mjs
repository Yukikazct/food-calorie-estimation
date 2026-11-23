import assert from 'node:assert/strict';
import {mkdir, writeFile} from 'node:fs/promises';
import {join,resolve} from 'node:path';
import {openBrowser} from './browser_client.mjs';

const output=resolve(process.env.FOOD_RECIPE_UI_OUTPUT || 'runs/portion_workflow_20261123/recipe_builder');
const browser=await openBrowser(process.env.FOOD_APP_URL || 'http://127.0.0.1:8780/');
const {click,choose,evaluate,until,call}=browser;
const p='#singleMenu .package-label', b='#singleMenu .recipe-builder';
const q=s=>'document.querySelector('+JSON.stringify(s)+')';
const input=(s,n)=>choose(s,String(n),'input');
const row=i=>b+' .recipe-ingredient:nth-child('+i+')';
const diary="JSON.parse(localStorage.getItem('foodcal_meals_v1') || '[]')";
const book="JSON.parse(localStorage.getItem('foodcal_recipes_v1') || '[]')";
const ready=()=>until("document.readyState==='complete' && typeof info!=='undefined' && info?.token && window.recipeBuilder");
const checks=[];
async function open(s) {
  if (!await evaluate(q(s)+'.open')) await click(s+' summary');
}
async function addLabel(energy,net) {
  await open(p);
  await input(p+'-name','家用芝麻酱'); await choose(p+'-unit','kJ'); await input(p+'-energy',energy);
  await input(p+'-basis',50); await input(p+'-net',net); await click(p+'-activate');
  await until(q('#food')+".value.startsWith('label_') && !busy");
  const id=await evaluate(q('#food')+'.value');
  await input('#grams',10); await click('#estimate'); await until('!'+q('#saveSingleMeal')+'.disabled');
  await click('#saveSingleMeal'); await until(diary+".some(e=>e.items.some(i=>i.class_name==="+JSON.stringify(id)+"))");
  return id;
}
try {
  await mkdir(output,{recursive:true}); await ready(); await choose('#mode','single');
  const a=await addLabel(418.4,120);
  const c=await addLabel(104.6,160);
  assert.notEqual(a,c);
  const labelMeals=await evaluate(diary);
  assert.equal(labelMeals[0].items[0].kcal_low,20);
  assert.equal(labelMeals[1].items[0].kcal_low,5);
  const labelA=labelMeals[0].items[0].package_label;
  const labelB=labelMeals[1].items[0].package_label;
  await call('Page.reload',{ignoreCache:true}); await ready(); await choose('#mode','single'); await open(b);
  await until(q(row(1)+' .recipe-food')+'?.options.length > 1');
  await input(b+' .recipe-name','芝麻酱拌饭'); await input(b+' .recipe-yield',300);
  await input(row(1)+' .recipe-search','dfood_000'); await choose(row(1)+' .recipe-food','dfood_000'); await input(row(1)+' .recipe-grams',200);
  await click(b+' .recipe-add');
  await input(row(2)+' .recipe-search','家用芝麻酱');
  const options=await evaluate('Array.from('+q(row(2)+' .recipe-food')+'.options,o=>[o.value,o.textContent])');
  assert.deepEqual(options.map(x=>x[0]).sort(),['',a,c].sort());
  assert.match(options.find(x=>x[0]===a)[1],/120/); assert.match(options.find(x=>x[0]===c)[1],/160/);
  await choose(row(2)+' .recipe-food',a); await input(row(2)+' .recipe-grams',25); await click(b+' .recipe-use');
  await until(q('#food')+".value.startsWith('recipe_') && !busy");
  const recipeA=await evaluate(q('#food')+'.value');
  await input('#grams',150); await click('#estimate'); await until('!'+q('#saveSingleMeal')+'.disabled');
  assert.equal(await evaluate(q('#result')+'.textContent'),'141.0 千卡');
  assert.match(await evaluate(q('#note')+'.textContent'),/整锅成品 300 克，282.0 千卡/);
  const sources=await evaluate(q('#sources')+'.textContent');
  assert.match(sources,/芝麻酱.*25 克.*50.0 千卡/);
  assert.match(sources,/418.4/); assert.match(sources,/50 克/);
  await click('#saveSingleMeal'); await until(diary+'.length===3');
  const recipeMeal=(await evaluate(diary))[2];
  assert.deepEqual(recipeMeal.items[0].recipe.ingredients[1],{class_name:a,package_label:labelA,grams:25});
  checks.push('actual_manual_package_labels_of_two_same_named_sauces_remain_selectable_by_exact_id_and_package_size_after_reload',
    '25g_of_418_4kJ_per_50g_sauce_adds_50kcal_to_rice_real_300g_batch_282kcal_eaten_150g_141kcal');

  await input(row(2)+' .recipe-search','家用芝麻酱'); await choose(row(2)+' .recipe-food',c);
  await click(b+' .recipe-use');
  await until(q('#food')+'.value !== '+JSON.stringify(recipeA)+' && '+q('#food')+".value.startsWith('recipe_') && !busy");
  const recipeB=await evaluate(q('#food')+'.value');
  assert.equal(await evaluate(q('#grams')+'.value'),'');
  await input('#grams',150); await click('#estimate'); await until('!'+q('#saveSingleMeal')+'.disabled');
  assert.equal(await evaluate(q('#result')+'.textContent'),'122.3 千卡');
  const storedB=await evaluate(book+'.find(e=>e.id==='+JSON.stringify(recipeB)+')');
  assert.deepEqual(storedB.recipe.ingredients[1],{class_name:c,package_label:labelB,grams:25});
  assert.deepEqual((await evaluate(diary))[2],recipeMeal);
  checks.push('same_name_sauce_with_104_6kJ_per_50g_creates_distinct_formula_244_5_batch_122_25_kcal_portion_and_preserves_old_diary');
  await evaluate('window.confirm=()=>true');
  await open('#mealLog');
  for (const item of labelMeals) {
    await click('.meal-log-delete[data-id="'+item.id+'"]');
    await until('!'+diary+'.some(e=>e.id==='+JSON.stringify(item.id)+')');
  }
  await call('Page.reload',{ignoreCache:true}); await ready(); await choose('#mode','single'); await open(b);
  await until(q(b+' .recipe-saved-choice')+'?.options.length===3');
  await choose(b+' .recipe-saved-choice',recipeA); await click(b+' .recipe-saved-use');
  await until(q('#food')+'.value === '+JSON.stringify(recipeA));
  await click(b+' .recipe-saved-edit');
  assert.equal(await evaluate(q(row(2)+' .recipe-food')+'.value'),a);
  await input(row(2)+' .recipe-search','家用芝麻酱');
  assert.deepEqual((await evaluate('Array.from('+q(row(2)+' .recipe-food')+'.options,o=>o.value)')).sort(),['',a,c].sort());
  await choose(row(2)+' .recipe-food',a); await click(b+' .recipe-use');
  await until(q(b+' .recipe-status')+".textContent.includes('已采用') && !busy");
  assert.equal(await evaluate(q('#food')+'.value'),recipeA); assert.equal(await evaluate(book+'.length'),2);
  await open('#mealLog');
  const edit='.meal-log-edit[data-id="'+recipeMeal.id+'"]'; await until(q(edit)); await click(edit);
  await input('#mealLogEditGrams',75); await click('#mealLogEditSave'); await until(diary+'[0].items[0].grams===75');
  const corrected=(await evaluate(diary))[0];
  assert.equal(corrected.items[0].kcal_low,70.5);
  assert.deepEqual(corrected.items[0].recipe.ingredients[1].package_label,labelA);
  checks.push('removing_original_package_diary_rows_then_reloading_recovers_both_labels_from_saved_recipe_snapshots',
    'unchanged_labeled_recipe_revision_deduplicates_and_historical_diary_75g_recomputes_70_5kcal_with_original_sauce');
  assert.deepEqual(browser.errors,[]);
  await writeFile(join(output,'package_ingredient_verification.json'),JSON.stringify({checks,first_label:labelA,second_label:labelB,
    common_source_rice_g:200,common_source_rice_kcal:232,sauce_g:25,cooked_yield_g:300,
    first_batch_kcal:282,second_batch_kcal:244.5,first_150g_kcal:141,second_150g_kcal:122.25,first_75g_kcal:70.5},null,2)+'\n');
  console.log('Passed',checks.length,'recipe package ingredient checks');
} finally {await browser.close();}
