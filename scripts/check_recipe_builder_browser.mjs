import assert from 'node:assert/strict';
import {mkdir, readFile, writeFile} from 'node:fs/promises';
import {join, resolve} from 'node:path';
import {openBrowser} from './browser_client.mjs';

const output = resolve(process.env.FOOD_RECIPE_UI_OUTPUT || 'runs/portion_workflow_20261123/recipe_builder');
const url = process.env.FOOD_APP_URL || 'http://127.0.0.1:8780/';
const browser = await openBrowser(url);
const {click, choose, evaluate, until} = browser;
const checks = [];
const scope = '#verifyRecipe ';
const q = value => 'document.querySelector(' + JSON.stringify(scope+value) + ')';
const row = i => '.recipe-ingredient:nth-child(' + i + ') ';
const input = (selector,value) => choose(scope + selector,String(value),'input');
const select = (selector,value) => choose(scope + selector,String(value));
const tap = selector => click(scope + selector);
const status = () => evaluate(q('.recipe-status') + '.textContent');
const optionIds = selector => evaluate('Array.from(' + q(selector) + '.options, option => option.value)');
try {
  await mkdir(output, {recursive:true});
  await until("document.readyState === 'complete' && typeof info !== 'undefined' && info?.token");
  // Authenticate through the normal app to independently check ingredient calories on submit.
  // This test sets up the isolated UI callback so it works across backend integration changes.
  await evaluate(await readFile(new URL('../foodcal/static/recipe-builder.js',import.meta.url),'utf8'));
  await evaluate(`window.recipeFixture = {current:null, calls:[], mode:'normal', errors:0};
    window.verifyFoods = [...info.chinese_reference_foods,
      ...info.usda_reference_foods.map(f=>({...f,source_label:'USDA FDC '+f.fdc_id})),
      ...info.classes.map(f=>({...f,source_label:'Food-101 参考范围'}))];
    const host=document.createElement('section'); host.id='verifyRecipe';
    host.className='card'; document.querySelector('main').prepend(host);
    host.append(recipeBuilder({selectId:'recipe-fixture', foods:()=>verifyFoods, getRecipe:()=>recipeFixture.current,
      isBusy:()=>Boolean(recipeFixture.busy), onUse: async recipe=>{
        recipeFixture.calls.push(structuredClone(recipe));
        if(recipeFixture.mode==='reject') throw Error('校验服务暂不可用');
        if(recipeFixture.mode==='pause') await new Promise(resolve=>recipeFixture.resume=resolve);
        const nutrition=await Promise.all(recipe.ingredients.map(async row=>{
          const response=await fetch('/api/estimate',{method:'POST',headers:{'Content-Type':'application/json','X-Food-Token':info.token},body:JSON.stringify(row)});
          if(!response.ok) throw Error('原料营养来源不可用');
          return response.json();
        }));
        recipeFixture.whole = nutrition.reduce((total,item)=>total+item.kcal_low,0);
        recipeFixture.current = structuredClone(recipe);
      }}));`);
  await tap('summary');
  await until(q('.recipe-food') + '?.options.length > 587');
  assert.equal(await evaluate(q('.recipe-ingredient') + '.querySelector("legend").textContent'),'食材 1');
  await tap('.recipe-use'); assert.match(await status(),/菜名/);
  await input('.recipe-name','甲'.repeat(81)); await tap('.recipe-use'); assert.match(await status(),/80/);
  await input('.recipe-name','家常双拼饭');
  await input('.recipe-yield',50001); await tap('.recipe-use'); assert.match(await status(),/50000/);
  await input('.recipe-yield',380.75); await tap('.recipe-use'); assert.match(await status(),/营养参考条目/);
  const riceSearch=row(1)+'.recipe-search', riceFood=row(1)+'.recipe-food', riceGrams=row(1)+'.recipe-grams';
  await input(riceSearch,'dfood_000');
  assert.deepEqual(await optionIds(riceFood),['','dfood_000']);
  await select(riceFood,'dfood_000');
  await input(riceGrams,5001); await tap('.recipe-use'); assert.match(await status(),/5000/);
  await input(riceGrams,200.25);
  await tap('.recipe-add');
  await input(row(2)+'.recipe-search','dfood_000'); await select(row(2)+'.recipe-food','dfood_000');
  await input(row(2)+'.recipe-grams',95.5); await tap('.recipe-use');
  assert.match(await status(),/第 1 项相同/);
  assert.equal(await evaluate('recipeFixture.calls.length'),0);
  await input(row(2)+'.recipe-search','杂粮饭');
  assert.equal(await evaluate(q(row(2)+'.recipe-food')+'.value'),'');
  await select(row(2)+'.recipe-food','dfood_015');
  await input(row(2)+'.recipe-grams',95.5);
  checks.push('real_587_plus_source_catalog_stable_ids_search_and_required_fields_80_char_50000_and_5000_limits',
    'duplicates_are_rejected_and_changing_search_requires_a_new_exact_nutrition_source');

  await evaluate("recipeFixture.mode = 'reject'");
  await tap('.recipe-use'); await until(q('.recipe-status')+".textContent.includes('校验服务暂不可用')");
  assert.equal(await evaluate(q(riceFood)+'.value'),'dfood_000');
  assert.equal(await evaluate(q(riceGrams)+'.value'),'200.25');
  await tap('summary'); await tap('summary');
  await until(q('.recipe-builder')+'.open');
  assert.equal(await evaluate(q(row(2)+'.recipe-food')+'.value'),'dfood_015');
  await evaluate("recipeFixture.mode = 'pause'");
  await tap('.recipe-use'); await until("typeof recipeFixture.resume === 'function'");
  await tap('.recipe-use');
  assert.equal(await evaluate('recipeFixture.calls.length'),2);
  await evaluate("recipeFixture.resume();");
  await until(q('.recipe-status')+".textContent.includes('已采用配方')");
  const expected = {name:'家常双拼饭',yield_grams:380.75,ingredients:[
    {class_name:'dfood_000',grams:200.25},{class_name:'dfood_015',grams:95.5}]};
  assert.deepEqual(await evaluate('recipeFixture.current'),expected);
  assert.equal(await evaluate("document.querySelector('#grams').value"),'');
  const whole = await evaluate('recipeFixture.whole');
  assert(whole > 0);
  checks.push('failed_submission_retains_values_reopen_preserves_draft_and_double_click_submits_once',
    'actual_calorie_api_resolves_both_ingredients_callback_only_receives_recipe_never_eaten_grams');
  await evaluate(q('.recipe-builder') + '.scrollIntoView({block:"start"})');
  await browser.capture(join(output,'recipe-entry.png'));
  // Exercise editing externally selected recipes without assuming anything about their calorie totals.
  await evaluate("recipeFixture.current={name:'修改后的配方',yield_grams:50000,ingredients:[{class_name:'dfood_000',grams:5000}]}; document.querySelector('#verifyRecipe details').dispatchEvent(new Event('recipecontrols'))");
  assert.equal(await evaluate(q('.recipe-name')+'.value'),'修改后的配方');
  assert.equal(await evaluate(q(riceFood)+'.value'),'dfood_000');
  assert.equal(await evaluate(q(riceGrams)+'.value'),'5000');
  await evaluate("recipeFixture.mode='normal'");
  await tap('.recipe-use'); await until(q('.recipe-status')+".textContent.includes('已采用配方')");
  assert.deepEqual((await evaluate('recipeFixture.calls')).at(-1).ingredients,[{class_name:'dfood_000',grams:5000}]);
  await evaluate("recipeFixture.current={name:'旧配方',yield_grams:240,ingredients:[{class_name:'retired_id',grams:120}]}; document.querySelector('#verifyRecipe details').dispatchEvent(new Event('recipecontrols'))");
  assert.match(await status(),/不可用/);
  assert.equal(await evaluate(q(riceFood)+'.value'),'');
  await tap('.recipe-use'); assert.match(await status(),/选择营养参考条目/);
  checks.push('editing_existing_recipe_round_trips_maximum_allowed_values_missing_nutrition_reference_cannot_submit');

  await evaluate("recipeFixture.current=null; document.querySelector('#verifyRecipe details').dispatchEvent(new Event('recipecontrols'))");
  await evaluate("for(let i=0;i<24;i++)document.querySelector('#verifyRecipe .recipe-add').click()");
  assert.equal(await evaluate("document.querySelectorAll('#verifyRecipe .recipe-ingredient').length"),20);
  assert(await evaluate(q('.recipe-add')+'.disabled'));
  await tap(row(10)+'.recipe-remove');
  assert.equal(await evaluate("document.querySelectorAll('#verifyRecipe .recipe-ingredient').length"),19);
  assert.equal(await evaluate(q(row(10)+'legend')+'.textContent'),'食材 10');
  assert(!(await evaluate(q('.recipe-add')+'.disabled')));
  await evaluate("recipeFixture.busy=true; document.querySelector('#verifyRecipe details').dispatchEvent(new Event('recipecontrols'))");
  assert(await evaluate(q('.recipe-fields')+'.disabled'));
  await tap('.recipe-add'); assert.equal(await evaluate("document.querySelectorAll('#verifyRecipe .recipe-ingredient').length"),19);
  assert.deepEqual(browser.errors,[]);
  checks.push('twenty_ingredient_cap_remove_renumbers_rows_busy_form_rejects_mutations');
  await writeFile(join(output,'module_verification.json'),JSON.stringify({checks,source_catalog:await evaluate('verifyFoods.length'),
    accepted_recipe:expected,verified_whole_kcal_low:whole,method:'Standalone module callback in real browser with live /api/info and per-ingredient /api/estimate'},null,2)+'\n');
  console.log('Passed',checks.length,'recipe module scenarios');
} finally { await browser.close(); }
