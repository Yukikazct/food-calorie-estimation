import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {mkdir, readFile, writeFile} from 'node:fs/promises';
import {join, resolve} from 'node:path';
import {openBrowser} from './browser_client.mjs';

const base = process.env.FOOD_APP_URL || 'http://127.0.0.1:8780/';
const retrieval = process.argv.includes('--retrieval');
const out = resolve(process.argv.slice(2).find(x=>!x.startsWith('--')) ||
  (retrieval ? 'runs/ingredient_photo_portion_v1/retrieval_browser' : 'runs/ingredient_photo_portion_v1/browser'));
const image = resolve('runs/open_food_browser_inputs_v1/rice.png');
const imageHash = createHash('sha256').update(await readFile(image)).digest('hex');
const rice = 'ingredient_fdc_169757';
const first = '.meal-item:first-child ', last = '.meal-item:last-child ';
const node = selector => 'document.querySelector(' + JSON.stringify(selector) + ')';
const diary = 'JSON.parse(localStorage.getItem("foodcal_meals_v1") || "[]")';
const views = [[1200,900],[390,844]];
await mkdir(out, {recursive:true});

async function check(width, height) {
  const browser = await openBrowser(base, {width, height, chromeArgs:['--disable-gpu']});
  const {call, choose, click, capture, evaluate, until, upload} = browser;
  const prop = (selector, key) => evaluate(node(selector) + '.' + key);
  const getMeals = () => evaluate('portionCalls.filter(c=>c.path==="/api/estimate-meal").length');
  const waitIdle = () => until('!busy && !detecting', 100000);
  async function pick(row, name, id) {
    if (!await prop(row+'.chinese-menu-search', 'open')) await click(row+'.chinese-menu-search summary');
    await choose(row+'.menu-query', name, 'input');
    await click(row+'.menu-result');
    await click(row+'.menu-choose');
    assert.equal(await prop(row+'.item-food','value'),id);
  }
  try {
    await until('typeof info!=="undefined" && info?.ingredient_photo_portion?.ready && !busy');
    if (retrieval) await until('info?.ingredient_retrieval_portion?.ready');
    const supported = await evaluate('info.ingredient_photo_portion.foods');
    assert(supported.includes(rice) && supported.includes('ingredient_fdc_170379'));
    const mappedFood = await evaluate('info.recipe_ingredient_foods.find(r=>r.id==="ingredient_fdc_169757")');
    assert.equal(mappedFood.kcal_per_100g_low,130);
    assert.equal(mappedFood.kcal_per_100g_high,130);
    await evaluate(`{
      window.portionCalls = [];
      const originalFetch = window.fetch;
      window.fetch = async (...args) => {
        const response = await originalFetch(...args);
        const path = new URL(args[0], location.href).pathname;
        if (['/api/detect','/api/ingredient-photo-portion','/api/ingredient-retrieval-portion','/api/estimate-meal'].includes(path)) {
          const {image, ...details} = JSON.parse(args[1].body);
          portionCalls.push({path, details, status:response.status, data:await response.clone().json()});
        }
        return response;
      };
    }`);
    if (await prop('#recognitionProfile','value') !== 'open_food') await choose('#recognitionProfile','open_food');
    if (await prop('#mode','value') !== 'multi') await choose('#mode','multi');
    await upload('#photo', image);
    await until('imageReady && !busy && !detecting && (!detectorReady() || !pendingDetection)', 100000);
    const detector = await evaluate('portionCalls.find(c=>c.path==="/api/detect")?.data?.regions?.length ?? null');
    if (retrieval) {
      const choice = '.ingredient-portion-choice[data-food="'+rice+'"]';
      const riceRow = '.meal-item:has('+choice+')';
      await until('Boolean('+node(riceRow)+')');
      const other = '.meal-item:not(:has('+choice+')) .item-remove';
      while (await evaluate('Boolean('+node(other)+')')) await click(other);
      assert.equal(await evaluate('document.querySelectorAll('+JSON.stringify(riceRow)+').length'),1);
      assert.notEqual(await prop(first+'.item-food','value'),rice);
      assert.equal(await prop(first+'.named-portion','hidden'),true);
      assert.equal(await prop(first+'.item-grams','value'),'');
      assert.equal(await prop(first+'.item-confirmed','checked'),false);
      assert((await prop(choice,'textContent')).includes(mappedFood.name));
      await evaluate(node(choice)+'.scrollIntoView({block:"center"})');
      await capture(join(out,`cooking-choice-${width}.png`));
      await click(choice);
      assert.equal(await prop(first+'.item-food','value'),rice);
      assert.equal(await prop(first+'.ingredient-retrieval-find','hidden'),true);
    } else {
      while (await evaluate('Boolean(document.querySelector(".item-remove"))')) await click('.item-remove');
      await click('#addManualItem');
      assert.equal(await prop(first+'.named-portion','hidden'),true);
      await pick(first,'生大米','ingredient_fdc_169756');
      assert.equal(await prop(first+'.named-portion','hidden'),true);
      await pick(first,mappedFood.name,rice);
    }
    const find = first+'.named-portion-find', use = first+'.named-portion-apply';
    const grams = first+'.item-grams', confirm = first+'.item-confirmed';
    assert.equal(await prop(find,'textContent'),'按已选食材估克数');
    assert.equal(await prop(find,'disabled'),false);
    await click(find);
    await until('!busy && !'+node(use)+'.hidden',95000);
    const original = await evaluate('portionCalls.filter(c=>c.path==="/api/ingredient-photo-portion").at(-1)');
    let response = original;
    if (retrieval) {
      const compare = first+'.ingredient-retrieval-find';
      assert.equal(await prop(compare,'hidden'),false);
      assert.equal(await prop(grams,'value'),'');
      assert.equal(await prop(confirm,'checked'),false);
      await click(compare);
      await until('!busy && !'+node(use)+'.hidden',95000);
      response = await evaluate('portionCalls.filter(c=>c.path==="/api/ingredient-retrieval-portion").at(-1)');
      assert.equal(response.status,200);
      const message = await prop(first+'.named-portion-status','textContent');
      assert(message.includes('首次估计 '+Number(original.data.estimated_g.toFixed(1))+' 克') && message.includes('相似餐盘'), message);
    }
    assert.equal(response.status,200);
    assert.deepEqual(response.details,{class_name:rice});
    assert.equal(response.data.class_name,rice);
    assert.equal(response.data.confirmation_required,true);
    assert(response.data.target_name.length > 0 && response.data.estimated_g > 0);
    const suggestion = Number(response.data.estimated_g.toFixed(1));
    assert.equal(await prop(grams,'value'),'');
    assert.equal(await prop(confirm,'checked'),false);
    assert.equal(await prop('#mealResult','textContent'),'');
    assert((await prop(first+'.named-portion-status','textContent')).includes('整张照片'));
    assert((await prop(first+'.named-portion-status','textContent')).includes(String(suggestion)));
    await evaluate(node(first+'.named-portion')+'.scrollIntoView({block:"center"})');
    await capture(join(out,`preview-${width}.png`));
    await click(use);
    assert.equal(Number(await prop(grams,'value')),suggestion);
    assert.equal(await prop(confirm,'checked'),false);
    assert.equal(await prop(first+'.item-subtotal','textContent'),'');
    await click('#estimateMeal'); await waitIdle();
    assert.equal(await getMeals(),0);
    await click(confirm);
    await click('#addManualItem'); await pick(last,mappedFood.name,rice);
    assert.equal(await prop(first+'.named-portion-find','disabled'),true);
    assert.equal(await prop(last+'.named-portion-find','disabled'),true);
    if (retrieval) {
      assert.equal(await prop(first+'.ingredient-retrieval-find','disabled'),true);
      assert.equal(await prop(last+'.ingredient-retrieval-find','disabled'),true);
      assert.equal(await prop(last+'.named-portion-apply','hidden'),true);
    }
    assert.equal(await prop(first+'.named-portion-apply','hidden'),true);
    await choose(last+'.item-grams','45','input'); await click(last+'.item-confirmed');
    await click('#estimateMeal'); await waitIdle();
    assert.equal(await getMeals(),0);
    assert((await prop('#message','textContent')).includes('合并同菜'));
    await click(last+'.item-remove');
    await click('#estimateMeal'); await waitIdle();
    const meal = await evaluate('portionCalls.filter(c=>c.path==="/api/estimate-meal").at(-1).data');
    const expected = Number((suggestion*130/100).toFixed(2));
    assert.equal(meal.kcal_low,expected);
    assert.equal(meal.kcal_high,expected);
    const sourceLabel = retrieval ? '同食材照片与实称样本估重' : '按已选食材照片估重';
    const sourceMethod = retrieval ? 'ingredient_retrieval' : 'ingredient_photo_model';
    assert((await prop(first+'.item-subtotal','textContent')).includes(sourceLabel));
    const nutritionSource = await prop(first+'.item-sources a','href');
    assert(nutritionSource.startsWith('https://fdc.nal.usda.gov/'));
    await click('#saveMeal'); await until(diary+'.length===1');
    const saved = await evaluate(diary+'[0]');
    assert.equal(saved.items[0].portion_method,sourceMethod);
    assert.equal(saved.items[0].grams,suggestion);
    assert.equal(saved.kcal_low,expected);
    if (!await prop('#mealLog','open')) await click('#mealLog summary');
    assert((await prop('.meal-log-foods li','textContent')).includes(sourceLabel));
    await evaluate(node('.meal-log-foods li')+'.scrollIntoView({block:"center"})');
    await capture(join(out,`diary-${width}.png`));
    await choose(grams,'100','input');
    assert.equal(await prop(confirm,'checked'),false);
    assert.equal(await prop(first+'.item-photo-weight-status','hidden'),true);
    assert.equal(await prop('#mealResult','textContent'),'');
    await click(confirm); await click('#estimateMeal'); await waitIdle();
    await click('#saveMeal'); await until(diary+'.length===2');
    const corrected = await evaluate(diary+'.at(-1).items[0]');
    assert.equal(corrected.portion_method,'entered');
    assert.equal(corrected.kcal_low,130);
    if (retrieval) {
      await click(find); await until('!busy && !'+node(first+'.ingredient-retrieval-find')+'.hidden',95000);
      await click(first+'.ingredient-retrieval-find'); await until('!busy && !'+node(use)+'.hidden',95000);
      await click(use);
      assert.equal(Number(await prop(grams,'value')),suggestion);
      const next = resolve('data/raw/fpb_foodmass_author_val_v1/8555cba6af7fbf60bb14.jpg');
      await upload('#photo',next);
      await until('imageReady && file.name==="8555cba6af7fbf60bb14.jpg" && !busy && !detecting',100000);
      assert.equal(await prop('#mealResult','textContent'),'');
      assert.equal(await evaluate('items.some(i=>i.portionMethod==="ingredient_retrieval" || i.grams || i.confirmed)'),false);
      assert.equal(await evaluate('Boolean(document.querySelector(".named-portion-apply:not([hidden])"))'),false);
    } else {
      await pick(first,'杂粮饭','dfood_015');
      assert.equal(await prop(find,'textContent'),'按本餐照片查同菜份量');
      assert.equal(await prop(use,'hidden'),true);
    }
    await call('Page.reload',{ignoreCache:true});
    await until('typeof info!=="undefined" && info?.ingredient_photo_portion?.ready && !items.length');
    await click('#mealLog summary');
    const reuse = '.meal-log-reuse[data-portions="true"][data-id='+JSON.stringify(saved.id)+']';
    await click(reuse);
    assert.equal(Number(await prop(grams,'value')),suggestion);
    assert.equal(await prop(confirm,'checked'),false);
    assert.equal(await prop('#mealResult','textContent'),'');
    assert((await prop(first+'.item-photo-weight-status','textContent')).includes(retrieval ? '上次同食材照片' : '上次已选食材'));
    await click(confirm); await click('#estimateMeal'); await waitIdle();
    await click('#saveMeal'); await until(diary+'.length===3');
    const reused = await evaluate(diary+'.at(-1).items[0]');
    assert.equal(reused.portion_method,sourceMethod+'_history');
    assert.equal(reused.kcal_low,expected);
    assert.equal(await evaluate('document.documentElement.scrollWidth <= innerWidth'),true);
    assert.deepEqual(browser.errors,[]);
    return {width,height,photo_sha256:imageHash,automatic_candidates:detector,selected_food:rice,model:response.data,
      ...(retrieval ? {initial_model:original.data} : {}),
      adopted_g:suggestion,confirmed_kcal:expected,source_per_100g:130,nutrition_source:nutritionSource,
      diary:saved.items[0].portion_method,corrected_diary:corrected.portion_method,reused_diary:reused.portion_method,
      checks:['explicit selection only',...(retrieval ? ['automatic rice displays the exact USDA cooking option before user selection',
        'old and retrieval grams visible together','a different photo invalidates old suggestion'] : ['unsupported raw rice hidden',
        'DFood retains separate same-dish lookup']),'preview never writes grams','manual confirmation before nutrition',
        'duplicate disables adoption and prevents meal API request','manual correction clears model attribution',
        'unconfirmed reuse records previous model attribution','no horizontal overflow']};
  } catch(error) {
    console.error(width,await evaluate('document.querySelector("#message")?.textContent').catch(String));
    await capture(join(out,`failure-${width}.png`)).catch(()=>{});
    throw error;
  } finally { await browser.close(); }
}

const results = [];
for (const [width,height] of views) {
  results.push(await check(width,height));
  await writeFile(join(out,`verification-${width}.json`),JSON.stringify(results.at(-1),null,2)+'\n');
}
assert.equal(results[0].adopted_g,results[1].adopted_g);
console.log('Verified both viewport sizes with live local models and nutrition.',results[0].adopted_g,'g');
