import assert from 'node:assert/strict';
import {mkdir,writeFile} from 'node:fs/promises';
import {join,resolve} from 'node:path';
import {openBrowser} from './browser_client.mjs';

const output=resolve(process.env.FOOD_RECIPE_UI_OUTPUT || 'runs/portion_workflow_20261123/recipe_builder');
const browser=await openBrowser(process.env.FOOD_APP_URL || 'http://127.0.0.1:8780/');
const {call,evaluate,until,choose,click}=browser;
const checks=[];
try {
  await mkdir(output,{recursive:true});
  await until("document.readyState==='complete' && typeof info!=='undefined' && info?.token && window.recipeBuilder");
  await call('Runtime.evaluate',{expression:"window.otherRecipe=open(location.href,'concurrent-recipes');Boolean(otherRecipe)",userGesture:true});
  await until("otherRecipe?.document.readyState==='complete' && otherRecipe.document.querySelector('#singleMenu .recipe-builder')");
  await evaluate(`window.useBook=()=>JSON.parse(localStorage.getItem('foodcal_recipes_v1')||'[]');
    window.fillShared=(w)=>{
      const form=w.document.querySelector('#singleMenu .recipe-builder');
      const change=(selector,value,event)=>{const x=w.document.querySelector(selector);x.value=value;x.dispatchEvent(new w.Event(event,{bubbles:true}));};
      change('#mode','single','change');
      form.open=true;
      return {form,change};
    };
    window.mainTest=fillShared(window);window.peerTest=fillShared(otherRecipe);`);
  await until("mainTest.form.querySelector('.recipe-food')?.options.length>1 && peerTest.form.querySelector('.recipe-food')?.options.length>1");
  await evaluate(`for (const [w, x] of [[window,mainTest],[otherRecipe,peerTest]]) {
    const base='#singleMenu .recipe-builder ';
    for(const [field,value,event] of [['.recipe-name','同步份量饭','input'],['.recipe-yield','500','input'],['.recipe-search','dfood_000','input'],
      ['.recipe-food','dfood_000','change'],['.recipe-grams','300','input']]) x.change(base+field,value,event);
  }
  window.recipeLockReady=false;window.recipeLock=navigator.locks.request('foodcal_recipes_v1',async()=>{recipeLockReady=true;
    await new Promise(resolve=>window.releaseRecipeLock=resolve);});void 0;`);
  await until('recipeLockReady');
  await evaluate("mainTest.form.querySelector('.recipe-use').click();peerTest.form.querySelector('.recipe-use').click()");
  await until("(async()=>(await navigator.locks.query()).pending.filter(x=>x.name==='foodcal_recipes_v1').length===2)()");
  assert.equal(await evaluate('useBook().length'),0);
  await evaluate('releaseRecipeLock();');
  await until("useBook().length===1 && document.querySelector('#food').value.startsWith('recipe_') && otherRecipe.document.querySelector('#food').value.startsWith('recipe_')");
  const id=await evaluate("document.querySelector('#food').value");
  assert.equal(await evaluate("otherRecipe.document.querySelector('#food').value"),id);
  checks.push('two_real_tabs_validated_same_recipe_concurrently_same_stored_id_and_single_library_entry');

  await choose('#grams','71','input');
  await choose('#singleMenu .recipe-name','不同产量','input');
  await evaluate(`window.originalSet=Storage.prototype.setItem;Storage.prototype.setItem=function(key,value){
    if(key==='foodcal_recipes_v1')throw new DOMException('Cannot store','QuotaExceededError');return originalSet.call(this,key,value)};`);
  await click('#singleMenu .recipe-use');
  await until("document.querySelector('#singleMenu .recipe-status').textContent.includes('无法保存') || document.querySelector('#singleMenu .recipe-status').textContent.includes('存储')");
  assert.equal(await evaluate('useBook().length'),1);
  assert.equal(await evaluate("document.querySelector('#food').value"),id);
  assert.equal(await evaluate("document.querySelector('#grams').value"),'71');
  assert.equal(await evaluate("document.querySelector('#singleMenu .recipe-name').value"),'不同产量');
  await evaluate('Storage.prototype.setItem=originalSet');
  await click('#singleMenu .recipe-use');await until('useBook().length===2 && !busy');
  assert.notEqual(await evaluate("document.querySelector('#food').value"),id);
  checks.push('quota_failure_preserves_existing_active_food_grams_and_draft_retry_writes_exactly_once');

  await evaluate(`window.actualBook=useBook();window.fullBook=Array.from({length:100},(_,i)=>({
    id:'recipe_'+i.toString(16).padStart(32,'0'),
    recipe:{name:'测试配方 '+i,yield_grams:500,ingredients:[{class_name:'dfood_000',grams:300}]}}));
    localStorage.setItem('foodcal_recipes_v1',JSON.stringify(fullBook));`);
  await choose('#singleMenu .recipe-name','新加入的第一百零一道配方','input');
  await click('#singleMenu .recipe-use');
  await until('useBook().length===101 && !busy');
  assert.deepEqual(await evaluate('useBook().slice(0,100)'),await evaluate('fullBook'));
  await evaluate("localStorage.setItem('foodcal_recipes_v1',JSON.stringify(actualBook));otherRecipe.close();");
  assert.deepEqual(browser.errors,[]);
  checks.push('hundred_existing_recipes_are_preserved_when_adding_the_101st');
  await writeFile(join(output,'book_concurrency.json'),JSON.stringify({checks,shared_recipe_id:id,simultaneous_actual_tabs:2,
    checked_storage_failure:'QuotaExceededError',previous_entries_preserved:100},null,2)+'\n');
  console.log('Passed',checks.length,'recipe book concurrency and storage cases');
} finally {await browser.close();}
