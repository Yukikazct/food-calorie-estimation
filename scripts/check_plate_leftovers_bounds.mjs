import assert from 'node:assert/strict';
import {mkdir, writeFile} from 'node:fs/promises';
import {join, resolve} from 'node:path';
import {openBrowser} from './browser_client.mjs';

const output = resolve(process.env.FOOD_LEFTOVERS_BOUNDS_OUTPUT || 'runs/portion_workflow_20261123/mixed_plate_leftover_limits');
const browser = await openBrowser(process.env.FOOD_APP_URL || 'http://127.0.0.1:8780/', {width:390, height:844});
const {click, choose, until, evaluate, call, capture} = browser;
const row = i => `#mealItems .meal-item:nth-child(${i})`;
const field = (i,when) => `#plateLeftoversDialog .plate-leftover-row:nth-child(${i}) input[id^="leftover-${when}-"]`;
const input = (selector, value) => choose(selector,value,'input');
const read = (selector,key) => evaluate(`document.querySelector(${JSON.stringify(selector)})[${JSON.stringify(key)}]`);
const checks = [];
async function add(name) {
  await click('#addManualItem');
  await choose('#mealItems .meal-item:last-child .item-food',name);
}
try {
  await mkdir(output,{recursive:true});
  await until("typeof info !== 'undefined' && info?.token");
  await add('pizza'); await add('french_fries');
  await click('#openPlateTotal');
  await input('#plate-total-input','250'); await input('#plate-total-dish-1','180');
  await click('#plateTotalDialog input[type=checkbox]'); await click('.plate-total-preview');
  await until("!document.querySelector('.plate-total-apply').disabled"); await click('.plate-total-apply');
  assert.equal(await read(row(1)+' .item-grams','value'),'180');
  assert.equal(await read(row(2)+' .item-grams','value'),'70');
  await click(row(1)+' .item-confirmed'); await click(row(2)+' .item-confirmed');
  await click('#estimateMeal'); await until("document.querySelector('#mealResult').textContent.startsWith('合计 ')");
  await click('#openPlateLeftovers'); await input(field(1,'before'),'180'); await input(field(1,'after'),'30');
  await click('#plateLeftoversApply');
  assert.equal(await read(row(1)+' .item-grams','value'),'150');
  assert.equal(await read(row(2)+' .item-grams','value'),'');
  assert.equal(await read(row(1)+' .item-confirmed','checked'),false);
  assert.equal(await read(row(2)+' .item-confirmed','checked'),false);
  assert.equal(await read('#plateTotalNotice','hidden'),false);
  assert.equal(await read('#saveMeal','disabled'),true);
  assert.deepEqual(await evaluate("JSON.parse(localStorage.getItem('foodcal_meals_v1') || '[]')"),[]);
  checks.push('250克餐盘已称180克余70克；首道改为180减30后实吃150克，依赖原依据的另一道清空并要求重新核对');

  for (const name of ['sushi','waffles','pizza','french_fries','hamburger','sushi','pizza','waffles','sushi','hamburger']) await add(name);
  assert.equal(await read('#addManualItem','disabled'),true);
  await click('#openPlateLeftovers');
  const list = '#plateLeftoversDialog .plate-leftover-rows';
  assert.equal(await evaluate(`document.querySelector('${list}').children.length`),12);
  await evaluate(`document.querySelector('${field(12,'after')}').focus()`);
  await input(field(12,'before'),'90'); await input(field(12,'after'),'30.20');
  const layout = await evaluate(`(() => {
    const d=document.querySelector('#plateLeftoversDialog'), rows=document.querySelector('${list}'), last=rows.lastElementChild;
    last.scrollIntoView({block:'end'});
    const b=d.getBoundingClientRect(), item=last.querySelector('input').getBoundingClientRect(), action=document.querySelector('#plateLeftoversApply').getBoundingClientRect();
    return {overlay:[b.left,b.top,b.right,b.bottom], row12:[item.top,item.bottom], button:[action.top,action.bottom],
      scroll:rows.scrollTop, height:rows.clientHeight, scrollHeight:rows.scrollHeight, width:d.clientWidth, scrollWidth:d.scrollWidth};
  })()`);
  assert(layout.overlay[0]>=0 && layout.overlay[2]<=390);
  assert(layout.overlay[1]>=0 && layout.overlay[3]<=844);
  assert(layout.row12[0]>=layout.overlay[1] && layout.row12[1]<=layout.overlay[3]);
  assert(layout.button[0]>=layout.overlay[1] && layout.button[1]<=layout.overlay[3]);
  assert(layout.scroll>0 && layout.scrollHeight>layout.height && layout.scrollWidth<=layout.width);
  await capture(join(output,'12-dishes-mobile.png'));
  await call('Emulation.setDeviceMetricsOverride',{width:320,height:568,deviceScaleFactor:1,mobile:false});
  await evaluate("document.querySelector('#plateLeftoversApply').scrollIntoView({block:'center'})");
  assert(await evaluate("(() => {const b=document.querySelector('#plateLeftoversApply').getBoundingClientRect(); return b.top>=0 && b.bottom<=innerHeight && document.documentElement.scrollWidth<=innerWidth+1;})()"));
  await click('#plateLeftoversApply');
  assert.equal(await read(row(12)+' .item-grams','value'),'59.8');
  assert.equal(await read(row(1)+' .item-grams','value'),'150');
  assert.equal(await read(row(2)+' .item-grams','value'),'');
  checks.push('12道菜上限在390px可滚到最后一行与保存控件，320×568亦可采用第12道90减30.20等于59.8克');
  assert.deepEqual(browser.errors,[]);
  await writeFile(join(output,'verification.json'),JSON.stringify({passed:true,checks,layout},null,2)+'\n');
  console.log('Passed 2 mixed-plate dependency and mobile-limit checks');
} finally {await browser.close();}
