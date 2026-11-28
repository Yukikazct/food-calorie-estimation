import assert from 'node:assert/strict';
import {mkdir,readFile,writeFile} from 'node:fs/promises';
import {join,resolve} from 'node:path';
import {openBrowser} from './browser_client.mjs';

const base = process.env.FOOD_APP_URL || 'http://127.0.0.1:8801/';
const desktop = process.env.FOOD_DFOOD_DESKTOP === '1';
const viewport = desktop ? [1440,900] : [390,844];
const variant = desktop ? 'desktop' : 'mobile';
const output = resolve(process.argv[2] || 'runs/dfood_presence_question_web_v1/'+variant);
await mkdir(output,{recursive:true});
const answers = JSON.parse(await readFile('runs/dfood_one_presence_question_v1/development_answers.json','utf8'));
const energyMenu = JSON.parse(await readFile('data/processed/chinese_portions_v2/menu.json','utf8'));
const positive = answers.find(a=>a.positive);
const negative = answers.find(a=>!a.positive);
const recipes = new Map(energyMenu.map(r=>[r.id,r]));
const photos = 'data/raw/dfood_tj_v3/portion_food_v1/photos/';
const browser = await openBrowser(base,{width:viewport[0],height:viewport[1]});
const {choose,click,until,evaluate,upload} = browser;
const element = sel => 'document.querySelector('+JSON.stringify(sel)+')';
const text = sel => evaluate(element(sel)+'.textContent');
const hidden = sel => evaluate(element(sel)+'.hidden');
const requestCount = () => evaluate("performance.getEntriesByType('resource').filter(r=>r.name.endsWith('/api/preview-plate-dishes')).length");
async function clickVisible(selector) {
  const target = element(selector);
  const {x,y,visible} = await evaluate(`(() => {
    const button = ${target};
    button.scrollIntoView({block:'center', behavior:'instant'});
    const rect = button.getBoundingClientRect();
    const x = rect.left + rect.width / 2, y = rect.top + rect.height / 2;
    return {x,y,visible:button.contains(document.elementFromPoint(x,y))};
  })()`);
  assert(visible, selector+' should be reachable by pointer');
  await browser.call('Input.dispatchMouseEvent',{type:'mousePressed',x,y,button:'left',clickCount:1});
  await browser.call('Input.dispatchMouseEvent',{type:'mouseReleased',x,y,button:'left',clickCount:1});
}
async function loadPhoto(r) {
  await upload('#photo',resolve(photos+r.photo+'.png'));
  await until('file?.name==='+JSON.stringify(r.photo+'.png')+' && imageReady && !busy && !'+element('#previewPlateDishes')+'.disabled',100000);
  assert(await hidden('#regionBagReview'));
  assert(await hidden('#regionBagEvidence'));
  assert.equal(await text('#regionBagQuestion'),'');
  assert.equal(await text('#regionBagAnswer'),'');
  assert.equal(await text('#mealResult'),'');
}
async function ask(r) {
  const before = await requestCount();
  await clickVisible('#previewPlateDishes');
  await until('!busy && !'+element('#regionBagReview')+'.hidden',100000);
  assert.equal(await hidden('#regionBagEvidence'),false);
  assert.equal(await requestCount(),before+1);
  assert(await hidden('#regionBagPrompt'));
  assert.equal(await text('#regionBagAnswer'),'');
  await clickVisible('#regionBagAsk');
  assert(!await hidden('#regionBagPrompt'));
  assert.equal(await text('#regionBagQuestion'),'盘中还有「'+recipes.get(r.food).name+'」吗？');
  assert(!/克|千卡/.test(await text('#regionBagPrompt')));
  assert.equal(await evaluate('items.length'),0);
  assert.equal(await text('#mealResult'),'');
  return before+1;
}
try {
  await until("typeof info!=='undefined' && info?.region_bag_preview?.presence_review && !busy");
  await choose('#mode','single');
  await choose('#recognitionProfile','chinese');
  assert.equal(await evaluate(element('#photoResults')+'.hidden'),true);
  assert.match(await text('#regionBagValidation'),/16 次有，53 次没有/);
  await loadPhoto(positive);
  assert.equal(await requestCount(),0);
  let calls = await ask(positive);
  await click('#regionBagSkip');
  assert.match(await text('#regionBagAnswer'),/跳过/);
  assert.equal(await evaluate('items.length'),0);
  assert.equal(await text('#mealResult'),'');
  assert.equal(await requestCount(),calls);
  await loadPhoto(negative);
  calls = await ask(negative);
  await click('#regionBagNo');
  assert.match(await text('#regionBagAnswer'),/排除/);
  assert.equal(await evaluate('items.length'),0);
  assert.equal(await text('#mealResult'),'');
  assert.equal(await requestCount(),calls);
  await evaluate(element('#regionBagReview')+'.scrollIntoView({block:"center"})');
  await browser.capture(join(output,'negative-'+variant+'.png'));
  await loadPhoto(positive);
  calls = await ask(positive);
  await evaluate(element('#regionBagReview')+'.scrollIntoView({block:"center"})');
  await browser.capture(join(output,'question-'+variant+'.png'));
  await click('#regionBagYes');
  assert.equal(await evaluate('items.length'),0);
  assert.equal(await text('#mealResult'),'');
  assert.equal(await requestCount(),calls);
  const estimate = await text('#regionBagAnswer');
  assert(estimate.includes('参考 '+positive.suggested_g+' 克'));
  assert(estimate.includes('九份实称范围'));
  assert(!estimate.includes('千卡'));
  await evaluate(element('#regionBagReview')+'.scrollIntoView({block:"center"})');
  await browser.capture(join(output,'positive-reference-'+variant+'.png'));
  await click('#regionBagAnswer .plate-add');
  await until('items.length===1 && document.querySelector(".item-grams")');
  assert.equal(await evaluate(element('.item-grams')+'.value'),String(positive.suggested_g));
  assert.equal(await evaluate(element('.item-confirmed')+'.checked'),false);
  await click('#estimateMeal');
  await until('!busy');
  assert.equal(await text('#mealResult'),'');
  const changed = 100;
  await choose('.item-grams',String(changed),'input');
  await click('.item-confirmed');
  await click('#estimateMeal');
  await until('!busy && '+element('#mealResult')+'.textContent.includes("合计")');
  const displayed = await text('#mealResult');
  assert(Math.abs(Number(displayed.match(/[0-9.]+/)[0])-changed*recipes.get(positive.food).kcal_per_100g/100)<.051);
  await evaluate(element('#mealResult')+'.scrollIntoView({block:"center"})');
  await browser.capture(join(output,'confirmed-'+variant+'.png'));
  const callsBeforeManual = await requestCount();
  await click('#regionBagMissing');
  assert.equal(await evaluate('items.length'),2);
  assert.equal(await evaluate(element('.meal-item:last-child .item-confirmed')+'.checked'),false);
  assert.equal(await requestCount(),callsBeforeManual);
  await choose('#mode','single');
  await loadPhoto(negative);
  assert.equal(await evaluate('items.length'),0);
  assert(await evaluate('document.documentElement.scrollWidth<=innerWidth'));
  assert.deepEqual(browser.errors,[]);
  const report = {viewport,positive,negative,displayed_after_explicit_100g_confirmation:displayed,
    photo_actions_pointer_reachable:true,
    questions_only_after_user_click:true,negative_and_skipped_added_nothing:true,yes_only_reveals_reference:true,
    no_repeated_model_request_on_question_answer:true,unconfirmed_energy_blocked:true,manual_add_available:true,
    photo_change_resets_answer_menu_and_energy:true,no_horizontal_overflow:true};
  await writeFile(join(output,'verification.json'),JSON.stringify(report,null,2)+'\n');
  console.log(report);
} finally {
  await browser.close();
}
