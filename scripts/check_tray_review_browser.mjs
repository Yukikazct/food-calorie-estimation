// Real local upload, user-entered corrections, sourced totals and annotation round-trip.
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {mkdir, readdir, readFile, writeFile} from 'node:fs/promises';
import {join, resolve} from 'node:path';
import {openBrowser, pause} from './browser_client.mjs';

const output = resolve(process.env.FOOD_REVIEW_OUTPUT || 'runs/setup/tray_review_browser_v1');
await mkdir(output, {recursive: true});
const browser = await openBrowser(process.env.FOOD_APP_URL || 'http://127.0.0.1:8780/', {width: 1200, height: 900, downloadPath: output});
const {evaluate, until, click, choose} = browser;
try {
  await until("document.querySelector('#recognitionProfile')?.value === 'open_food'");
  assert(await evaluate("document.querySelector('#placeholder img').naturalWidth > 0 && getComputedStyle(document.querySelector('.grid')).display === 'grid'"));
  await browser.capture(join(output, 'desktop.png'));
  await browser.call('Emulation.setDeviceMetricsOverride', {width: 390, height: 844, deviceScaleFactor: 1, mobile: true});
  assert(await evaluate("document.documentElement.scrollWidth <= 390 && document.querySelector('#photoPanel').getBoundingClientRect().bottom <= document.querySelector('#portionPanel').getBoundingClientRect().top"));
  await browser.capture(join(output, 'mobile.png'));
  await click('#useExample');
  await until("document.querySelector('.item-food') && !document.querySelector('#photo').disabled", 90000);
  assert(await evaluate("document.querySelector('#placeholder').hidden && document.querySelector('#photo').files[0].name === '麻婆豆腐示例.jpg'"));
  await click('.name-editor summary');
  const originalName = await evaluate("document.querySelector('.item-food').value");
  await choose('.custom-name', '   ', 'input'); await click('.save-name');
  assert.equal(await evaluate("document.querySelector('.item-food').value"), originalName);
  assert((await evaluate("document.querySelector('.name-editor [role=status]').textContent")).includes('80'));
  await choose('.custom-name', ' 自家豆腐 ', 'input'); await click('.save-name');
  const id = 'open_food_' + createHash('sha256').update('自家豆腐').digest('hex').slice(0, 20);
  await until("document.querySelector('.item-food').value === '" + id + "'");
  assert(await evaluate("!document.querySelector('.item-nutrition-pending').hidden && !document.querySelector('.item-confirmed').checked"));
  await click('#annotationForm summary'); await click('#exportAnnotation');
  await until("document.querySelector('#annotationStatus').textContent.includes('导出草稿')");
  let file;
  for (let i = 0; i < 50 && !file; i++) {
    file = (await readdir(output)).find(name => /^food-review-.*\.json$/.test(name));
    if (!file) await pause(100);
  }
  assert(file);
  const doc = JSON.parse(await readFile(join(output, file), 'utf8'));
  assert.equal(doc.portions[0].class_name, id);
  assert.equal(doc.open_food_catalog.find(row => row.id === id).nutrition_ready, false);
  assert.notEqual(doc.regions[0].original.detected_class, id);
  await browser.upload('#annotationFile',join(output, file));
  await until("document.querySelector('#annotationStatus').textContent.includes('恢复记录') && !document.querySelector('#photo').disabled");
  assert.equal(await evaluate("document.querySelector('.item-food').value"), id);
  await choose('.item-food', 'pizza'); await choose('.item-grams', '100', 'input');
  await click('.item-confirmed'); await click('#estimateMeal');
  await until("document.querySelector('#mealResult').textContent.includes('千卡')");
  assert(await evaluate("document.querySelector('.item-sources a').href.startsWith('https://')"));
  await browser.upload('#photo', resolve('data/raw/chinese_public_examples_v1/kung_pao_chicken.jpg'));
  await until("document.querySelectorAll('.meal-item').length >= 2 && !document.querySelector('#photo').disabled", 90000);
  const first = '.meal-item:nth-child(1)', second = '.meal-item:nth-child(2)';
  await choose(second+' .item-food', 'fried_rice'); await choose(second+' .item-grams', '120', 'input');
  await click(second+' .item-confirmed'); await click('#estimateMeal');
  await until("document.querySelector('#mealResult').textContent.includes('部分合计')");
  const partial = await evaluate("document.querySelector('#mealResult').textContent");
  const firstSuggestion = await evaluate("document.querySelector('.item-food').value");
  await evaluate(`window.__originalFetch=window.fetch;
    window.fetch=(u,o)=>u!=='/api/predict'?window.__originalFetch(u,o):Promise.resolve(new Response(JSON.stringify(
      {profile:'open_food',catalog:[],regions:[{id:JSON.parse(o.body).regions[0].id,predictions:[],uncertain_names:[]}]})))`);
  await click(first+' .item-recheck');
  await until("document.querySelector('#message').textContent.includes('区域候选已更新') && !document.querySelector('#photo').disabled");
  assert.equal(await evaluate("document.querySelector('#mealResult').textContent"), partial);
  assert.equal(await evaluate("document.querySelector('.item-food').value"), firstSuggestion);
  assert(await evaluate("document.querySelector('.item-review').textContent.includes('圈内主要候选')"));
  await evaluate("window.fetch=window.__originalFetch");
  await click(first+' .name-editor summary'); await choose(first+' .custom-name', '人工核对的家常菜', 'input');
  await click(first+' .save-name');
  await until("document.querySelector('.meal-item .item-heading').textContent.includes('人工核对的家常菜')");
  await choose(first+' .item-grams', '63', 'input');
  await click('#estimateMeal');
  await until("document.querySelector('#mealResult').textContent.includes('千卡')");
  const snapshot = () => evaluate(`({total:document.querySelector('#mealResult').textContent,
    items:[...document.querySelectorAll('.meal-item')].map(r=>[r.dataset.id,r.querySelector('.item-food').value,
      r.querySelector('.item-grams').value,r.querySelector('.item-confirmed').checked,r.querySelector('.item-subtotal').textContent,
      r.querySelector('.item-mass-estimate').textContent])})`);
  const before = await snapshot();
  const untouched = await evaluate("document.querySelectorAll('.meal-item')[1].querySelector('.item-predictions').innerHTML");
  await evaluate(`window.__cropRequests=[];window.__originalFetch=window.fetch;
    window.fetch=(u,o)=>{if(u==='/api/predict') window.__cropRequests.push(JSON.parse(o.body).regions.map(r=>r.id));return window.__originalFetch(u,o)}`);
  await click(first+' .item-recheck');
  await until("document.querySelector('#message').textContent.includes('区域候选已更新') && !document.querySelector('#photo').disabled", 90000);
  assert.deepEqual(await snapshot(), before);
  assert.deepEqual(await evaluate("window.__cropRequests.at(-1)"), [before.items[0][0]]);
  assert.equal(await evaluate("document.querySelectorAll('.meal-item')[1].querySelector('.item-predictions').innerHTML"), untouched);
  await click('#recognizeRegions');
  await until("document.querySelector('#message').textContent.includes('区域候选已更新') && !document.querySelector('#photo').disabled", 90000);
  assert.deepEqual(await snapshot(), before);
  assert.equal((await evaluate("window.__cropRequests.at(-1)")).length, before.items.length);
  // Explicitly injected incomplete reply checks all-or-nothing updates.
  await evaluate(`window.fetch=(u,o)=>u==='/api/predict'?Promise.resolve(new Response(JSON.stringify({profile:'open_food',catalog:[],regions:[]}))):window.__originalFetch(u,o)`);
  await click(first+' .item-recheck');
  await until("document.querySelector('#message').textContent.includes('不完整') && !document.querySelector('#photo').disabled");
  assert.deepEqual(await snapshot(),before);
  // Inject just the crop reply on the already confirmed second food of the real tray.
  const alternative = '清炒藕片';
  const alternativeId = 'open_food_' + createHash('sha256').update(alternative).digest('hex').slice(0, 20);
  await evaluate(`window.fetch=(u,o)=>{
    if(u!=='/api/predict')return window.__originalFetch(u,o);
    const [{id}]=JSON.parse(o.body).regions;
    return Promise.resolve(new Response(JSON.stringify({profile:'open_food',catalog:[],
      regions:[{id,predictions:[],uncertain_names:[${JSON.stringify(alternative)}]}]})));
  }`);
  await click(second+' .item-recheck');
  const positionReview = second+' .region-position-review';
  await until(`!document.querySelector(${JSON.stringify(positionReview)}).hidden && !document.querySelector('#photo').disabled`);
  assert.deepEqual(await snapshot(), before);
  assert.equal(await evaluate(`document.querySelector('${second} .item-predictions').children.length`), 0);
  assert.equal(await evaluate(`[...document.querySelector('${second} .item-food').options].some(o=>o.value==='${alternativeId}')`), false);
  await click(positionReview+' summary'); await click(positionReview+' button');
  assert(await evaluate(`document.querySelector('${second} .name-editor').open &&
    document.activeElement===document.querySelector('${second} .custom-name') && document.activeElement.value===${JSON.stringify(alternative)}`));
  assert.deepEqual(await snapshot(), before);
  await click(second+' .save-name');
  await until(`document.querySelector('${second} .item-food').value==='${alternativeId}'`);
  assert.equal(await evaluate(`document.querySelector('${second} .item-grams').value`), '120');
  assert(await evaluate(`!document.querySelector('${second} .item-confirmed').checked &&
    !document.querySelector('${second} .item-nutrition-pending').hidden && !document.querySelector('#mealResult').textContent`));
  assert.deepEqual((await snapshot()).items[0].slice(0, 4), before.items[0].slice(0, 4));
  await click('#exportAnnotation');
  await until("document.querySelector('#annotationStatus').textContent.includes('导出草稿') && !document.querySelector('#photo').disabled");
  const trayHash = createHash('sha256').update(await readFile('data/raw/chinese_public_examples_v1/kung_pao_chicken.jpg')).digest('hex');
  const savedTray = 'food-review-' + trayHash.slice(0, 12) + '.json';
  for (let i=0; i<50 && !(await readdir(output)).includes(savedTray); i++) await pause(100);
  const record = JSON.parse(await readFile(join(output, savedTray), 'utf8'));
  const savedRegion = record.regions.find(r => r.id===before.items[1][0]);
  assert(savedRegion.original.predictions.length);
  assert.deepEqual(savedRegion.crop_review, {polygon: savedRegion.polygon, predictions: [], uncertain_names: [alternative]});
  await browser.upload('#annotationFile',join(output, savedTray));
  await until("document.querySelector('#annotationStatus').textContent.includes('恢复记录') && !document.querySelector('#photo').disabled");
  assert.equal(await evaluate(`document.querySelector('${positionReview} button').textContent`), alternative);
  assert.equal(await evaluate(`document.querySelector('${second} .item-predictions').children.length`), 0);
  assert.equal(await evaluate(`document.querySelector('${second} .item-food').value`), alternativeId);
  savedRegion.polygon = [[.15,.15],[.35,.15],[.35,.35],[.15,.35]];
  const editedTray = join(output, 'edited-review-geometry-fixture.json');
  await writeFile(editedTray, JSON.stringify(record));
  await browser.upload('#annotationFile', editedTray);
  await until(`document.querySelector('${positionReview}').hidden && !document.querySelector('#photo').disabled`);
  assert.equal(await evaluate(`document.querySelector('${second} .item-predictions').children.length`), 0);
  assert.equal(await evaluate(`document.querySelector('${second} .item-food').value`), alternativeId);
  assert.deepEqual(browser.errors, []);
  await writeFile(join(output, 'verification.json'), JSON.stringify({desktop:true, mobile:true, local_example:true,
    invalid_name_preserves_state:true, free_name_saved_with_original_prediction:true, annotation_roundtrip:true, manual_sourced_estimate:true, single_region_real_recheck_preserves_edits:true,
    bulk_real_recheck_preserves_totals:true, unconfirmed_disagreement_preserves_partial_total:true,
    injected_incomplete_reply_preserves_state:true,
    injected_partial_candidate_preserves_confirmation_until_saved:true, saved_crop_review_roundtrip:true,
    edited_geometry_discards_stale_suggestions:true}, null, 2), {flag:'wx'});
} finally { await browser.close(); }
