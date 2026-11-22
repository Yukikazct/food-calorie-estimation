// Actual Chrome checks: automatic multi-food detection, manual corrections,
// item confirmation, totals and stale UI. One illustrative validation image;
// this workflow check does not establish multi-food detection accuracy.
import {spawn} from 'node:child_process';
import {mkdtemp, mkdir, readFile, writeFile, rm} from 'node:fs/promises';
import {tmpdir} from 'node:os';
import {join, resolve} from 'node:path';
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';

const url = process.env.FOOD_APP_URL || 'http://127.0.0.1:8780/';
const output = resolve(process.env.FOOD_OVERLAP_BROWSER_OUTPUT || 'runs/setup/browser_auto_overlap');
const evidencePath = resolve(process.env.FOOD_OVERLAP_EVIDENCE || 'runs/overlap_validation/verification.json');
const experiment = JSON.parse(await readFile(evidencePath, 'utf8'));
const realExample = experiment.real_example;
const imagePath = resolve('data/processed/food101_10', realExample.source.image_path);
const nutrition = JSON.parse(await readFile('data/nutrition.json', 'utf8'));
assert.equal(createHash('sha256').update(await readFile(imagePath)).digest('hex'), realExample.source.sha256);
assert.equal(realExample.source.split, 'val', 'Use the recorded validation example, not a test selection');
const profile = await mkdtemp(join(tmpdir(), 'food-overlap-browser-'));
const pause = ms => new Promise(resolve => setTimeout(resolve, ms));
const chrome = spawn(process.env.CHROME_BIN || '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome', [
  '--headless=new', '--remote-debugging-port=0', '--no-first-run', '--no-default-browser-check',
  `--user-data-dir=${profile}`, '--window-size=1200,1000', 'about:blank'
], {stdio: 'ignore'});
let socket, captureFailure = async () => {}, failureState = async () => ({});
const detectionRequests = [];
try {
  let port;
  for (let attempt = 0; attempt < 100; attempt++) {
    try {port = (await readFile(join(profile, 'DevToolsActivePort'), 'utf8')).split('\n')[0]; break;}
    catch {await pause(100);}
  }
  assert(port, 'Chrome did not start');
  const pages = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json();
  socket = new WebSocket(pages.find(page => page.type === 'page').webSocketDebuggerUrl);
  await new Promise((resolve, reject) => {socket.onopen = resolve; socket.onerror = reject;});
  const waiting = new Map(); let nextId = 0; const errors = [];
  socket.onmessage = event => {
    const value = JSON.parse(event.data);
    if (value.method === 'Runtime.exceptionThrown') errors.push(value.params.exceptionDetails);
    if (value.method === 'Network.requestWillBeSent' && new URL(value.params.request.url).pathname === '/api/detect') {
      detectionRequests.push({id: value.params.requestId, method: value.params.request.method,
        timestamp: value.params.timestamp});
    }
    if (value.method === 'Network.responseReceived') {
      const request = detectionRequests.find(request => request.id === value.params.requestId);
      if (request) {request.status = value.params.response.status; request.response_timestamp = value.params.timestamp;}
    }
    if (!waiting.has(value.id)) return;
    const {resolve, reject, timer} = waiting.get(value.id); waiting.delete(value.id); clearTimeout(timer);
    value.error ? reject(Error(JSON.stringify(value.error))) : resolve(value.result);
  };
  const call = (method, params = {}) => new Promise((resolve, reject) => {
    const id = ++nextId;
    const timer = setTimeout(() => {waiting.delete(id); reject(Error(`CDP timeout: ${method}`));}, 20000);
    waiting.set(id, {resolve, reject, timer}); socket.send(JSON.stringify({id, method, params}));
  });
  const evaluate = async expression => {
    const value = await call('Runtime.evaluate', {expression, awaitPromise: true, returnByValue: true});
    if (value.exceptionDetails) throw Error(JSON.stringify(value.exceptionDetails));
    return value.result.value;
  };
  const until = async (expression, timeoutMs = 15000) => {
    const deadline = Date.now() + timeoutMs;
    while (Date.now() < deadline) {
      const value = await evaluate(expression); if (value) return value; await pause(100);
    }
    throw Error(`Timed out: ${expression}`);
  };
  const click = selector => evaluate(`document.querySelector(${JSON.stringify(selector)}).click()`);
  const choose = (selector, value, event = 'change') => evaluate(`{
    const control=document.querySelector(${JSON.stringify(selector)});
    control.value=${JSON.stringify(value)};
    control.dispatchEvent(new Event(${JSON.stringify(event)},{bubbles:true}));
  }`);
  const capture = async name => {
    const screenshot = await call('Page.captureScreenshot', {format: 'png', captureBeyondViewport: true});
    await writeFile(join(output, name), Buffer.from(screenshot.data, 'base64'));
  };
  captureFailure = () => capture('failure.png');
  failureState = () => evaluate("({message:document.querySelector('#message')?.textContent,progress:document.querySelector('#detectionProgress')?.textContent,draftError:document.querySelector('#draftError')?.textContent,items:[...document.querySelectorAll('.meal-item')].map(row=>row.textContent)})");
  const upload = async () => {
    const document = await call('DOM.getDocument');
    const input = await call('DOM.querySelector', {nodeId: document.root.nodeId, selector: '#photo'});
    await call('DOM.setFileInputFiles', {nodeId: input.nodeId, files: [imagePath]});
    await until("document.querySelector('#preview').complete && !document.querySelector('#imageStage').hidden");
  };
  const drawRegion = async polygon => {
    await evaluate("document.querySelector('#regionCanvas').scrollIntoView({block:'center'})");
    const rect = await evaluate("(()=>{const r=document.querySelector('#regionCanvas').getBoundingClientRect();return {x:r.x,y:r.y,width:r.width,height:r.height};})()");
    for (const [x, y] of polygon) {
      const coords = {x: rect.x + x * rect.width, y: rect.y + y * rect.height, button: 'left', clickCount: 1};
      await call('Input.dispatchMouseEvent', {type: 'mousePressed', ...coords});
      await call('Input.dispatchMouseEvent', {type: 'mouseReleased', ...coords});
    }
    if (await evaluate("document.querySelector('#finishRegion').disabled")) {
      await capture('polygon_failure.png');
      throw Error(JSON.stringify({rect, state: await evaluate("({draft:document.querySelector('#draftStatus').textContent,message:document.querySelector('#message').textContent,polygons:document.querySelector('#regionCanvas').innerHTML})")}));
    }
    await click('#finishRegion');
  };
  const fillItem = async (index, name, grams, confirm = true) => {
    const selector = `.meal-item:nth-child(${index + 1})`;
    await choose(selector + ' .item-food', name);
    await choose(selector + ' .item-grams', String(grams), 'input');
    if (confirm) await click(selector + ' .item-confirmed');
  };
  await mkdir(output, {recursive: true});
  await call('Runtime.enable'); await call('Page.enable'); await call('Network.enable');
  await call('Emulation.setDeviceMetricsOverride', {width: 1200, height: 1000, deviceScaleFactor: 1, mobile: false});
  await call('Page.navigate', {url});
  await until("document.querySelector('#profileStatus') && !document.querySelector('#profileStatus').textContent.includes('正在检查')");
  await choose('#recognitionProfile', 'food101');
  await until("document.querySelector('#food')?.options.length === 11");
  assert((await evaluate("document.querySelector('#status').textContent")).includes('模型已就绪'));
  assert.equal(await evaluate("document.querySelector('#mode').value"), 'multi', 'Multi-food detection must be the default');
  const readiness = await evaluate("fetch('/api/info').then(response=>response.json()).then(({token,...publicInfo})=>publicInfo)");
  assert(readiness.detector_ready, 'Install and load the real automatic detector before this acceptance check');

  // Fully hidden food can be entered manually; nothing is auto-confirmed.
  await click('#addManualItem');
  await fillItem(0, 'pizza', 100, false);
  await click('#estimateMeal');
  const confirmationError = await until("document.querySelector('#message').textContent.includes('勾选确认') && document.querySelector('#message').textContent");
  assert.equal(await evaluate("document.querySelector('#mealResult').textContent"), '');
  await click('.item-confirmed'); await click('#estimateMeal');
  const manualResult = await until("document.querySelector('#mealResult').textContent");
  assert(manualResult.includes('千卡'));

  // New image clears the previous list and all total/source evidence.
  await upload();
  assert.equal(await evaluate("document.querySelector('#mealResult').textContent"), '');
  assert.equal(await evaluate("document.querySelectorAll('.item-sources a').length"), 0);

  // No recognition button or manual polygon: uploading alone calls the real detector.
  await until("!document.querySelector('#photo').disabled && document.querySelector('#detectionProgress').textContent.includes('自动找到')", 120000);
  assert.equal(detectionRequests.length, 1, 'Exactly one automatic request must follow this upload');
  assert.equal(detectionRequests[0].method, 'POST');
  assert.equal(detectionRequests[0].status, 200);
  const responseBody = await call('Network.getResponseBody', {requestId: detectionRequests[0].id});
  const automaticResponse = JSON.parse(responseBody.base64Encoded ? Buffer.from(responseBody.body, 'base64').toString() : responseBody.body);
  const automaticItems = await evaluate("[...document.querySelectorAll('.meal-item')].map(row=>({id:row.dataset.id,heading:row.querySelector('h3').textContent,detection:row.querySelector('.item-detection-note')?.textContent,selected:row.querySelector('.item-food').value,grams:row.querySelector('.item-grams').value,confirmed:row.querySelector('.item-confirmed').checked,confirmation_disabled:row.querySelector('.item-confirmed').disabled,review:row.querySelector('.item-review').textContent,candidates:[...row.querySelectorAll('.item-predictions li')].map(item=>item.textContent)}))");
  assert.equal(automaticItems.length, automaticResponse.regions.length);
  assert(automaticItems.length > 0 && automaticItems.length <= 12);
  // Expectations apply only to this recorded waffle/ice-cream illustration.
  for (const className of realExample.protocol.labels) {
    assert(automaticResponse.regions.some(region => region.detected_class === className), `Recorded example should expose ${className}`);
  }
  assert(automaticItems.every(item => item.heading.includes('自动找到') && item.grams === '' && !item.confirmed));
  for (const [index, item] of automaticItems.entries()) {
    const region = automaticResponse.regions[index];
    const disagreement = region.needs_review || region.detected_class !== region.predictions[0].class_name;
    assert.equal(item.selected, disagreement ? '' : region.suggested_class);
    assert.equal(item.confirmation_disabled, Boolean(disagreement));
    if (disagreement) assert(item.review.includes('需复核'));
  }
  const automaticPolygons = await evaluate("[...document.querySelectorAll('#regionCanvas polygon')].map(polygon=>polygon.getAttribute('points'))");
  assert.equal(automaticPolygons.length, automaticItems.length);
  assert(automaticPolygons.every(points => points.trim().split(/\s+/).length === 4));
  const automaticWarning = await evaluate("document.querySelector('#regionWarnings').textContent");
  await evaluate('window.scrollTo(0,0)'); await capture('automatic_desktop.png');

  // Merely asking to rerun does not discard entered mass or start another request.
  await choose('.meal-item:nth-child(1) .item-grams', '50', 'input');
  await click('#detectFoods');
  assert.equal(await evaluate("document.querySelector('#redetectConfirm').hidden"), false);
  assert.equal(detectionRequests.length, 1);
  await click('#cancelRedetect');
  assert.equal(await evaluate("document.querySelector('.item-grams').value"), '50');
  assert.equal(await evaluate("document.querySelectorAll('.meal-item').length"), automaticItems.length);
  assert.equal(detectionRequests.length, 1);

  // Clear the automatic suggestions before independently exercising manual corrections.
  while (await evaluate("document.querySelectorAll('.meal-item').length")) await click('.item-remove');
  await drawRegion([[.1,.1],[.7,.7],[.1,.7],[.7,.1]]);
  const selfIntersectionError = await evaluate("document.querySelector('#draftError').textContent");
  assert(selfIntersectionError.includes('交叉'));
  assert.equal(await evaluate("document.querySelectorAll('.meal-item').length"), 0);
  await click('#clearDraft');

  // Same-food overlapping regions warn before any classifier request or calorie estimate.
  const duplicatePolygon = [[.1,.1],[.7,.1],[.7,.7],[.1,.7]];
  await drawRegion(duplicatePolygon); await drawRegion(duplicatePolygon);
  await choose('.meal-item:nth-child(1) .item-food', 'waffles');
  await choose('.meal-item:nth-child(2) .item-food', 'waffles');
  const duplicateWarning = await evaluate("document.querySelector('#regionWarnings').textContent");
  assert(duplicateWarning.includes('重叠') && duplicateWarning.includes('只计一次'));
  assert.equal(await evaluate("document.querySelector('#regionWarnings').hidden"), false);
  assert.equal(await evaluate("document.querySelectorAll('.item-predictions li').length"), 0);
  assert.equal(await evaluate("document.querySelector('#mealResult').textContent"), '');
  while (await evaluate("document.querySelectorAll('.meal-item').length")) await click('.item-remove');
  assert.equal(detectionRequests.length, 1, 'Removing regions must not restart automatic detection');

  for (const region of realExample.protocol.regions) await drawRegion(region.polygon);
  assert.equal(await evaluate("document.querySelectorAll('.meal-item').length"), 2);
  await click('#recognizeRegions');
  await until("document.querySelectorAll('.item-predictions li').length === 6 && !document.querySelector('#recognizeRegions').disabled");
  const predictions = await evaluate("[...document.querySelectorAll('.meal-item')].map(row=>({id:row.dataset.id,candidates:[...row.querySelectorAll('.item-predictions li')].map(x=>x.textContent),selected:row.querySelector('.item-food').value,confirmed:row.querySelector('.item-confirmed').checked}))");
  assert(predictions.every(row => row.selected === '' && !row.confirmed));
  await fillItem(0, 'waffles', 100); await fillItem(1, 'ice_cream', 80);
  await click('#estimateMeal');
  const total = await until("document.querySelector('#mealResult').textContent");
  const expected = ['low', 'high'].map(bound => (nutrition.entries.waffles[`kcal_per_100g_${bound}`] + .8 * nutrition.entries.ice_cream[`kcal_per_100g_${bound}`]).toFixed(1));
  const actual = [...total.matchAll(/[0-9]+\.?[0-9]*/g)].map(m => m[0]);
  assert.deepEqual(actual, expected[0] === expected[1] ? [expected[0]] : expected);
  const portions = await evaluate("[...document.querySelectorAll('.meal-item')].map(row=>({subtotal:row.querySelector('.item-subtotal').textContent,sources:[...row.querySelectorAll('.item-sources a')].map(a=>a.href)}))");
  assert(portions.every(row => row.sources.length && row.sources.every(url => url.startsWith('https://fdc.nal.usda.gov/'))));
  await evaluate('window.scrollTo(0,0)'); await capture('overlap_desktop.png');

  // Editing grams invalidates both confirmation and the old total.
  await choose('.meal-item:nth-child(2) .item-grams', '90', 'input');
  assert.equal(await evaluate("document.querySelector('#mealResult').textContent"), '');
  assert.equal(await evaluate("document.querySelector('.meal-item:nth-child(2) .item-confirmed').checked"), false);
  assert.equal(await evaluate("document.querySelectorAll('.item-sources a').length"), 0);
  await click('#estimateMeal');
  await until("document.querySelector('#message').textContent.includes('勾选确认')");
  await click('.meal-item:nth-child(2) .item-confirmed'); await click('#estimateMeal');
  await until("document.querySelector('#mealResult').textContent");

  // Redrawing a region clears only that region's candidates/confirmation.
  await click('.meal-item:nth-child(1) .item-redraw');
  await drawRegion(realExample.protocol.regions[0].polygon);
  assert.equal(await evaluate("document.querySelectorAll('.meal-item:nth-child(1) .item-predictions li').length"), 0);
  assert.equal(await evaluate("document.querySelector('.meal-item:nth-child(1) .item-confirmed').checked"), false);
  assert.equal(await evaluate("document.querySelector('#mealResult').textContent"), '');
  await click('#recognizeRegions');
  await until("document.querySelectorAll('.item-predictions li').length === 6 && !document.querySelector('#recognizeRegions').disabled");
  await fillItem(0, 'waffles', 100); await fillItem(1, 'ice_cream', 80);
  await click('#estimateMeal'); await until("document.querySelector('#mealResult').textContent");

  // Mobile image overlay stays on the image with no horizontal page overflow.
  await call('Emulation.setDeviceMetricsOverride', {width: 390, height: 844, deviceScaleFactor: 1, mobile: true});
  await evaluate('window.scrollTo(0,0)'); await pause(100);
  const layout = await evaluate("(()=>{const a=document.querySelector('#preview').getBoundingClientRect(),b=document.querySelector('#regionCanvas').getBoundingClientRect();return {viewport:innerWidth,scrollWidth:document.documentElement.scrollWidth,image:{x:a.x,y:a.y,width:a.width,height:a.height},overlay:{x:b.x,y:b.y,width:b.width,height:b.height}}})()");
  assert(layout.scrollWidth <= layout.viewport);
  for (const key of ['x', 'y', 'width', 'height']) assert(Math.abs(layout.image[key] - layout.overlay[key]) < 1);
  await capture('overlap_mobile.png');
  await click('.meal-item:nth-child(1) .item-remove');
  assert.equal(await evaluate("document.querySelectorAll('.meal-item').length"), 1);
  assert.equal(await evaluate("document.querySelector('#mealResult').textContent"), '');
  await choose('#mode', 'single');
  assert.equal(await evaluate("document.querySelector('#multiForm').hidden && !document.querySelector('#singleForm').hidden"), true);
  await choose('#mode', 'multi');
  assert.equal(await evaluate("document.querySelector('#mealResult').textContent"), '');
  assert.deepEqual(errors, []);
  const evidence = {checked_utc: new Date().toISOString(), image: realExample.source.sample_id,
    source_split: realExample.source.split, source_sha256: realExample.source.sha256,
    readiness, automatic: {requests: detectionRequests, response: automaticResponse, items: automaticItems,
      polygons: automaticPolygons, warning: automaticWarning,
      response_seconds: detectionRequests[0].response_timestamp - detectionRequests[0].timestamp},
    self_intersection_error: selfIntersectionError, duplicate_region_warning: duplicateWarning,
    confirmation_error: confirmationError, manual_result: manualResult, predictions, portions, total, expected,
    mobile_layout: layout, checks: ['default_multi_mode', 'upload_triggers_real_detection', 'recorded_example_detects_waffles_and_ice_cream',
      'automatic_boxes_visible', 'automatic_mass_empty_and_unconfirmed', 'disagreement_requires_explicit_selection', 'redetection_cancel_preserves_items',
      'self_intersection_rejected', 'same_food_overlap_warns_before_inference',
      'manual_without_photo', 'confirmation_required', 'real_pointer_polygon_selection',
      'per_region_candidates', 'no_automatic_confirmation', 'source_preserving_totals', 'mass_edit_invalidates',
      'region_redraw_invalidates', 'image_replacement_clears_items', 'removal_invalidates', 'mode_change_invalidates', 'mobile_alignment'],
    scope: 'Actual Chrome controls, external pretrained Grounding DINO and the frozen Food-101 classifier on one manually selected validation example. No detection/classification accuracy estimate; no claim that arbitrary images contain two foods. Example grams are entered demonstration values, not image measurements.', passed: true};
  await writeFile(join(output, 'verification.json'), JSON.stringify(evidence, null, 2) + '\n');
  console.log(JSON.stringify(evidence, null, 2));
} catch (error) {
  await mkdir(output, {recursive: true});
  let state = {};
  try {await captureFailure(); state = await failureState();} catch {}
  await writeFile(join(output, 'failure.json'), JSON.stringify({checked_utc: new Date().toISOString(),
    image: realExample.source.sample_id, error: String(error.stack || error), detection_requests: detectionRequests, state, passed: false}, null, 2) + '\n');
  throw error;
} finally {
  if (socket) socket.close();
  chrome.kill('SIGTERM');
  await Promise.race([new Promise(resolve => chrome.once('exit', resolve)), pause(3000)]);
  if (chrome.exitCode === null && chrome.signalCode === null) chrome.kill('SIGKILL');
  await rm(profile, {recursive: true, force: true, maxRetries: 5, retryDelay: 200});
}
