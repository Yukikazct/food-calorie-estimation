import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {mkdir, readFile, writeFile} from 'node:fs/promises';
import {join, resolve} from 'node:path';
import {openBrowser} from './browser_client.mjs';

const output = resolve(process.argv[2] || 'runs/fpb_fusion_web_v1/browser');
const replay = process.argv.includes('--replay-captured-models');
const liveReceipt = resolve('runs/fpb_fusion_web_v1/browser/verification.json');
if (replay && join(output,'verification.json') === liveReceipt) throw Error('Use a separate directory for a UI replay');
const url = process.env.FOOD_APP_URL || 'http://127.0.0.1:8780/';
const source = resolve('runs/open_food_browser_inputs_v1/rice.png');
const hash = createHash('sha256').update(await readFile(source)).digest('hex');
assert.equal(hash, '8a70ac6e228d3a3766facaf6c3fef8661a92a55291c24d0ee7c6d7c48915caee');
await mkdir(output, {recursive:true});
const browser = await openBrowser(url, {width:390,height:844,chromeArgs:['--disable-gpu']});
const {call, evaluate, until, click, choose, capture, upload} = browser;
const node = selector => 'document.querySelector(' + JSON.stringify(selector) + ')';
const prop = (selector, name) => evaluate(node(selector) + '.' + name);
const active = selector => 'Boolean(' + node(selector + ':enabled') + '?.getClientRects().length)';
const diary = 'JSON.parse(localStorage.getItem("foodcal_meals_v1") || "[]")';
const checks = [];
const fixtureChecks = [];
async function stalledComparison(button, weight, confirmation, cancelByHand) {
  // Keep just this response pending after abort, then return a recognizable late weight.
  await evaluate(`(() => {
    const realFetch = window.fetch, timer = window.setTimeout;
    window.fetch = (url, options) => {
      if (url !== '/api/compare-fused-portion') return realFetch(url, options);
      window.fetch = realFetch;
      return new Promise(resolve => {
        window.finishStalledFusion = () => resolve(new Response(JSON.stringify({
          ...JSON.parse(options.body), estimated_g: 4999, confirmed: false, mass_source: 'fpb_context_fusion'
        }), {status: 200}));
      });
    };
    if (!${cancelByHand}) window.setTimeout = (handler, ms, ...args) => {
      if (ms === 90000) {
        window.setTimeout = timer;
        return timer(handler, 150, ...args);
      }
      return timer(handler, ms, ...args);
    };
  })()`);
  await click(button);
  await until('typeof window.finishStalledFusion === "function"');
  if (cancelByHand) await click('#cancelRequest');
  await until('!busy && '+node('#message')+'.textContent.includes('+JSON.stringify(cancelByHand?'已取消等待':'等待已超过90秒')+')');
  await evaluate('window.finishStalledFusion(); delete window.finishStalledFusion');
  await until('!busy && '+active(button));
  assert.equal(await prop(weight,'value'),'');
  assert.equal(await prop(confirmation,'checked'),false);
  assert.equal(await prop(button,'textContent'),'对照融合估重');
  assert.equal(await prop('#mealResult','textContent'),'');
}
try {
  console.log('Waiting for UI');
  await until('typeof info !== "undefined" && info?.instance_mass_model?.fused_portion_available && profile() === "open_food" && multi()');
  if (replay) {
    const recorded = JSON.parse(await readFile(liveReceipt, 'utf8'));
    const detected = JSON.parse(await readFile('runs/open_food_http_v1/rice.json', 'utf8')).result;
    const region = detected.regions.find(r=>r.id === recorded.model.region_id);
    assert.equal(region.mass_estimate.grams_estimate, recorded.model.original_g);
    region.fused_match_key = 'captured_ui_replay';
    await evaluate(`(() => {
      const real = window.fetch;
      window.fetch = (path, options) => {
        if (path === '/api/detect') return Promise.resolve(Response.json(${JSON.stringify(detected)}));
        if (path === '/api/compare-fused-portion') {
          if (JSON.parse(options.body).match_key !== 'captured_ui_replay') throw Error('Unexpected replay key');
          return Promise.resolve(Response.json(${JSON.stringify(recorded.model)}));
        }
        return real(path,options);
      };
    })()`);
  }
  await evaluate(`window.fusionCalls=[]; const originalFetch=window.fetch.bind(window);
    window.fetch=async (...args)=>{
      const reply=await originalFetch(...args);
      if(['/api/detect','/api/compare-fused-portion','/api/estimate-meal'].includes(args[0]))
        window.fusionCalls.push({url:args[0],status:reply.status,data:await reply.clone().json()});
      return reply;
    };`);
  console.log('Uploading and waiting for open recognition');
  await upload('#photo', source);
  await until("fusionCalls.some(o=>o.url==='/api/detect') && !busy && Boolean(items.length)",95000);
  const detection = await evaluate("fusionCalls.find(o=>o.url==='/api/detect').data");
  const matched = detection.regions.find(r=>r.mass_estimate?.source_class==='rice');
  assert(matched.fused_match_key);
  assert(detection.regions.some(r=>!r.mass_estimate));
  assert(detection.regions.filter(r=>!r.mass_estimate).every(r=>!r.fused_match_key));
  const row = '.meal-item[data-id=' + JSON.stringify(matched.id) + ']';
  const blend = row + ' .item-fused-weight', grams = row + ' .item-grams', confirm = row + ' .item-confirmed';
  const raw = row + ' .item-use-photo-weight';
  assert.equal(await prop(row + ' .item-evidence', 'open'),false);
  await click(row+' .item-evidence > summary');
  assert.equal(await evaluate(active(blend)), false);
  assert.equal(await evaluate("fusionCalls.filter(o=>o.url==='/api/compare-fused-portion').length"),0);
  console.log('Selecting the rice nutrition reference');
  await click(row+' .matched-source-use[data-food="dfood_000"]');
  assert(await evaluate(active(blend)));
  assert(await evaluate(active(raw)));
  assert.equal(await prop(grams,'value'),'');
  checks.push('only_matched_live_region_with_selected_matching_nutrition_reference_offers_comparison');
  console.log('Exercising cancels and delayed responses');
  await stalledComparison(blend,grams,confirm,true);
  await stalledComparison(blend,grams,confirm,false);
  fixtureChecks.push('cancel_and_timeout_preserve_state_and_ignore_late_weights_before_real_retry');
  console.log('Comparing real regression heads');
  await click(blend);
  await until("fusionCalls.some(o=>o.url==='/api/compare-fused-portion') && !busy",95000);
  const {status, data} = await evaluate("fusionCalls.find(o=>o.url==='/api/compare-fused-portion')");
  assert.equal(status,200);
  assert.equal(data.region_id, matched.id);
  assert.equal(data.class_name,'dfood_000');
  assert.equal(data.original_g, matched.mass_estimate.grams_estimate);
  assert.equal(data.estimated_g, .25*data.original_g + .75*data.context_g);
  assert.equal(data.confirmed, false);
  assert.equal(await prop(grams,'value'),'');
  assert.equal(await prop(confirm,'checked'),false);
  const explanation = await prop(row+' .item-fused-comparison','textContent');
  assert(explanation.includes(data.original_g.toFixed(1)) && explanation.includes(data.estimated_g.toFixed(1)));
  await evaluate(node(blend) + '.scrollIntoView({block:"center"})');
  await capture(join(output,'comparison-mobile.png'));
  checks.push('head_comparison_leaves_grams_confirmation_and_calories_empty');
  await click(blend);
  console.log('Checking confirmed calories and the meal diary');
  const chosen = Number(data.estimated_g.toFixed(1)), expected = Number((chosen*1.16).toFixed(2));
  assert.equal(Number(await prop(grams,'value')),chosen);
  assert.equal(await prop(confirm,'checked'),false);
  assert.equal(await prop('#mealResult','textContent'),'');
  await click('#estimateMeal'); await until('!busy');
  assert.equal(await evaluate("fusionCalls.filter(o=>o.url==='/api/estimate-meal').length"),0);
  await click(confirm); await click('#estimateMeal');
  await until('!busy && '+node('#mealResult')+'.textContent.startsWith("部分合计")');
  const calculated = await evaluate("fusionCalls.filter(o=>o.url==='/api/estimate-meal').at(-1).data");
  assert.equal(calculated.kcal_low,expected);
  assert.equal(calculated.kcal_high,expected);
  assert.equal(calculated.items[0].grams, chosen);
  assert.equal(await prop(row+' .item-sources a','href'),'https://doi.org/10.57760/sciencedb.28012');
  await click('#saveMeal'); await until(diary+'.length===1');
  const entry = await evaluate(diary+'[0]');
  const saved = entry.items[0];
  assert.equal(saved.portion_method,'fused_photo_model');
  assert.equal(saved.grams,chosen);
  assert.equal(saved.kcal_low,expected);
  if (!await prop('#mealLog','open')) await click('#mealLog summary');
  assert.match(await prop('.meal-log-foods li','textContent'),/照片融合估重/);
  await evaluate(node('.meal-log-foods li')+'.scrollIntoView({block:"center"})');
  await capture(join(output,'diary-mobile.png'));
  checks.push('only_confirmed_grams_reach_sourced_partial_kcal_and_diary_fusion_origin');
  await choose(grams,'120','input');
  assert.equal(await prop(confirm,'checked'),false);
  assert.equal(await prop('#mealResult','textContent'),'');
  await click(confirm); await click('#estimateMeal'); await until('!busy && '+node('#mealResult')+'.textContent.includes("139.2")');
  await click('#saveMeal'); await until(diary+'.length===2');
  const edited = await evaluate(diary+'.at(-1).items[0]');
  assert.equal(edited.portion_method,'entered');
  checks.push('manual_correction_clears_old_weight_and_calculates_again');
  await click(raw);
  assert.equal(Number(await prop(grams,'value')),Number(data.original_g.toFixed(1)));
  await click(blend);
  await choose(row+' .item-food','pizza');
  assert.equal(await prop(grams,'value'),'');
  assert.equal(await evaluate(active(blend)),false);
  assert.equal(await prop(confirm,'checked'),false);
  checks.push('old_model_can_still_be_used_and_switching_to_another_dish_removes_the_hint');
  await call('Page.reload',{ignoreCache:true});
  await until('typeof info!=="undefined" && info && !items.length && !document.querySelector("#photo").value');
  await click('#mealLog summary');
  const reuse = '.meal-log-reuse[data-id='+JSON.stringify(entry.id)+'][data-portions="true"]';
  await until(active(reuse));
  await click(reuse);
  const reused = '.meal-item:first-child';
  assert.equal(Number(await prop(reused+' .item-grams','value')),chosen);
  assert.equal(await prop(reused+' .item-confirmed','checked'),false);
  assert.equal(await prop('#mealResult','textContent'),'');
  assert.equal(await evaluate(active(reused+' .item-fused-weight')),false);
  await click(reused+' .item-confirmed'); await click('#estimateMeal');
  await until('!busy && '+node('#mealResult')+'.textContent.startsWith("合计")');
  await click('#saveMeal'); await until(diary+'.length===3');
  const previous = await evaluate(diary+'.at(-1).items[0]');
  assert.equal(previous.portion_method,'fused_photo_model_history');
  checks.push('diary_reuse_retains_model_provenance_and_requires_fresh_confirmation');
  assert.equal(await evaluate('document.documentElement.scrollWidth <= innerWidth'),true);
  assert.deepEqual(browser.errors,[]);
  await writeFile(join(output,'verification.json'),JSON.stringify({
    source:hash,viewport:[390,844], original_detected_name:matched.detected_name, matched_iou:matched.mass_estimate.match_iou,
    upstream_measured_g:95.3, model:data, adopted_g:chosen, source_kcal_per_100g:116, confirmed_kcal:expected,
    diary:saved, corrected_diary:edited, reused_diary:previous, unmatched:detection.regions.length-1,checks,
    fixture_checks:fixtureChecks,model_request_scope:replay ? 'UI replay of captured Qwen, FPB and fusion responses; nutrition and diary are live.'
      : 'Real local Qwen, FPB, CPU fusion and nutrition.'
  },null,2)+'\n');
  console.log('Verified',checks.length,'flows; grams',chosen,'kcal',expected);
} catch (error) {
  console.error('Checks completed:',checks,fixtureChecks);
  console.error('Page:',await evaluate('document.querySelector("#message")?.textContent').catch(String));
  await capture(join(output,'failure.png')).catch(() => {});
  throw error;
} finally { await browser.close(); }
