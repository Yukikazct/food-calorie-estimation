import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {mkdir, readFile, writeFile} from 'node:fs/promises';
import {join, resolve} from 'node:path';
import {openBrowser, pause} from './browser_client.mjs';

const url = process.env.FOOD_APP_URL || 'http://127.0.0.1:8780/';
const output = resolve(process.env.FOOD_PHOTO_MODEL_OUTPUT || 'runs/photo_model_calories_browser_v1');
const ricePath = 'runs/open_food_browser_inputs_v1/rice.png';
const mapoPath = 'data/raw/chinese_public_examples_v1/mapo_tofu.jpg';
const viewport = {width: 390, height: 844};
const kcalPerHundredGrams = 116;
const find = selector => 'document.querySelector(' + JSON.stringify(selector) + ')';
const active = selector => 'Boolean(' + find(selector + ':enabled') + '?.getClientRects().length)';
const checks = [];
const fixtureChecks = [];
const evidence = {
  scope: 'Real Chrome and local Qwen/FPB on a frozen public FPB example and an attributed public dish photo.',
  fixture_scope: 'Only the /api/predict region review response is replaced to exercise absence of the original name.',
  viewport,
  checks,
  fixture_checks: fixtureChecks,
  inputs: Object.fromEntries(await Promise.all([ricePath, mapoPath].map(async path =>
    [path, createHash('sha256').update(await readFile(path)).digest('hex')]))),
};
assert.equal(evidence.inputs[ricePath], '8a70ac6e228d3a3766facaf6c3fef8661a92a55291c24d0ee7c6d7c48915caee',
  'The measured source value applies only to the frozen FPB rice pixels');
await mkdir(output, {recursive: true});
const browser = await openBrowser(url, {...viewport, downloadPath: output});
const {call, capture, choose, click, evaluate, until, upload} = browser;
const log = 'JSON.parse(localStorage.getItem("foodcal_meals_v1") || "[]")';
const read = (selector, property) => evaluate(find(selector) + '.' + property);

async function uploadAndDetect(path) {
  const before = await evaluate('window.photoModelDetections.length');
  await upload('#photo', resolve(path));
  await until('window.photoModelDetections.length > ' + before
    + ' && !busy && document.querySelectorAll(".meal-item").length > 0', 95000);
  const {status, data} = await evaluate('window.photoModelDetections.at(-1)');
  assert.equal(status, 200);
  assert.equal(data.profile, 'open_food');
  return data;
}

async function calculate(expected) {
  await click('#estimateMeal');
  await until(find('#mealResult') + '.textContent === ' + JSON.stringify(expected) + ' && !busy');
}

async function saveNewMeal() {
  const before = await evaluate(log + '.length');
  await click('#saveMeal');
  await until(log + '.length === ' + (before + 1));
  return evaluate(log + '.at(-1)');
}

async function readDownloadedAnnotation() {
  const name = 'food-review-' + evidence.inputs[ricePath].slice(0, 12) + '.json';
  const path = join(output, name);
  for (let attempt = 0; attempt < 50; attempt++) {
    try {
      return {name, data: JSON.parse(await readFile(path, 'utf8'))};
    } catch (error) {
      if (error.code !== 'ENOENT') throw error;
      await pause(100);
    }
  }
  throw Error('The approved annotation download did not appear');
}

async function recheckWithoutOriginalName(row, regionId) {
  const before = await evaluate('window.photoModelFixtureRequests || 0');
  await evaluate(`
    (() => {
      const observedFetch = window.fetch;
      window.fetch = (path, options) => {
        if (path !== '/api/predict') return observedFetch(path, options);
        window.fetch = observedFetch;
        const {profile, regions} = JSON.parse(options.body);
        if (profile !== 'open_food' || regions?.length !== 1 || regions[0].id !== ${JSON.stringify(regionId)}) {
          throw Error('Unexpected region review request for the controlled fixture');
        }
        window.photoModelFixtureRequests = (window.photoModelFixtureRequests || 0) + 1;
        const response = {profile, catalog: [], regions: [{...regions[0], predictions: [], uncertain_names: []}]};
        return Promise.resolve(new Response(JSON.stringify(response), {status: 200}));
      };
    })()
  `);
  if (!await read(row + ' .item-evidence', 'open')) await click(row + ' .item-evidence > summary');
  assert(await evaluate(active(row + ' .item-recheck')));
  await click(row + ' .item-recheck');
  await until('window.photoModelFixtureRequests === ' + (before + 1) + ' && !busy');
}

try {
  await until('typeof info !== "undefined" && info?.open_food_recognizer?.ready && profile() === "open_food" && multi()');
  await evaluate(`
    window.photoModelDetections = []; window.photoModelEstimates = [];
    const fetchPhotoModelTest = window.fetch.bind(window);
    window.fetch = async (...args) => {
      const response = await fetchPhotoModelTest(...args);
      const records = args[0] === '/api/detect' ? window.photoModelDetections
        : args[0] === '/api/estimate-meal' ? window.photoModelEstimates : null;
      if (records) records.push({status: response.status, data: await response.clone().json()});
      return response;
    };
  `);

  const detection = await uploadAndDetect(ricePath);
  const matched = detection.regions.find(region => region.mass_estimate?.source_class === 'rice');
  assert(matched && matched.detected_name === '米饭', 'Expected a real FPB rice match');
  const estimate = matched.mass_estimate;
  const displayedGrams = Number(estimate.grams_estimate.toFixed(1));
  const calculatedKcal = displayedGrams * kcalPerHundredGrams / 100;
  const savedKcal = Number(calculatedKcal.toFixed(2));
  const subtotal = savedKcal.toFixed(1) + ' 千卡';
  const row = '.meal-item[data-id=' + JSON.stringify(matched.id) + ']';
  const weight = row + ' .item-grams';
  const confirmed = row + ' .item-confirmed';
  const useWeight = row + ' .item-use-photo-weight';
  const modelHint = row + ' .item-mass-estimate';
  const riceSource = row + ' .matched-source-use[data-food="dfood_000"]';
  assert.equal(await read(weight, 'value'), '');
  assert.equal(await read(confirmed, 'checked'), false);
  assert.equal(await read(modelHint, 'textContent'), `参考份量约 ${displayedGrams} 克`);
  assert.equal(await evaluate(active(useWeight)), false);
  assert((await evaluate(active(riceSource))), 'Existing matched DFood-TJ nutrition entry should be offered');
  checks.push('real_fpb_weight_is_only_a_hint_until_selecting_a_nutrition_source');

  await click(riceSource);
  assert.equal(await read(row + ' .item-food', 'value'), 'dfood_000');
  assert.equal(await read(modelHint, 'textContent'), `参考份量约 ${displayedGrams} 克`);
  assert.equal(await read(weight, 'value'), '');
  assert.equal(await read(confirmed, 'checked'), false);
  assert(await evaluate(active(useWeight)));
  await click(useWeight);
  assert.equal(Number(await read(weight, 'value')), displayedGrams);
  assert.equal(await read(confirmed, 'checked'), false);
  assert.equal(await read('#mealResult', 'textContent'), '');
  await click('#estimateMeal');
  await until(find('#message') + '.textContent.includes("勾选确认") && !busy');
  assert.equal(await evaluate('window.photoModelEstimates.length'), 0);
  checks.push('same_named_source_preserves_weight_and_applying_never_confirms');

  await click(confirmed);
  const unmatched = detection.regions.filter(region => region.id !== matched.id);
  assert(unmatched.length > 0, 'The frozen example should also exercise a partial meal');
  const result = '部分合计 ' + subtotal;
  await calculate(result);
  const api = await evaluate('window.photoModelEstimates.at(-1)');
  assert.equal(api.status, 200);
  assert.equal(api.data.is_partial, true);
  assert.equal(api.data.excluded_count, unmatched.length);
  assert.deepEqual(api.data.items.map(item => [item.class_name, item.grams, item.kcal_low, item.kcal_high]),
    [['dfood_000', displayedGrams, savedKcal, savedKcal]]);
  assert.equal(await read(row + ' .item-sources a', 'href'), 'https://doi.org/10.57760/sciencedb.28012');
  assert.match(await read(row + ' .item-subtotal', 'textContent'), /照片模型估重/);
  assert.equal(await evaluate(find('#mealResult') + '.textContent'), result);
  await evaluate(find(row + ' .item-subtotal') + '.scrollIntoView({block:"center"})');
  await capture(join(output, 'photo-model-calories.png'));
  checks.push('confirmed_model_weight_yields_source_backed_partial_total');

  const meal = await saveNewMeal();
  assert.equal(meal.partial, true);
  assert.equal(meal.excluded_count, unmatched.length);
  assert.deepEqual(meal.items, [{class_name: 'dfood_000', name: '米饭', grams: displayedGrams,
    kcal_low: savedKcal, kcal_high: savedKcal, portion_method: 'photo_model'}]);
  if (!(await read('#mealLog', 'open'))) await click('#mealLog summary');
  const line = await read('.meal-log-foods li', 'textContent');
  assert.match(line, /照片模型估重/);
  assert.doesNotMatch(line, /实称|秤读数/);
  assert.equal(await read(row + ' .weighed-history', 'hidden'), true);
  await evaluate(find('.meal-log-foods li') + '.scrollIntoView({block:"center"})');
  await capture(join(output, 'photo-model-diary.png'));
  checks.push('diary_keeps_model_origin_without_weighing_fields');

  assert.equal(await read(confirmed, 'checked'), true);
  await evaluate(find('#annotationForm') + '.open = true');
  await click('#exportAnnotation');
  await until(find('#annotationStatus') + '.textContent.includes("导出草稿") && !busy');
  const {name: annotationFile, data: annotation} = await readDownloadedAnnotation();
  assert.equal(annotation.image.sha256, evidence.inputs[ricePath]);
  assert.equal(annotation.label_status, 'draft');
  const annotatedRice = annotation.portions.find(portion => portion.region_ids.includes(matched.id));
  assert.deepEqual([annotatedRice.class_name, annotatedRice.grams, annotatedRice.nutrition_confirmed],
    ['dfood_000', null, false]);
  assert.deepEqual(await evaluate(log + '[0]'), meal);
  checks.push('exported_annotation_excludes_model_grams_even_after_confirmation_and_keeps_the_diary');

  await choose(weight, '120', 'input');
  assert.equal(await read(confirmed, 'checked'), false);
  assert.equal(await read('#mealResult', 'textContent'), '');
  assert.equal(await read('#saveMeal', 'disabled'), true);
  await click(confirmed);
  await calculate('部分合计 139.2 千卡');
  const corrected = await saveNewMeal();
  assert.deepEqual(corrected.items.map(item => [item.grams, item.kcal_low, item.portion_method]),
    [[120, 139.2, 'entered']]);
  assert.equal((await evaluate(log + '[0]')).items[0].portion_method, 'photo_model');
  checks.push('manual_grams_clear_confirmation_and_replace_the_new_draft_origin');

  await click(useWeight);
  await choose(row + ' .item-food', 'pizza');
  assert.equal(await read(weight, 'value'), '');
  assert.equal(await read(confirmed, 'checked'), false);
  assert.equal(await evaluate(active(useWeight)), false);
  assert.match(await read(modelHint, 'textContent'), /暂未匹配/);
  checks.push('changing_to_a_different_dish_clears_photo_weight');

  await choose(row + ' .item-food', 'dfood_000');
  await until(active(useWeight));
  await click(useWeight);
  if (!await read(row + ' .item-evidence', 'open')) await click(row + ' .item-evidence > summary');
  assert(await evaluate(active(row + ' .item-redraw')));
  await click(row + ' .item-redraw');
  const canvas = await evaluate(`
    (() => {
      const canvas = document.querySelector('#regionCanvas');
      canvas.scrollIntoView({block: 'center'});
      const {left, top, width, height} = canvas.getBoundingClientRect();
      return {left, top, width, height};
    })()
  `);
  for (const [x, y] of [[0.24, 0.35], [0.66, 0.35], [0.66, 0.56], [0.24, 0.56]]) {
    const point = {x: canvas.left + x * canvas.width, y: canvas.top + y * canvas.height, button: 'left', clickCount: 1};
    await call('Input.dispatchMouseEvent', {type: 'mousePressed', ...point});
    await call('Input.dispatchMouseEvent', {type: 'mouseReleased', ...point});
  }
  assert.equal(await read('#finishRegion', 'disabled'), false);
  await click('#finishRegion');
  assert.match(await read(modelHint, 'textContent'), /暂未匹配/);
  assert.equal(await evaluate(active(useWeight)), false);
  assert.equal(await read(weight, 'value'), '');
  assert.equal(await read(confirmed, 'checked'), false);
  checks.push('redrawing_the_region_invalidates_the_applied_photo_weight');

  async function detectRiceAgain() {
    const before = await evaluate('window.photoModelDetections.length');
    await click('#detectFoods');
    await click('#confirmRedetect');
    await until('window.photoModelDetections.length > ' + before + ' && !busy');
    assert.equal(await evaluate('window.photoModelDetections.at(-1).status'), 200);
    await until(active(riceSource));
    await click(riceSource);
    assert(await evaluate(active(useWeight)));
  }
  await detectRiceAgain();
  await click(useWeight);
  await click(confirmed);
  await calculate(result);
  await recheckWithoutOriginalName(row, matched.id);
  assert.match(await read('#message', 'textContent'), /已清除这项照片估重/);
  assert.equal(await read(row + ' .item-food', 'value'), 'dfood_000');
  assert.equal(await read(weight, 'value'), '');
  assert.equal(await read(confirmed, 'checked'), false);
  assert.equal(await evaluate(active(useWeight)), false);
  assert.equal(await read(row + ' .item-subtotal', 'textContent'), '');
  assert.equal(await read('#mealResult', 'textContent'), '');
  assert.equal(await read('#saveMeal', 'disabled'), true);
  fixtureChecks.push('review_without_the_original_name_clears_photo_weight_confirmation_and_totals');

  await detectRiceAgain();
  await choose(weight, '120', 'input');
  await click(confirmed);
  await calculate('部分合计 139.2 千卡');
  const manualSubtotal = await read(row + ' .item-subtotal', 'textContent');
  await recheckWithoutOriginalName(row, matched.id);
  assert.equal(await read(weight, 'value'), '120');
  assert.equal(await read(confirmed, 'checked'), true);
  assert.equal(await evaluate(active(useWeight)), false);
  assert.equal(await read(row + ' .item-subtotal', 'textContent'), manualSubtotal);
  assert.equal(await read('#mealResult', 'textContent'), '部分合计 139.2 千卡');
  fixtureChecks.push('review_without_the_original_name_preserves_manually_entered_weight_and_total');

  const noMatch = await uploadAndDetect(mapoPath);
  assert(noMatch.regions.some(region => region.detected_name === '麻婆豆腐'));
  assert.equal(noMatch.instance_mass.matched_count, 0);
  assert.equal(await evaluate('document.querySelectorAll(".item-use-photo-weight:enabled:not([hidden])").length'), 0);
  assert.equal(await evaluate('Array.from(document.querySelectorAll(".item-grams")).every(input => !input.value)'), true);
  assert.equal(await read('#mealResult', 'textContent'), '');
  checks.push('a_new_unmatched_photo_never_reuses_a_stale_model_weight');

  await call('Page.reload', {ignoreCache: true});
  await until('typeof info !== "undefined" && info?.open_food_recognizer?.ready'
    + ' && !document.querySelectorAll(".meal-item").length && !document.querySelector("#photo").value');
  await click('#mealLog summary');
  const reuse = '.meal-log-reuse[data-id=' + JSON.stringify(meal.id) + '][data-portions="true"]';
  await until(active(reuse));
  await click(reuse);
  const reused = '.meal-item:first-child';
  assert.equal(await read(reused + ' .item-food', 'value'), 'dfood_000');
  assert.equal(Number(await read(reused + ' .item-grams', 'value')), displayedGrams);
  assert.equal(await read(reused + ' .item-confirmed', 'checked'), false);
  assert.equal(await read('#mealResult', 'textContent'), '');
  assert.match(await read(reused + ' .item-photo-weight-status', 'textContent'), /上次照片模型估重/);
  assert.equal(await read(reused + ' .weighed-history', 'hidden'), true);
  await click(reused + ' .item-confirmed');
  await calculate('合计 ' + subtotal);
  const reusedMeal = await saveNewMeal();
  assert.deepEqual(reusedMeal.items.map(item => [item.class_name, item.grams, item.portion_method]),
    [['dfood_000', displayedGrams, 'photo_model_history']]);
  assert.deepEqual(await evaluate(log + '[0]'), meal);
  checks.push('history_reuse_preserves_model_origin_and_requires_a_new_confirmation');

  assert.deepEqual(browser.errors, []);
  Object.assign(evidence, {passed: true, model: estimate.model_id, model_grams: estimate.grams_estimate,
    upstream_measured_grams: 95.3, match_iou: estimate.match_iou, applied_grams: displayedGrams,
    kcal_per_100g: kcalPerHundredGrams, arithmetic_kcal: Number(calculatedKcal.toFixed(10)), api_kcal: savedKcal,
    displayed_result: result, excluded_count: api.data.excluded_count,
    saved_portion_method: meal.items[0].portion_method, corrected_portion_method: corrected.items[0].portion_method,
    reused_portion_method: reusedMeal.items[0].portion_method, exported_annotation: annotationFile});
  console.log(JSON.stringify({passed: true, checks, fixture_checks: fixtureChecks}, null, 2));
} catch (error) {
  Object.assign(evidence, {passed: false, error: String(error)});
  await capture(join(output, 'failure.png'), true).catch(() => {});
  throw error;
} finally {
  await browser.close();
  await writeFile(join(output, 'verification.json'), JSON.stringify(evidence, null, 2) + '\n');
}
