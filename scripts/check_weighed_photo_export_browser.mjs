import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {mkdir, mkdtemp, readdir, readFile, rename, writeFile} from 'node:fs/promises';
import {join, resolve} from 'node:path';
import {openBrowser, pause} from './browser_client.mjs';

const url = process.env.FOOD_APP_URL || 'http://127.0.0.1:8780/';
const output = resolve(process.env.FOOD_WEIGHED_PHOTO_OUTPUT || 'runs/weighed_photo_export_browser');
const mixedPhoto = 'data/raw/chinese_public_examples_v1/kung_pao_chicken.jpg';
const ricePhoto = 'runs/open_food_browser_inputs_v1/rice.png';
const picker = '#photo';
const launchExport = '#exportWeighedPhoto';
const exportStatus = '#weighedPhotoStatus';
const attested = '#weighedPhotoAttested';
const find = selector => 'document.querySelector(' + JSON.stringify(selector) + ')';
const rowFor = id => '.meal-item[data-id=' + JSON.stringify(id) + ']';
const viewport = {width: 390, height: 844};
const checks = [];
const evidence = {
  viewport,
  scope: 'Real public photographs and real local recognition in Chrome. Scale display values are entered test fixtures and must never be used as measured samples.',
  input_sha256: Object.fromEntries(await Promise.all([mixedPhoto, ricePhoto].map(async path =>
    [path, createHash('sha256').update(await readFile(path)).digest('hex')]))),
  checks,
};
await mkdir(output, {recursive: true});
const downloadsDir = await mkdtemp(join(output, 'test-downloads-'));
const browser = await openBrowser(url, {...viewport, downloadPath: downloadsDir});
const {call, capture, choose, click, evaluate, until, upload} = browser;
const read = (selector, property) => evaluate(find(selector) + '.' + property);
const set = (selector, value) => choose(selector, String(value), 'input');
const downloadedFiles = async () => (await readdir(downloadsDir)).filter(name => !name.endsWith('.crdownload')).sort();

async function uploadPhoto(path) {
  await upload(picker, resolve(path));
  await until('!busy && imageReady && file?.name === ' + JSON.stringify(path.split('/').at(-1))
    + ' && document.querySelectorAll(".meal-item").length > 0', 95000);
}

async function selectNutrition(className) {
  const use = '.matched-source-use[data-food=' + JSON.stringify(className) + ']';
  await until(find(use));
  const id = await evaluate(find(use) + '.closest(".meal-item").dataset.id');
  await click(use);
  assert.equal(await read(rowFor(id) + ' .item-food', 'value'), className);
  return id;
}

async function fillScaleReadings(base, steps, mode = 'add') {
  await click('#openPlateScale');
  await choose('#plateScaleMode', mode);
  await set('#plateScaleBase', base);
  for (const [index, {id, grams}] of steps.entries()) {
    if (index > 0) await click('#plateScaleNext');
    await choose('#plate-scale-dish-' + (index + 1), id);
    await set('#plate-scale-reading-' + (index + 1), grams);
  }
  assert.equal(await read('#plateScaleApply', 'disabled'), false);
  await click('#plateScaleApply');
}

async function expectNoDownload(label) {
  const before = await downloadedFiles();
  if (!(await read(launchExport, 'disabled'))) {
    await click(launchExport);
    await until('!busy');
    assert((await read(exportStatus, 'textContent')).trim(), 'Ineligible samples should explain why no file was saved');
  }
  await pause(350);
  assert.deepEqual(await downloadedFiles(), before, label);
  checks.push(label);
}

async function fillSource(path) {
  await evaluate(find('#annotationForm') + '.open = true');
  const mixed = path === mixedPhoto;
  const source = {
    dataset: 'Browser QA fixture - test readings only',
    reference: mixed
      ? 'https://commons.wikimedia.org/wiki/File:Kung_Pao_Chicken_at_Yujiayan_Restaurant_(20230510123120).jpg'
      : 'https://huggingface.co/datasets/issai/Food_Portion_Benchmark',
    group_id: mixed ? 'test-mixed-meal-scale' : 'test-fpb-rice-model',
    permission: mixed ? 'CC BY-SA 4.0' : 'CC BY-NC 4.0',
    domain: 'public',
    split: 'unassigned',
    participant_id: 'browser-qa-fixture',
  };
  for (const [id, value] of [['Dataset', source.dataset], ['Reference', source.reference],
    ['Group', source.group_id], ['Permission', source.permission]]) await set('#annotation' + id, value);
  await choose('#annotationDomain', source.domain);
  await set('#weighedParticipant', source.participant_id);
  return source;
}

async function checkRegion(id) {
  const row = rowFor(id);
  await click(row + ' .region-audit summary');
  await choose(row + ' .region-occlusion', 'partial');
  await click(row + ' .region-reviewed');
  assert.equal(await read(row + ' .region-reviewed', 'checked'), true);
}

async function attest(value) {
  if ((await read(attested, 'checked')) !== value) await click(attested);
  assert.equal(await read(attested, 'checked'), value);
}

async function exportSample(path, fixtureLabel, source, portions) {
  const before = await downloadedFiles();
  assert.equal(await read(launchExport, 'disabled'), false);
  await click(launchExport);
  let exported = [];
  for (let attempt = 0; attempt < 60; attempt++) {
    exported = (await downloadedFiles()).filter(name => !before.includes(name));
    if (exported.length) break;
    await pause(100);
  }
  const sha256 = evidence.input_sha256[path];
  assert.deepEqual(exported, ['food-weighed-' + sha256.slice(0, 12) + '.json']);
  const downloaded = join(downloadsDir, exported[0]);
  const sample = JSON.parse(await readFile(downloaded, 'utf8'));
  const dimensions = await evaluate('({width:document.querySelector("#preview").naturalWidth,height:document.querySelector("#preview").naturalHeight})');
  assert.deepEqual([sample.kind, sample.schema_version, sample.attested], ['foodcal_weighed_photo', 1, true]);
  assert.deepEqual(sample.image, {sha256, filename: path.split('/').at(-1), ...dimensions});
  for (const [key, value] of Object.entries(source)) assert.equal(sample.source[key], value);
  assert.equal(sample.portions.length, portions.length);
  for (const expected of portions) {
    const samplePortion = sample.portions.find(portion => portion.id === expected.id);
    assert(samplePortion, 'Missing exported portion for ' + expected.id);
    assert.deepEqual([samplePortion.class_name, samplePortion.name, samplePortion.grams],
      [expected.class_name, expected.name, expected.grams]);
    const method = expected.method || 'plate_scale_add';
    assert.deepEqual(samplePortion.measurement, {method, readings: expected.readings});
    assert.equal(samplePortion.regions.length, 1);
    const [region] = samplePortion.regions;
    assert.equal(region.id, await evaluate(find(rowFor(expected.id) + ' .region-detail') + '.dataset.regionId'));
    assert.equal(region.occlusion, 'partial');
    assert(region.polygon.length >= 3 && region.polygon.every(point =>
      point.length === 2 && point.every(value => typeof value === 'number' && value >= 0 && value <= 1)));
    const [left, top, right, bottom] = region.bbox;
    assert(left < right && top < bottom);
    assert(region.polygon.every(([x, y]) => left <= x && x <= right && top <= y && y <= bottom));
    const hundredths = expected.readings.reduce((total, {before_grams, after_grams}) =>
      total + Math.abs(Math.round(after_grams * 100) - Math.round(before_grams * 100)), 0);
    assert.equal(hundredths / 100, samplePortion.grams);
  }
  const destination = join(downloadsDir, fixtureLabel + '-NOT-MEASURED-' + exported[0]);
  await rename(downloaded, destination);
  return destination;
}

async function exportLegacyAnnotation(path) {
  const name = 'food-review-' + evidence.input_sha256[path].slice(0, 12) + '.json';
  await click('#exportAnnotation');
  await until(find('#annotationStatus') + '.textContent.includes("导出草稿") && !busy');
  for (let attempt = 0; attempt < 60; attempt++) {
    if ((await downloadedFiles()).includes(name)) {
      const destination = join(downloadsDir, 'legacy-NOT-MEASURED-' + name);
      await rename(join(downloadsDir, name), destination);
      return destination;
    }
    await pause(100);
  }
  throw Error('Legacy annotation download did not appear');
}

async function inspectExportPanel() {
  const layout = await evaluate(`
    (() => {
      const panel = document.querySelector('[aria-labelledby="weighedPhotoTitle"]');
      panel.scrollIntoView({block:'center', behavior:'instant'});
      const box = node => {
        const {left, right, top, bottom} = node.getBoundingClientRect();
        return {left, right, top, bottom};
      };
      return {
        width:innerWidth, height:innerHeight, page_width:document.documentElement.scrollWidth,
        panel:box(panel), button:box(document.querySelector('#exportWeighedPhoto')),
      };
    })()
  `);
  assert.equal(layout.width, viewport.width);
  assert(layout.page_width <= layout.width + 1);
  for (const bounds of [layout.panel, layout.button]) {
    assert(bounds.left >= 0 && bounds.right <= layout.width + 1);
    assert(bounds.top >= 0 && bounds.bottom <= layout.height + 1);
  }
  await capture(join(output, 'sample-export-status.png'));
  return layout;
}

async function redrawTestRegion(id) {
  await click(rowFor(id) + ' .item-redraw');
  const box = await evaluate(`
    (() => {
      const canvas = document.querySelector('#regionCanvas');
      canvas.scrollIntoView({block:'center', behavior:'instant'});
      const {left,top,width,height} = canvas.getBoundingClientRect();
      return {left,top,width,height};
    })()
  `);
  for (const [x, y] of [[0.22, 0.25], [0.62, 0.25], [0.62, 0.56], [0.22, 0.56]]) {
    const point = {x:box.left + x * box.width, y:box.top + y * box.height, button:'left', clickCount:1};
    await call('Input.dispatchMouseEvent', {type:'mousePressed', ...point});
    await call('Input.dispatchMouseEvent', {type:'mouseReleased', ...point});
  }
  assert.equal(await read('#finishRegion', 'disabled'), false);
  await click('#finishRegion');
}

async function uploadMixedMeal() {
  await uploadPhoto(mixedPhoto);
  return {chicken: await selectNutrition('usda_chinese_kung_pao_chicken'), rice: await selectNutrition('dfood_000')};
}

try {
  await until('typeof info !== "undefined" && info?.open_food_recognizer?.ready && profile() === "open_food" && multi()'
    + ' && ' + find(launchExport));
  await evaluate(find('#annotationForm') + '.open = true');
  assert.equal(await read(launchExport, 'disabled'), true);
  await expectNoDownload('requires_a_current_photo');
  const {chicken, rice} = await uploadMixedMeal();
  const mixedSource = await fillSource(mixedPhoto);
  const base = 320.5;
  const steps = [{id: chicken, grams: 500.5}, {id: rice, grams: 570.5}, {id: rice, grams: 620.5}];
  const portions = [
    {id: chicken, class_name: 'usda_chinese_kung_pao_chicken', name: '宫保鸡丁（USDA 参考）', grams: 180,
      readings: [{before_grams: 320.5, after_grams: 500.5}]},
    {id: rice, class_name: 'dfood_000', name: '米饭', grams: 120,
      readings: [{before_grams: 500.5, after_grams: 570.5}, {before_grams: 570.5, after_grams: 620.5}]},
  ];
  await fillScaleReadings(base, steps);
  for (const {id, grams} of portions) {
    assert.equal(await read(rowFor(id) + ' .item-grams', 'value'), String(grams));
    assert.equal(await read(rowFor(id) + ' .item-confirmed', 'checked'), false);
    await checkRegion(id);
  }
  await attest(true);
  await expectNoDownload('unconfirmed_weighed_rows_do_not_export');

  for (const {id} of portions) await click(rowFor(id) + ' .item-confirmed');
  await attest(false);
  await expectNoDownload('requires_attestation_that_weights_and_photo_match');
  await attest(true);
  for (const {id} of portions) await click(rowFor(id) + ' .region-reviewed');
  await attest(true);
  await expectNoDownload('regions_need_independent_review_even_when_weight_is_confirmed');
  for (const {id} of portions) await click(rowFor(id) + ' .region-reviewed');
  await attest(true);

  evidence.plate_scale_fixture = {base, steps, expected_portions: portions};
  evidence.export = await exportSample(mixedPhoto, 'two-portions', mixedSource, portions);
  evidence.status = await read(exportStatus, 'textContent');
  evidence.export_panel_layout = await inspectExportPanel();
  checks.push('confirmed_scale_workflow_exports_photo_hash_reviewed_regions_and_raw_readings');
  checks.push('scrolled_export_panel_and_control_fit_a_390px_viewport');
  const legacy = await exportLegacyAnnotation(mixedPhoto);
  const legacyRecord = JSON.parse(await readFile(legacy, 'utf8'));
  assert.deepEqual(legacyRecord.portions.map(portion => portion.grams).sort((a, b) => a - b), [120, 180]);
  await click(rowFor(rice) + ' .item-confirmed');
  await attest(true);
  evidence.partial_export = await exportSample(mixedPhoto, 'one-eligible-portion', mixedSource, [portions[0]]);
  checks.push('eligible_row_exports_without_an_unconfirmed_sibling');

  for (const {id, grams} of portions) {
    await set(rowFor(id) + ' .item-grams', grams);
    await click(rowFor(id) + ' .item-confirmed');
  }
  await attest(true);
  await expectNoDownload('manually_reentering_the_same_grams_invalidates_scale_evidence');

  const chickenRow = rowFor(chicken);
  await click(chickenRow + ' .scale-reading summary');
  await set(chickenRow + ' .scale-base', 320.15);
  await set(chickenRow + ' .scale-gross', 500.5);
  await click(chickenRow + ' .scale-use');
  assert.equal(Number(await read(chickenRow + ' .item-grams', 'value')), 180.35);
  assert.equal(await read(chickenRow + ' .item-confirmed', 'checked'), false);
  await click(chickenRow + ' .item-confirmed');
  await attest(true);
  evidence.container_export = await exportSample(mixedPhoto, 'container', mixedSource, [
    {...portions[0], grams: 180.35, method: 'scale_container', readings: [{before_grams: 320.15, after_grams: 500.5}]},
  ]);
  checks.push('container_tare_exports_the_two_entered_readings');

  const removeSteps = [{id: chicken, grams: 440.5}, {id: rice, grams: 320.5}];
  await fillScaleReadings(620.5, removeSteps, 'remove');
  for (const {id} of portions) await click(rowFor(id) + ' .item-confirmed');
  await attest(true);
  evidence.removal_export = await exportSample(mixedPhoto, 'removed-portions', mixedSource, [
    {...portions[0], method: 'plate_scale_remove', readings: [{before_grams: 620.5, after_grams: 440.5}]},
    {...portions[1], method: 'plate_scale_remove', readings: [{before_grams: 440.5, after_grams: 320.5}]},
  ]);
  checks.push('sequential_removal_exports_the_original_decreasing_readings');

  await redrawTestRegion(chicken);
  assert.equal(await read(chickenRow + ' .item-grams', 'value'), '');
  assert.equal(await read(chickenRow + ' .item-confirmed', 'checked'), false);
  assert.equal(await read(rowFor(rice) + ' .item-confirmed', 'checked'), true);
  await attest(true);
  evidence.redrawn_export = await exportSample(mixedPhoto, 'unchanged-portion-after-redraw', mixedSource, [
    {...portions[1], method: 'plate_scale_remove', readings: [{before_grams: 440.5, after_grams: 320.5}]},
  ]);
  checks.push('redrawing_one_region_clears_its_old_measurement_and_preserves_the_other_portion');

  await upload('#annotationFile', legacy);
  await until(find('#annotationStatus') + '.textContent.includes("同一原图并恢复记录") && !busy');
  assert.equal(await read(attested, 'checked'), false);
  for (const {id, grams} of portions) {
    assert.equal(await read(rowFor(id) + ' .item-grams', 'value'), String(grams));
    assert.equal(await read(rowFor(id) + ' .item-confirmed', 'checked'), false);
    assert.equal(await read(rowFor(id) + ' .region-reviewed', 'checked'), true);
    await click(rowFor(id) + ' .item-confirmed');
  }
  await attest(true);
  await expectNoDownload('legacy_annotation_import_restores_grams_without_reviving_scale_readings');

  await fillScaleReadings(base, steps);
  for (const {id} of portions) await click(rowFor(id) + ' .item-confirmed');
  await uploadPhoto(ricePhoto);
  await fillSource(ricePhoto);
  assert.equal(await read(attested, 'checked'), false);
  assert(await evaluate('Array.from(document.querySelectorAll(".item-grams")).every(input => !input.value)'));
  await attest(true);
  await expectNoDownload('changing_the_photo_does_not_reuse_the_previous_scale_evidence');
  const oldRecord = JSON.parse(await readFile(evidence.export, 'utf8'));
  const stale = await evaluate(`
    (async () => {
      const response = await fetch('/api/weighed-photo/validate', {
        method: 'POST',
        headers: {'Content-Type':'application/json', 'X-Food-Token':info.token},
        body: JSON.stringify({record:${JSON.stringify(oldRecord)}, image:await encodedImage(file)}),
      });
      return {status:response.status, body:await response.json()};
    })()
  `);
  assert.equal(stale.status, 400);
  assert.match(stale.body.error, /哈希/);
  checks.push('local_validator_rejects_the_exported_readings_with_different_photo_bytes');

  const matchedRice = await selectNutrition('dfood_000');
  const weightFromPhoto = rowFor(matchedRice) + ' .item-use-photo-weight';
  await until(find(weightFromPhoto + ':enabled:not([hidden])'));
  await click(weightFromPhoto);
  assert.equal(Number(await read(rowFor(matchedRice) + ' .item-grams', 'value')), 146.3);
  await click(rowFor(matchedRice) + ' .item-confirmed');
  await checkRegion(matchedRice);
  await attest(true);
  await expectNoDownload('confirmed_photo_model_grams_do_not_export_as_weighed');

  assert.deepEqual(browser.errors, []);
  evidence.passed = true;
  console.log(JSON.stringify({passed: true, checks}, null, 2));
} catch (error) {
  Object.assign(evidence, {passed: false, error: String(error)});
  await capture(join(output, 'failure.png'), true).catch(() => {});
  throw error;
} finally {
  await browser.close();
  await writeFile(join(output, 'verification.json'), JSON.stringify(evidence, null, 2) + '\n');
}
