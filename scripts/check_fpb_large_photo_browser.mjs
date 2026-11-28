import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {mkdir, mkdtemp, readFile, writeFile} from 'node:fs/promises';
import {basename, join, resolve} from 'node:path';
import {openBrowser, pause} from './browser_client.mjs';

const input = resolve(process.env.FOOD_LARGE_PHOTO_PLAN || 'runs/fpb_large_photo_upload_v1/plan.json');
const output = resolve(process.argv[2] || 'runs/fpb_large_photo_upload_v1/desktop_opt_in');
const url = process.env.FOOD_APP_URL || 'http://127.0.0.1:8780/';
const plan = JSON.parse(await readFile(input, 'utf8'));
const fixtures = plan.arms.development_rejected;
assert.equal(fixtures.length, 12);
await mkdir(output, {recursive: true});
const downloads = await mkdtemp(join(output, 'downloads-'));
const browser = await openBrowser(url, {width: 1440, height: 900, downloadPath: downloads});
const {capture, choose, click, errors, evaluate, until, upload} = browser;
const node = selector => 'document.querySelector(' + JSON.stringify(selector) + ')';
const prop = (selector, key) => evaluate(node(selector) + '.' + key);
const screenshot = name => capture(join(output, name + '.png'));
const action = '#oversizedPhotoAction';
const confirm = '#resizeOversizedPhoto';
const cancel = '#cancelOversizedPhoto';
const status = '#oversizedPhotoStatus';
const original = resolve('data/raw/fpb_instance_mass_v2/398ee1af52ffcb09dc01.jpg');
const appliedId = 'ingredient_fdc_170567';
const evidence = [];
let downloadIdentity;
let confirmedCalories;
async function readDownload(name) {
  const path = join(downloads, name);
  for (let attempt = 0; attempt < 50; attempt++) {
    try { return await readFile(path); }
    catch (error) { if (error.code !== 'ENOENT') throw error; }
    await pause(100);
  }
  throw Error(`Download was not saved: ${name}`);
}
const snapshot = () => evaluate(`({
  name:file?.name, size:file?.size, imageReady, uploadGeneration, revision,
  preview:document.querySelector('#preview').src,
  rows:items.map(({id,className,grams,confirmed})=>({id,className,grams,confirmed})),
  total:document.querySelector('#mealResult').textContent,
  requests:window.fpbResizeRequests.length,
})`);
const ready = filename => until(`file?.name === ${JSON.stringify(filename)}
  && imageReady && !busy && !detecting && !pendingDetection
  && lastDetectionMetadata?.method === 'fpb_portions'`, 95000);
const waitForPending = () => until(`!${node(action)}.hidden && !${node(confirm)}.disabled && !${node(cancel)}.disabled`, 20000);
const activate = async fixture => {
  const path = resolve(fixture.path);
  const actual = createHash('sha256').update(await readFile(path)).digest('hex');
  assert.equal(actual, fixture.sha256);
  assert(fixture.original_dimensions[0] * fixture.original_dimensions[1] > 20_000_000);
  await upload('#photo', path);
  await waitForPending();
  return path;
};

try {
  await until("typeof info !== 'undefined' && info?.instance_mass_model?.fpb_menu_available && !busy");
  const implementation = await evaluate('info.instance.implementation_sha256');
  const fpbAssets = await evaluate(`Object.fromEntries(Object.entries(info.instance.auxiliary_assets)
    .filter(([name]) => name.startsWith('fpb_')))`);
  await evaluate(`{
    window.fpbResizeRequests = [];
    window.fpbResizeDigest = async buffer => Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256', buffer)),
      byte => byte.toString(16).padStart(2, '0')).join('');
    const fetchBefore = window.fetch;
    window.fetch = async (input, init) => {
      if (new URL(input, location.href).pathname === '/api/detect') {
        const bytes = Uint8Array.fromBase64(JSON.parse(init.body).image);
        window.fpbResizeRequests.push({bytes:bytes.length, sha256:await window.fpbResizeDigest(bytes)});
      }
      return fetchBefore(input, init);
    };
  }`);
  await choose('#recognitionProfile', 'open_food');
  await choose('#mode', 'multi');
  await choose('#openDetector', 'fpb_portions');
  await upload('#photo', original);
  await ready(basename(original));
  const originalBytes = await readFile(original);
  assert.deepEqual(await evaluate('window.fpbResizeRequests.at(-1)'), {
    bytes: originalBytes.length,
    sha256: createHash('sha256').update(originalBytes).digest('hex'),
  });

  const adopt = '.matched-source-use[data-food=' + JSON.stringify(appliedId) + ']';
  const itemId = await evaluate(node(adopt) + ".closest('.meal-item').dataset.id");
  const row = '.meal-item[data-id=' + JSON.stringify(itemId) + ']';
  await click(adopt);
  await choose(row + ' .item-grams', '23.75', 'input');
  await click(row + ' .item-confirmed');
  await click('#estimateMeal');
  await until(`!busy && ${node('#mealResult')}.textContent.includes('部分合计 137.5 千卡')`);
  const existing = await snapshot();
  assert(existing.rows.some(item => item.className === appliedId && item.grams === '23.75' && item.confirmed));

  await activate(fixtures[0]);
  assert.deepEqual(await snapshot(), existing);
  const pendingText = await prop(status, 'textContent');
  assert(pendingText.trim());
  await evaluate(node(action) + '.scrollIntoView({block:"center"})');
  await screenshot('prior-meal-while-resize-pending');
  await click(cancel);
  await until(node(action) + '.hidden');
  assert.deepEqual(await snapshot(), existing);

  for (const [index, fixture] of fixtures.entries()) {
    const prior = await snapshot();
    const path = await activate(fixture);
    assert.deepEqual(await snapshot(), prior);
    assert.equal(await prop(action, 'hidden'), false);
    await click(confirm);
    await until(`file?.name.endsWith('-resized.jpg') && uploadGeneration === ${prior.uploadGeneration + 1}
      && imageReady && !busy && !detecting && !pendingDetection
      && lastDetectionMetadata?.method === 'fpb_portions'`, 95000);
    assert.equal(await prop(action, 'hidden'), true);
    const name = await evaluate('file.name');
    const size = await evaluate('file.size');
    const dimensions = await evaluate(`{
      const preview = ${node('#preview')};
      [preview.naturalWidth, preview.naturalHeight];
    }`);
    assert.notEqual(name, basename(path));
    assert.equal(await evaluate('file.type'), 'image/jpeg');
    assert.equal(await evaluate(node('#photo') + '.files[0]?.name'), name);
    assert(size > 0 && size <= 8_000_000);
    assert(Math.max(...dimensions) <= 4096);
    assert(dimensions[0] * dimensions[1] <= 20_000_000);
    const [expectedWidth, expectedHeight] = fixture.original_dimensions;
    assert(Math.abs(dimensions[0] / dimensions[1] - expectedWidth / expectedHeight) < .001);
    const current = await snapshot();
    assert.equal(current.requests, prior.requests + 1);
    const resizedSha256 = await evaluate('file.arrayBuffer().then(window.fpbResizeDigest)');
    assert.notEqual(resizedSha256, fixture.sha256);
    assert.deepEqual(await evaluate('window.fpbResizeRequests.at(-1)'), {bytes:size, sha256:resizedSha256});
    assert.equal(current.total, '');
    assert(current.rows.length > 0, `No FPB candidates for ${fixture.photo}`);
    assert(current.rows.every(item => !item.grams && !item.confirmed));
    const candidates = await evaluate(`items.flatMap(item => item.regions.map(region => ({
      class:region.massEstimate?.source_class ?? region.detectedClass,
      source_class_id:region.original.source_class_id, bbox:region.original.bbox, polygon:region.original.polygon,
      fusedGrams:region.massEstimate?.estimated_g ?? null,
    })))`);
    if (index === 0) {
      await evaluate(node('.meal-item') + '.scrollIntoView({block:"center"})');
      await screenshot('resized-photo-unconfirmed-candidates');
      const download = '#downloadResizedPhoto';
      assert.equal(await prop(download, 'hidden'), false);
      assert.equal(await prop(download, 'href'), current.preview);
      assert.equal(await prop(download, 'download'), name);
      await click(download);
      const downloaded = await readDownload(name);
      assert.equal(downloaded.length, size);
      assert.equal(createHash('sha256').update(downloaded).digest('hex'), resizedSha256);

      await evaluate(node('#annotationForm') + '.open = true');
      await click('#exportAnnotation');
      await until(`!busy && ${node('#annotationStatus')}.textContent.includes('导出草稿')`);
      assert.match(await prop('#annotationStatus', 'textContent'), /保留识别所用的缩小图/);
      const reviewName = `food-review-${resizedSha256.slice(0, 12)}.json`;
      const review = JSON.parse(await readDownload(reviewName));
      assert.deepEqual(review.image, {filename:name, sha256:resizedSha256, width:dimensions[0], height:dimensions[1]});
      assert(review.portions.every(portion => portion.grams === null && !portion.nutrition_confirmed));
      await upload('#annotationFile', join(downloads, reviewName));
      await until(`!busy && ${node('#annotationStatus')}.textContent.includes('恢复记录')`);
      downloadIdentity = {jpeg:name, review:reviewName, image:review.image, importPassed:true};

      const dish = '.meal-item:first-child';
      const source = 'ingredient_fdc_170379';
      assert.equal(candidates[0].class, 'broccoli');
      await click(`${dish} .ingredient-portion-choice[data-food="${source}"]`);
      assert.equal(await prop(dish + ' .item-food', 'value'), source);
      await choose(dish + ' .item-grams', '100', 'input');
      assert.equal(await prop(dish + ' .item-confirmed', 'checked'), false);
      await click('#estimateMeal');
      assert.equal(await prop('#mealResult', 'textContent'), '');
      await click(dish + ' .item-confirmed');
      await click('#estimateMeal');
      const total = await until(`!busy && ${node('#mealResult')}.textContent.includes('千卡') && ${node('#mealResult')}.textContent`);
      assert.equal(total, '合计 34.0 千卡');
      confirmedCalories = {source, testEnteredGrams:100, kcalPer100g:34, total};
    }
    evidence.push({
      source: fixture.photo, source_sha256: fixture.sha256, resized_sha256: resizedSha256, name, bytes: size,
      original: fixture.original_dimensions, dimensions, candidates,
    });
  }
  const prior = await snapshot();
  await activate(fixtures[0]);
  assert.deepEqual(await snapshot(), prior);
  await upload('#photo', original);
  await ready(basename(original));
  assert.equal(await prop(action, 'hidden'), true);
  assert.equal(await prop('#downloadResizedPhoto', 'hidden'), true);
  assert.equal((await snapshot()).requests, prior.requests + 1);
  assert.equal(await evaluate('file.name'), basename(original));
  assert.deepEqual(errors, []);
  await writeFile(join(output, 'verification.json'), JSON.stringify({
    viewport: [1440, 900], implementation, fpbAssets, pendingText,
    pendingAndCancelPreservePriorMeal: true, ordinaryUploadReplacesPendingCandidate: true,
    eachOptInSendsResizedBytesOnly: true, suggestedGramsRequireConfirmation: true,
    downloadIdentity, confirmedCalories,
    scope: 'Live PC flow on FPB development fixtures. Candidate counts and values are functional evidence.',
    fixtures: evidence,
  }, null, 2) + '\n');
  console.log('Verified local opt-in resize for', evidence.length, 'large photos on desktop.');
} catch (error) {
  await screenshot('unexpected').catch(() => {});
  throw error;
} finally {
  await browser.close();
}
