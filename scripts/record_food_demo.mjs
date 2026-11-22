// Record actual local Chrome screens. No synthetic predictions or model output edits.
// The validation example is a development demonstration, not an independent test.
import {mkdir, readFile, writeFile} from 'node:fs/promises';
import {resolve, join} from 'node:path';
import {createHash} from 'node:crypto';
import assert from 'node:assert/strict';
import {openBrowser, pause} from './browser_client.mjs';

const output = resolve(process.env.FOOD_DEMO_OUTPUT || 'runs/delivery_demo_v1');
await mkdir(output); await mkdir(join(output, 'frames')); await mkdir(join(output, 'downloads'));
const example = JSON.parse(await readFile('runs/overlap_validation/verification.json', 'utf8')).real_example.source;
const imagePath = resolve('data/processed/food101_10', example.image_path);
assert.equal(example.split, 'val'); assert.equal(example.source_split, 'train');
assert.equal(createHash('sha256').update(await readFile(imagePath)).digest('hex'), example.sha256);
const browser = await openBrowser(process.env.FOOD_APP_URL || 'http://127.0.0.1:8780/', {downloadPath: join(output, 'downloads')});
const {evaluate: ev, click, choose, until, upload, capture} = browser;
let recording = false, recorder, caption = '', started;
const frames = [], chapters = [];
async function chapter(text, seconds = 15) {
  caption = text; chapters.push({seconds: (Date.now() - started) / 1000, caption});
  console.log(text); await pause(seconds * 1000);
}
try {
  await until("document.querySelector('#food')?.options.length===11");
  started = Date.now(); recording = true;
  recorder = (async () => {
    while (recording) {
      const filename = `frames/${String(frames.length).padStart(5, '0')}.png`;
      const seconds = (Date.now() - started) / 1000;
      await capture(join(output, filename)); frames.push({filename, seconds, caption});
      await pause(700);
    }
  })();
  await chapter('Local food recognition: trained 10-class classifier + external pretrained detector. No image leaves this computer.', 15);
  await upload('#photo', imagePath);
  await until("document.querySelectorAll('.meal-item').length===4&&!document.querySelector('#photo').disabled", 60000);
  await ev('window.scrollTo(0,200)');
  await chapter('Upload automatically locates three waffle pieces and ice cream. This is a Food-101 validation/development example.', 16);
  assert.equal(await ev("document.querySelector('.item-food').value"), '');
  await ev("document.querySelector('.item-review').scrollIntoView({block:'center'})");
  await chapter('The first region has conflicting predictions: waffle versus fries. The user must explicitly choose the actual food.', 15);
  await ev("for(const row of document.querySelectorAll('.meal-item')){const input=row.querySelector('.item-food');input.value=row.querySelector('.item-detection-note').textContent.includes('冰淇淋')?'ice_cream':'waffles';input.dispatchEvent(new Event('change',{bubbles:true}));if(input.value==='waffles')row.querySelector('.item-merge-select').click();}");
  await click('#mergeItems');
  assert.equal(await ev("document.querySelectorAll('.meal-item').length"), 2);
  assert.equal(await ev("document.querySelectorAll('#regionCanvas polygon').length"), 4);
  await ev('window.scrollTo(0,200)');
  await chapter('Three visible waffle regions now belong to ONE portion. All boxes stay visible; old gram values are cleared.', 16);
  await choose('.meal-item:nth-child(1) .item-food', 'waffles');
  await choose('.meal-item:nth-child(1) .item-grams', '100', 'input'); await click('.meal-item:nth-child(1) .item-confirmed');
  await choose('.meal-item:nth-child(2) .item-food', 'ice_cream');
  await choose('.meal-item:nth-child(2) .item-grams', '80', 'input'); await click('.meal-item:nth-child(2) .item-confirmed');
  await click('#estimateMeal');
  await until("document.querySelector('#mealResult').textContent.includes('435.0')");
  await ev("document.querySelector('#mealResult').scrollIntoView({block:'center'})");
  await chapter('Demonstration inputs: 100 g waffles + 80 g ice cream = 435.0-511.2 kcal from sourced references. Grams are NOT inferred.', 18);
  await choose('.meal-item:nth-child(2) .item-food', '__excluded__');
  await choose('.meal-item:nth-child(2) .item-exclusion-reason', 'uncertain');
  await click('#estimateMeal'); await until("document.querySelector('#mealResult').textContent.includes('部分合计')");
  await ev("document.querySelector('#mealResult').scrollIntoView({block:'center'})");
  await chapter('If a food cannot be confirmed, keep it as unestimated. Only the known portion is totaled; unknown food is not zero kcal.', 16);
  await ev("document.querySelector('#annotationForm').open=true;document.querySelector('#annotationForm').scrollIntoView({block:'start'})");
  await choose('#annotationDataset', 'Food-101', 'input');
  await choose('#annotationReference', example.sample_id, 'input');
  await choose('#annotationGroup', 'food101_' + example.sha256, 'input');
  await choose('#annotationPermission', 'Food-101 scientific research use; original owners retain image rights', 'input');
  await choose('#annotationSplit', 'val'); await choose('#annotationDomain', 'public');
  await chapter('Correction records keep original predictions, source, image hash and portion groups. Region review is separate from calorie confirmation.', 16);
  await click('#exportAnnotation');
  await until("document.querySelector('#annotationStatus').textContent.includes('导出草稿')");
  await ev("document.querySelector('#annotationStatus').scrollIntoView({block:'center'})");
  await chapter('Exported as an UNREVIEWED draft. Real canteen data and independent detection evaluation remain pending; no new accuracy is claimed.', 15);
  assert.deepEqual(browser.errors, []);
  recording = false; await recorder;
  await writeFile(join(output, 'recording.json'), JSON.stringify({completed: true, duration_seconds: (Date.now() - started) / 1000,
    source: example, frames, chapters, scope: 'Actual browser screenshots in wall-clock order, resampled only when encoding video. No predicted boxes or results fabricated. Entered grams are demonstration values.'}, null, 2) + '\n');
  console.log(`Captured ${frames.length} frames to ${output}`);
} finally {recording = false; if (recorder) await recorder; await browser.close();}
