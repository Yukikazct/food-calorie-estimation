import assert from 'node:assert/strict';
import {mkdir, readFile, writeFile} from 'node:fs/promises';
import {resolve, join} from 'node:path';
import {openBrowser} from './browser_client.mjs';

// The first official test image in the manifest, also evaluated by the native DPF replay.
const output = resolve(process.env.FOOD_DPF_OUTPUT || 'runs/direct_mass_models_v1/dpf_browser');
const url = process.env.FOOD_APP_URL || 'http://127.0.0.1:8780/';
const manifest = await readFile('data/processed/nutrition5k_mass_v1/manifest.csv', 'utf8');
const [id, path, actual] = manifest.split(/\r?\n/).slice(1).map(line => line.split(','))
  .find(row => row[3] === 'test' && row[4] === 'test');
const reference = (await readFile('runs/direct_mass_models_v1/external/dpf_native/predictions.jsonl', 'utf8'))
  .trim().split('\n').map(line => JSON.parse(line)).find(row => row.id === id);
assert.equal(reference.actual, Number(actual));
await mkdir(output, {recursive:true});
const browser = await openBrowser(url, {width:390, height:844});
const {click, upload, until, evaluate, choose} = browser;
try {
  await until("!document.querySelector('#estimateDpfMass').hidden");
  await choose('#mode', 'single');
  await upload('#photo', resolve(path));
  await until("!document.querySelector('#estimateDpfMass').disabled", 90000);
  await evaluate("document.querySelector('#weightResearch').open = true");
  // Preserve an independently entered portion as well as the unconfirmed nutrition state.
  await choose('#grams', '83', 'input');
  const form = () => evaluate(`({
    dish: document.querySelector('#food').value, grams: document.querySelector('#grams').value,
    calories: document.querySelector('#result').textContent, diary: JSON.stringify(localStorage)
  })`);
  const before = await form();
  assert.equal(before.grams, '83');
  await click('#estimateDpfMass');
  await until("document.querySelector('#massResult').textContent && document.querySelector('#massStatus').textContent.includes('DPF-Nutrition')", 90000);
  const displayed = await evaluate("document.querySelector('#massResult').textContent");
  assert.equal(displayed, '整餐约 ' + Math.round(reference.dpf) + ' 克');
  assert.deepEqual(await form(), before);
  await click('#dpfEvidence summary');
  const scores = await evaluate("document.querySelector('#dpfScores').textContent");
  for (const value of ['30.56', '106.02', '615.26']) assert(scores.includes(value));
  const source = await evaluate("document.querySelector('#dpfSource').href");
  assert(source.startsWith('https://huggingface.co/T0MYYY/dpf-nutrition/'));
  assert(await evaluate("document.documentElement.scrollWidth <= innerWidth + 1"));
  await evaluate("document.querySelector('#massCard').scrollIntoView()");
  await browser.capture(join(output, 'mobile.png'));
  await upload('#photo', resolve('foodcal/static/meal-example.jpg'));
  await until("document.querySelector('#uploadStatus').textContent.includes('meal-example.jpg') && !document.querySelector('#massResult').textContent && !document.querySelector('#estimateDpfMass').disabled");
  assert.equal(await evaluate("document.querySelector('#massResult').textContent"), '');
  assert.deepEqual(browser.errors, []);
  await writeFile(join(output,'verification.json'), JSON.stringify({
    image:id, weighed_grams:Number(actual), reference_model_grams:reference.dpf, displayed, scores, source,
    manual_grams_retained:before.grams, confirmed_calories:before.calories, diary_untouched:true,
    replacement_clears_previous:true, viewport:390,
  }, null, 2)+'\n');
  console.log(id, displayed);
} finally {
  await browser.close();
}
