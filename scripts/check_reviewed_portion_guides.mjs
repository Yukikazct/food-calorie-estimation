import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {mkdir, readFile, writeFile} from 'node:fs/promises';
import {join, resolve} from 'node:path';
import {openBrowser} from './browser_client.mjs';

const base = process.env.FOOD_APP_URL || 'http://127.0.0.1:8780/';
const output = resolve(process.argv[2]);
await mkdir(output, {recursive: true});
const catalog = await (await fetch(new URL('portion-photos/catalog.json', base))).json();
const dishes = [];
for (const entry of catalog.references) {
  const guide = await (await fetch(new URL(entry.url, base))).json();
  if (guide.preparation_method !== 'reviewed_mixed_plate_v1') continue;
  for (const photo of guide.photos) {
    const image = await fetch(new URL(photo.url, base));
    assert.equal(image.status, 200);
    assert.equal(createHash('sha256').update(Buffer.from(await image.arrayBuffer())).digest('hex'), photo.sha256);
  }
  dishes.push(guide);
}
assert(dishes.length >= 2);
const density = JSON.parse(await readFile('data/processed/chinese_portions_v2/menu.json', 'utf8'));
const browser = await openBrowser(base, {width: 390, height: 844});
const {evaluate, choose, click, until} = browser;
const node = sel => 'document.querySelector(' + JSON.stringify(sel) + ')';
async function pick(scope, dish) {
  await click(scope + ' .chinese-menu-search summary');
  await choose(scope + ' .menu-query', dish.name, 'input');
  await click(scope + ' .menu-choose');
  await click(scope + ' .portion-photos summary');
  const panel = scope + ' .portion-photos';
  await until(`${node(panel)}.querySelectorAll('.portion-photo-use:enabled').length === ${dish.photos.length}`);
  const visible = await evaluate(`Array.from(${node(panel)}.querySelectorAll('img'), e => [e.naturalWidth, e.naturalHeight, e.alt])`);
  assert(visible.every(([w,h,alt]) => w === 360 && h === 360 && alt.includes(dish.name)));
  assert((await evaluate(node(panel) + '.textContent')).includes(dish.selection_hint));
  return panel;
}
try {
  await until('typeof info !== "undefined" && info?.portion_photo_guides?.dfood_042 && !busy');
  await choose('#mode', 'single');
  for (const dish of dishes) {
    const panel = await pick('#singleMenu', dish);
    assert.equal(await evaluate(node('#food') + '.value'), dish.class_name);
    assert.equal(await evaluate(node('#grams') + '.value'), '');
    const grams = dish.photos[0].grams;
    await click(panel + ` [data-grams="${grams}"]`);
    assert.equal(Number(await evaluate(node('#grams') + '.value')), grams);
  }
  await choose('#mode', 'multi');
  await click('#addManualItem');
  await click('#addManualItem');
  const selected = [];
  for (const [i,id] of ['dfood_042','dfood_043'].entries()) {
    const dish = dishes.find(d => d.class_name === id);
    const row = `.meal-item:nth-child(${i+1})`;
    const panel = await pick(row, dish);
    const choice = dish.photos[0];
    await click(panel + ` [data-grams="${choice.grams}"]`);
    assert.equal(await evaluate(node(row + ' .item-confirmed') + '.checked'), false);
    await click(row + ' .item-confirmed');
    const per100 = density.find(d => d.id === Number(id.slice(6))).kcal_per_100g;
    selected.push({name: dish.name, grams: choice.grams, reference_kcal_per_100g: per100});
    if (i === 0) {
      await evaluate(node(panel) + '.scrollIntoView({block:"center"})');
      await browser.capture(join(output, 'reviewed-cabbage-mobile.png'));
    }
  }
  await click('#estimateMeal');
  await until('!busy && document.querySelector("#mealResult").textContent.includes("合计")');
  const total = selected.reduce((s,d) => s + d.grams * d.reference_kcal_per_100g/100, 0);
  const shown = await evaluate(node('#mealResult') + '.textContent');
  const numerical = Number(shown.match(/[0-9]+(?:\.[0-9]+)?/)[0]);
  assert(Math.abs(numerical-total) <= .051, `${shown} ≠ ${total}`);
  assert.equal(await evaluate('document.documentElement.scrollWidth <= innerWidth'), true);
  assert.equal(browser.errors.length, 0);
  const report = {guides: dishes.length, photos:dishes.reduce((s,d) => s+d.photos.length,0), selected,
    shown_total:shown, source_calculation: total, each_row_required_confirmation:true};
  await writeFile(join(output,'verification.json'), JSON.stringify(report,null,2)+'\n');
  console.log(report);
} finally {
  await browser.close();
}
