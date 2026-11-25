import assert from 'node:assert/strict';
import {mkdir, readFile, readdir, writeFile} from 'node:fs/promises';
import {join, resolve} from 'node:path';
import {openBrowser, pause} from './browser_client.mjs';

const output = resolve(process.env.FOOD_BACKUP_UI_OUTPUT || 'runs/meal_log_backup_20261125');
const downloads = join(output, 'downloads');
await mkdir(downloads, {recursive:true});
const browser = await openBrowser(process.env.FOOD_APP_URL || 'http://127.0.0.1:18780/',
  {width:1200, height:1200, downloadPath:downloads, chromeArgs:['--no-sandbox']});
const {click, evaluate, until, upload, capture, errors} = browser;
const q = selector => 'document.querySelector(' + JSON.stringify(selector) + ')';
const ready = () => until("document.readyState === 'complete' && typeof info !== 'undefined' && info?.token && window.mealLogBackup && !busy");
const stored = "JSON.parse(localStorage.getItem('foodcal_meals_v1') || '[]')";
const checks = [];

const seed = `(() => {
  const pad = value => String(value).padStart(2, '0');
  const key = date => date.getFullYear() + '-' + pad(date.getMonth() + 1) + '-' + pad(date.getDate());
  const now = new Date();
  const day = offset => { const date = new Date(now.getFullYear(), now.getMonth(), now.getDate() - offset, 12); return date; };
  const item = (grams, low, high) => ({class_name:'pizza', name:'披萨', grams, kcal_low:low, kcal_high:high});
  const entry = (id, offset, hour, low, high) => { const date = day(offset); const at = new Date(date.getFullYear(), date.getMonth(), date.getDate(), hour, 0);
    return {id, date:key(date), at:at.toISOString(), meal_type:'lunch', kcal_low:low, kcal_high:high, items:[item(low / 2.5, low, high)]}; };
  const entries = [
    entry('seed-today-1', 0, 12, 300, 350),
    entry('seed-today-2', 0, 18, 200, 250),
    entry('seed-yesterday', 1, 12, 150, 180),
  ];
  localStorage.setItem('foodcal_meals_v1', JSON.stringify(entries));
  return entries.length;
})()`;

async function downloadFile() {
  for (let attempt = 0; attempt < 100; attempt += 1) {
    const names = (await readdir(downloads)).filter(name => name.endsWith('.json'));
    if (names.length) return join(downloads, names[0]);
    await pause(100);
  }
  throw Error('导出文件未下载');
}

try {
  await ready();
  assert.equal(await evaluate(seed), 3);
  await evaluate('location.reload()');
  await ready();
  await click('#mealLog > summary');
  await until(q('#mealLog') + '.open');
  const weekSummary = await evaluate(q('#mealLogWeekSummary') + '.textContent');
  assert.match(weekSummary, /2 天记录、共 3 餐/);
  assert.match(weekSummary, /650\.0–780\.0 千卡/);
  assert.equal(await evaluate(q('#mealLogWeekList') + '.children.length'), 7);
  const dayText = await evaluate("[...document.querySelectorAll('#mealLogWeekList li')][5].textContent");
  assert.match(dayText, /1 餐 · 150\.0–180\.0 千卡/);
  assert.match(await evaluate("[...document.querySelectorAll('#mealLogWeekList li')][6].textContent"), /2 餐 · 500\.0–600\.0 千卡/);
  checks.push('seven_day_review_totals_per_day_and_empty_days');

  await click('#exportMealLog');
  const file = await downloadFile();
  const backup = JSON.parse(await readFile(file, 'utf8'));
  assert.equal(backup.format, 'foodcal-meal-log-backup');
  assert.equal(backup.version, 1);
  assert.equal(backup.entries.length, 3);
  assert.ok(Number.isFinite(Date.parse(backup.exported_at)));
  assert.deepEqual(backup.entries.map(entry => entry.id).sort(), ['seed-today-1', 'seed-today-2', 'seed-yesterday']);
  checks.push('export_writes_versioned_json_with_all_local_entries');

  const rejected = await evaluate("window.mealLogBackup.parse('{\"format\":\"other\"}')");
  assert.match(rejected.error, /不是本应用/);
  const merge = await evaluate(`(() => {
    const payload = ${JSON.stringify(backup)};
    payload.entries.push({...payload.entries[0]});
    payload.entries.push({id:'new-one', date:payload.entries[0].date, at:new Date().toISOString(), kcal_low:100, kcal_high:120, items:[]});
    return window.mealLogBackup.merge(JSON.parse(localStorage.getItem('foodcal_meals_v1')), payload.entries);
  })()`);
  assert.equal(merge.added.length, 1);
  assert.equal(merge.duplicates, 3);
  assert.equal(merge.entries.length, 4);
  checks.push('merge_skips_duplicate_ids_and_rejects_unknown_format');

  const capped = await evaluate(`(() => {
    const base = Array.from({length:200}, (_, index) => ({id:'cap-' + index, date:'2026-01-01',
      at:new Date(2026, 0, 1, 0, index).toISOString(), kcal_low:100, kcal_high:120, items:[]}));
    const extra = {id:'cap-new', date:'2026-01-02', at:new Date(2026, 0, 2).toISOString(), kcal_low:100, kcal_high:120, items:[]};
    const result = window.mealLogBackup.merge(base, [extra]);
    return {added:result.added.length, overflow:result.overflow, entries:result.entries.length};
  })()`);
  assert.deepEqual(capped, {added:0, overflow:1, entries:200});
  checks.push('merge_enforces_200_entry_cap_and_reports_overflow');

  const imported = {
    format:'foodcal-meal-log-backup', version:1, exported_at:new Date().toISOString(),
    entries:[
      {...backup.entries[0]},
      {id:'import-new', date:backup.entries[0].date, at:new Date().toISOString(), meal_type:'dinner',
        kcal_low:100, kcal_high:120, items:[{class_name:'pizza', name:'披萨', grams:40, kcal_low:100, kcal_high:120}]},
    ],
  };
  const importPath = join(output, 'import.json');
  await writeFile(importPath, JSON.stringify(imported));
  await upload('#mealLogBackupFile', importPath);
  await evaluate(q('#mealLogBackupFile') + ".dispatchEvent(new Event('change', {bubbles:true}))");
  await until('!' + q('#mealLogImportPreview') + '.hidden');
  const preview = await evaluate(q('#mealLogImportSummary') + '.textContent');
  assert.match(preview, /可新增 1 餐/);
  assert.match(preview, /跳过 1 餐/);
  await click('#mealLogImportConfirm');
  await until("document.querySelector('#mealLogStatus').textContent.includes('已导入 1 餐')");
  assert.equal(await evaluate(stored + '.length'), 4);
  assert.match(await evaluate(q('#mealLogWeekSummary') + '.textContent'), /共 4 餐/);
  assert.match(await evaluate(q('#mealLogWeekSummary') + '.textContent'), /750\.0–900\.0 千卡/);
  assert.match(await evaluate(q('#mealLogStatus') + '.textContent'), /跳过 1 餐/);
  checks.push('import_preview_confirms_then_adds_only_new_entries');

  const badPath = join(output, 'invalid.json');
  await writeFile(badPath, JSON.stringify({format:'foodcal-meal-log-backup', version:1, entries:[{id:1}]}));
  await upload('#mealLogBackupFile', badPath);
  await evaluate(q('#mealLogBackupFile') + ".dispatchEvent(new Event('change', {bubbles:true}))");
  await until(q('#mealLogStatus') + ".textContent.includes('没有可用')");
  assert.ok(await evaluate(q('#mealLogImportPreview') + '.hidden'));
  assert.equal(await evaluate(stored + '.length'), 4);
  checks.push('invalid_backup_is_refused_without_changing_local_records');

  await capture(join(output, 'weekly_review.png'));
  assert.equal(errors.length, 0, '浏览器出现未捕获异常');
  await writeFile(join(output, 'verification.json'), JSON.stringify({app:process.env.FOOD_APP_URL || 'http://127.0.0.1:18780/',
    checks, exported:file, weekSummary, browser_errors:errors.map(error => error.text)}, null, 2));
  console.log(JSON.stringify({ok:true, checks}, null, 2));
} finally {
  await browser.close();
}