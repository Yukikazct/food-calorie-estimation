import assert from 'node:assert/strict';
import {createServer} from 'node:http';
import {mkdtemp, mkdir, readFile, rm, writeFile} from 'node:fs/promises';
import {join, resolve} from 'node:path';
import {tmpdir} from 'node:os';
import {openBrowser} from './browser_client.mjs';

const output = resolve(process.env.FOOD_PERSONAL_OUTPUT || 'runs/fixed_container_reference_v1/personal_browser');
const folder = await mkdtemp(join(tmpdir(), 'food-portion-test-'));
const uploaded = join(folder, 'reference-with-metadata.jpg');
const source = await readFile(resolve('foodcal/static/portion-photos/rice-100.jpg'));
const note = Buffer.from('test-private-location-DO-NOT-KEEP\0');
const tiff = Buffer.alloc(26);
tiff.write('II', 0); tiff.writeUInt16LE(42, 2); tiff.writeUInt32LE(8, 4);
tiff.writeUInt16LE(1, 8); tiff.writeUInt16LE(0x010e, 10); tiff.writeUInt16LE(2, 12);
tiff.writeUInt32LE(note.length, 14); tiff.writeUInt32LE(26, 18);
const exif = Buffer.concat([Buffer.from('Exif\0\0'), tiff, note]);
const marker = Buffer.from([255, 225, 0, 0]); marker.writeUInt16BE(exif.length + 2, 2);
await writeFile(uploaded, Buffer.concat([source.subarray(0, 2), marker, exif, source.subarray(2)]));

const fixture = `<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<link rel="stylesheet" href="/app.css"><body><main><div id="one"></div><div id="two"></div><div id="other"></div></main>
<script src="/personal-portions.js"></script><script>
window.fixtureBusy = false;
for (const [id,foodId,name] of [['one','dfood_015','杂粮饭'],['two','dfood_015','杂粮饭'],['other','other_rice','另一条米饭配方']]) {
  const parent = document.getElementById(id), target = document.createElement('input');
  target.className = 'fixture-grams'; target.type = 'number'; target.value = '12';
  parent.append(target,window.personalPortionGuide({foodId, name, isBusy:() => window.fixtureBusy,
    onApply(grams) { target.value = grams; target.dispatchEvent(new Event('input',{bubbles:true})); }}));
  parent.querySelector('details').open = true;
}
</script></body></html>`;
const js = await readFile(resolve('foodcal/static/personal-portions.js'));
const css = await readFile(resolve('foodcal/static/app.css'));
const server = createServer((req, res) => {
  const responses = {'/':['text/html; charset=utf-8',fixture],'/personal-portions.js':['text/javascript',js],'/app.css':['text/css',css]};
  const item = responses[req.url];
  if (!item) { res.writeHead(404); res.end(); return; }
  res.writeHead(200, {'Content-Type':item[0]}); res.end(item[1]);
});
await new Promise(resolveListen => server.listen(0,'127.0.0.1',resolveListen));
const url = 'http://127.0.0.1:' + server.address().port + '/';
let browser;
try {
  await mkdir(output, {recursive:true});
  browser = await openBrowser(url, {width:390, height:844});
  const {until,evaluate,click,choose,upload,call} = browser;
  const keys = "Object.keys(localStorage).filter(k=>k.startsWith('foodcal_portion_photo_v1/'))";
  const field = suffix => '#one .personal-portion-' + suffix;
  const checks = [];
  function textIs(expression, expected) {
    return until(`(${expression}).includes(${JSON.stringify(expected)})`);
  }
  const message = "document.querySelector('#one .personal-portion-status').textContent";
  await until("document.querySelectorAll('details[open]').length === 3");
  await click(field('save')); await textIs(message,'选择一张');
  await upload(field('file'),uploaded);
  await evaluate("window.originalPhoto = document.querySelector('#one input[type=file]').files[0]");
  await choose(field('grams'),'0','input'); await click(field('save')); await textIs(message,'须大于 0');
  await choose(field('grams'),'125.5','input'); await click(field('save')); await textIs(message,'填写');
  const applyTestFile = (owner='window') => `{
    const w=${owner}; const data=new w.DataTransfer(); data.items.add(originalPhoto);
    w.document.querySelector('#one input[type=file]').files=data.files;
  }`;
  const count = selector => `document.querySelectorAll('${selector} .personal-portion-card').length`;
  await choose(field('vessel'),'15 厘米白碗 <自用>','input');
  await click(field('save')); await until(`${keys}.length === 1 && ${count('#two')} === 1`);
  assert.equal(await evaluate(count('#other')),0);
  assert.equal(await evaluate("document.querySelector('#one .fixture-grams').value"),'12');
  let record = await evaluate(`JSON.parse(localStorage.getItem(${keys}[0]))`);
  assert.deepEqual([record.grams, record.vessel, record.foodId],[125.5,'15 厘米白碗 <自用>','dfood_015']);
  assert(record.photo.length < 75001);
  const compressed = Buffer.from(record.photo.split(',')[1],'base64');
  assert.equal(compressed.indexOf(note),-1); assert.equal(compressed.indexOf(Buffer.from('Exif\0\0')),-1);
  await until("document.querySelector('#one .personal-portion-image').naturalWidth === 360");
  await click(field('use'));
  assert.equal(await evaluate("document.querySelector('#one .fixture-grams').value"),'125.5');
  assert.equal(await evaluate("document.querySelector('#two .fixture-grams').value"),'12');
  await choose('#one .fixture-grams','110','input');
  await evaluate("fixtureBusy=true"); await click(field('use'));
  assert.equal(await evaluate("document.querySelector('#one .fixture-grams').value"),'110');
  checks.push('required_photo_net_weight_and_vessel', 'exif_removed_bounded_browser_thumbnail',
    'exact_recipe_isolation_explicit_apply_and_manual_override');
  await call('Page.reload', {ignoreCache:true});
  await until(`${count('#one')} === 1`);
  assert.equal(await evaluate("document.querySelector('#one .fixture-grams').value"),'12');
  await upload(field('file'),uploaded); await evaluate("window.originalPhoto=document.querySelector('#one input[type=file]').files[0]");
  await call('Runtime.evaluate',{expression:"window.peer=window.open(location.href,'personal-portion-peer');Boolean(peer)",userGesture:true});
  await until("peer?.document.querySelector('#one .personal-portion-grams')");
  await evaluate(applyTestFile('peer'));
  await choose(field('grams'),'144','input'); await choose(field('vessel'),'圆盘甲','input');
  await evaluate(`peer.document.querySelector('#one .personal-portion-grams').value='156';
    peer.document.querySelector('#one .personal-portion-vessel').value='圆盘乙';
    peer.document.querySelector('#one .personal-portion-save').click(); document.querySelector('#one .personal-portion-save').click();`);
  await until(`${keys}.length === 3 && ${count('#one')} === 3 && peer.document.querySelectorAll('#one .personal-portion-card').length === 3`);
  assert.deepEqual(await evaluate(`${keys}.map(k=>JSON.parse(localStorage[k]).grams).sort((a,b)=>a-b)`),[125.5,144,156]);
  await evaluate("Array.from(peer.document.querySelectorAll('#one .personal-portion-card')).find(c=>c.textContent.includes('圆盘乙')).querySelector('.personal-portion-delete').click()");
  await until(`${keys}.length === 2 && ${count('#one')} === 2`);
  assert.equal(await evaluate("document.querySelector('#one .personal-portion-list').textContent.includes('圆盘乙')"),false);
  checks.push('reload_restores_photos_without_applying', 'two_tabs_concurrently_save_then_delete_without_lost_records');
  await evaluate(applyTestFile()); await choose(field('grams'),'89','input'); await choose(field('vessel'),'小盘','input');
  await evaluate(`window.originalSet=Storage.prototype.setItem; Storage.prototype.setItem=function(k,v) {
    if(k.startsWith('foodcal_portion_photo_v1/')) throw new DOMException('No space','QuotaExceededError');
    return originalSet.call(this,k,v); };`);
  await click(field('save')); await textIs(message,'空间已满'); assert.equal(await evaluate(keys+'.length'),2);
  assert.equal(await evaluate("document.querySelector('#one .personal-portion-grams').value"),'89');
  await evaluate("Storage.prototype.setItem=originalSet");
  await click(field('save')); await until(keys+'.length === 3');
  await evaluate(`{const data=new DataTransfer();data.items.add(new File(['bad'], 'bad.jpg', {type:'image/jpeg'}));
    document.querySelector('#one input[type=file]').files=data.files;}`);
  await choose(field('grams'),'99','input'); await choose(field('vessel'),'小盘','input');
  await click(field('save')); await textIs(message,'JPEG'); assert.equal(await evaluate(keys+'.length'),3);
  checks.push('quota_failure_keeps_prior_records_and_allows_retry', 'non_image_with_jpeg_name_rejected');
  for (const amount of [101,102,103,104]) {
    await evaluate(applyTestFile());
    await choose(field('grams'),String(amount),'input'); await choose(field('vessel'),'小盘','input');
    await click(field('save'));
    if (amount <104) await until(keys+'.length === '+(amount-97));
    else await textIs(message,'最多 6 张');
  }
  assert.equal(await evaluate(keys+'.length'),6);
  assert.equal(await evaluate(count('#other')),0);
  checks.push('per_dish_cap_preserves_existing_photos');
  assert.deepEqual(browser.errors,[]);
  await evaluate("peer.close()");
  await writeFile(join(output,'verification.json'),JSON.stringify({passed:true,scope:'Real Chrome, isolated fixture hosting the exact application component',checks},null,2)+'\n');
  console.log(checks);
} finally {
  if (browser) await browser.close();
  await new Promise(done=>server.close(done));
  await rm(folder,{recursive:true,force:true});
}
