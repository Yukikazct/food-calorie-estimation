import assert from 'node:assert/strict';
import {mkdir, readFile, writeFile} from 'node:fs/promises';
import {join, resolve} from 'node:path';
import {openBrowser} from './browser_client.mjs';

const read = async path => JSON.parse(await readFile(path, 'utf8'));
const directory = resolve(process.env.FOOD_REGIONAL_OUTPUT || 'runs/setup/regional_dish_browser');
const url = process.env.FOOD_APP_URL || 'http://127.0.0.1:8780/';
const dishes = await read('data/regional_dishes.json');
await mkdir(directory, {recursive:true});
const {token, regional_dish_lookup:lookup} = await (await fetch(new URL('/api/info',url))).json();
assert.equal(lookup.ready,true);
const gallery = lookup.model_version === 2;
let photos;
if (gallery) {
  const evidence = await read('runs/regional_dishes_v2/export_verification.json');
  photos = evidence.checked.development.map(photo => ({...photo,dish:photo.truth}));
} else {
  const scores = new Map((await read('runs/chinese_portion_study_v1/regional/development_scores.json')).map(p => [p.page,p]));
  const config = await read('models/regional-menu/config.json');
  photos = (await read('data/processed/regional_dishes_commons/photos.json')).filter(p => p.split === 'development');
  photos = photos.map(photo => {
    const row = scores.get(photo.page);
    const ranked = row.clip.map((value,i) => ({i,score:value + config.strength*Math.log1p(10*row.specialist[i])}))
      .sort((a,b) => b.score-a.score);
    const candidates = ranked[0].score-ranked[1].score >= config.margin ? ranked.slice(0,3).map(({i}) => dishes[i].name) : [];
    return {...photo,candidates};
  });
}
if (process.env.FOOD_REGIONAL_SMOKE) {
  const pages = gallery ? [112874946,185818492,155366451] : [152065122,202267826];
  photos = photos.filter(p => pages.includes(p.page));
}
const api = [];
for (const photo of photos) {
  const expected = photo.candidates.map(name => {
    const dish = dishes.find(d => d.name === name);
    return {name,aliases:dish.aliases || []};
  });
  const response = await fetch(new URL('/api/lookup-regional-dish',url), {method:'POST',
    headers:{'Content-Type':'application/json','X-Food-Token':token}, body:JSON.stringify({image:(await readFile(photo.path)).toString('base64')})});
  assert.equal(response.status,200);
  const result = await response.json();
  assert.deepEqual(result,{target_scope:'dominant_regional_dish',candidates:expected},`Photo ${photo.page}`);
  api.push({page:photo.page, candidates:expected.map(dish => dish.name)});
}
const browser = await openBrowser(url);
const {until, evaluate, click, choose, upload} = browser;
const names = () => evaluate("Array.from(document.querySelectorAll('#regionalCandidates .regional-name'), e => e.textContent)");
const contents = selector => evaluate(`document.querySelector(${JSON.stringify(selector)}).textContent`);
const analyze = async photo => {
  await upload('#photo',resolve(photo.path));
  await until("!document.querySelector('#lookupRegional').disabled",90000);
  assert.deepEqual(await names(),[]);
  await click('#lookupRegional');
  await until("!document.querySelector('#lookupRegional').disabled",90000);
};
try {
  await until("!document.querySelector('#regionalCard').hidden");
  await choose('#mode','single');
  await choose('#recognitionProfile','chinese');
  const dimSum = photos.find(p => p.dish === '小笼包' && api.find(r => r.page === p.page).candidates[0] === p.dish);
  const control = photos.find(p => !p.dish && !api.find(r => r.page === p.page).candidates.length);
  await analyze(dimSum);
  assert.deepEqual(await names(),api.find(r => r.page === dimSum.page).candidates);
  await click('#regionalCandidates .regional-review');
  assert.equal(await evaluate("document.querySelector('#singleMenu .menu-query').value"),'小笼包');
  assert.equal(await evaluate("document.querySelector('#food').value"),'');
  await click('#singleMenu .menu-choose');
  assert.equal(await evaluate("document.querySelector('#grams').value"),'');
  await choose('#grams','80','input'); await click('#estimate');
  await until("document.querySelector('#result').textContent.includes('184') && document.querySelector('#sources a')?.href.includes('cfs.gov.hk')");
  await choose('#mode','multi');
  if (await evaluate("!document.querySelector('#cancelRequest').hidden")) await click('#cancelRequest');
  await until("!document.querySelector('#addManualItem').disabled");
  await click('#addManualItem');
  const beforeRows = await evaluate("document.querySelectorAll('#mealItems .meal-item').length");
  await click('#regionalCandidates .regional-review');
  const row = '#mealItems .meal-item:last-child';
  assert.equal(await evaluate(`document.querySelector('${row} .menu-query').value`),'小笼包');
  assert.equal(await evaluate(`document.querySelector('${row} .item-food').value`),'');
  await click(row+' .menu-choose');
  assert.equal(await evaluate(`document.querySelector('${row} .item-grams').value`),'');
  assert.equal(await evaluate(`document.querySelector('${row} .item-confirmed').checked`),false);
  assert.equal(await evaluate("document.querySelectorAll('#mealItems .meal-item').length"),beforeRows+1);
  await choose('#mode','single');
  await evaluate(`{
    const original = window.fetch;
    window.fetch = async (...args) => {
      const response = await original(...args);
      if (args[0] === '/api/lookup-regional-dish') await new Promise(resolve => { window.releaseRegional = resolve; });
      return response;
    };
    window.restoreRegionalFetch = () => { window.fetch = original; };
  }`);
  await click('#lookupRegional');
  await until("typeof window.releaseRegional === 'function'");
  await click('#cancelRequest');
  await evaluate("window.restoreRegionalFetch(); window.releaseRegional()");
  await until("!document.querySelector('#lookupRegional').disabled");
  assert.deepEqual(await names(),[]);
  await analyze(control);
  assert.equal(await evaluate("document.querySelector('#grams').value"),'');
  assert.deepEqual(await names(),[]);
  assert((await contents('#regionalStatus')).includes('没有足够明确'));
  await choose('#recognitionProfile','food101');
  assert.equal(await evaluate("document.querySelector('#regionalCard').hidden"),true);
  assert.equal(await contents('#regionalStatus'),'');
  await choose('#recognitionProfile','chinese');
  await until("!document.querySelector('#regionalCard').hidden");
  assert.deepEqual(await names(),[]);
  let sourceAlias = null;
  if (gallery) {
    const bun = photos.find(p => p.page === 155366451);
    await analyze(bun);
    assert.equal((await names())[0],'菠萝包');
    assert(await evaluate(`(() => {
      const choices = [...document.querySelectorAll('#regionalCandidates .regional-review')];
      const reference = choices.find(button => button.textContent.includes('菠萝包 (2018)'));
      if (!reference) return false;
      reference.click(); return true;
    })()`));
    assert.equal(await evaluate("document.querySelector('#singleMenu .menu-query').value"),'菠萝包 (2018)');
    assert.equal(await evaluate("document.querySelector('#food').value"),'');
    await click('#singleMenu .menu-choose');
    assert.equal(await evaluate("document.querySelector('#grams').value"),'');
    await choose('#grams','50','input');
    await click('#estimate');
    await until("document.querySelector('#result').textContent.includes('180') && document.querySelector('#sources a')?.href.includes('cfs.gov.hk')");
    sourceAlias = {page:bun.page,recipe:'菠萝包 (2018)',manual_grams:50,kcal:180};
  }
  assert.deepEqual(browser.errors,[]);
  await writeFile(join(directory,'verification.json'),JSON.stringify({passed:true,model_version:lookup.model_version || 1,development_http:api,
    ui:{suggestion:dimSum.page,rejection:control.page,manual_grams:80,kcal:184,profile_and_replacement_clear:true,
        explicit_new_row_without_assigning_a_region:true,canceled_real_response_ignored:true,sourceAlias}},null,2)+'\n',{flag:'wx'});
} finally { await browser.close(); }
