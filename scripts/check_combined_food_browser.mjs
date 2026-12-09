// Browser regression for the combined recognizers and the shared mixed-plate workspace.
// Run against a local service with the course and Chinese model assets prepared.
import assert from 'node:assert/strict';
import {fileURLToPath} from 'node:url';
import {openBrowser} from './browser_client.mjs';

const url = new URL(process.env.FOOD_APP_URL || 'http://127.0.0.1:8780/');
const requireUnified = process.env.FOOD_EXPECT_UNIFIED !== '0';
const browser = await openBrowser('about:blank', {width:1280, height:900});
const {call, click, choose, evaluate, until, upload} = browser;
async function checkSingleCalories(point, low, high) {
  await click('#estimate');
  await until("document.querySelector('#result').textContent.includes('千卡') && !busy");
  const [main, bounds, note] = await evaluate(
    "['#result','#singleEnergyRange','#singleRangeNote'].map(id => document.querySelector(id).innerText)"
  );
  assert.ok(await evaluate("!document.querySelector('#singleEnergySummary').hidden && !document.querySelector('#singleRange').hidden"));
  assert.equal(main, point.toFixed(1) + ' 千卡');
  assert.equal(bounds, low.toFixed(1) + '–' + high.toFixed(1) + ' 千卡');
  assert.ok(note.trim(), 'Missing reference basis');
}
async function navigate(path) {
  const previousDocument = await evaluate('performance.timeOrigin');
  const navigation = await call('Page.navigate', {url:new URL(path, url).href});
  assert.ok(!navigation.errorText, path + ' navigation failed: ' + navigation.errorText);
  const mixed = path === '/mixed-plate';
  try {
    await until(`performance.timeOrigin !== ${previousDocument} && location.pathname === ${JSON.stringify(path)}
      && typeof info !== 'undefined' && info?.app === 'food-calorie'
      && document.body.dataset.analysisMode === '${mixed ? 'mixed' : 'identify'}'
      && document.querySelector('#useExample')?.disabled === false`, 60000);
    if (mixed) return;
    await until("info.model_ready && info.chinese_recognizer?.ready", 60000);
    assert.equal(await evaluate("info.chinese_recognizer.metadata.class_count"), 172);
    if (requireUnified) assert.ok(await evaluate("info.unified_recognizer?.ready && info.unified_recognizer.metadata.class_count === 180"), '180-class model must be serving');
  } catch (error) {
    const state = await evaluate(`(()=>{
      const service = typeof info === 'undefined' ? null : info;
      return {path:location.pathname, document:document.readyState, mode:document.body?.dataset.analysisMode,
        app:service?.app, chinese:service?.chinese_recognizer?.state, unified:service?.unified_recognizer?.state,
        pageMessage:document.querySelector('#message')?.textContent,
        resourceErrors:performance.getEntriesByType('resource').filter(r=>r.responseStatus>=400).map(r=>[new URL(r.name).pathname,r.responseStatus])};
    })()`);
    const exceptions = browser.errors.map(e => e.exception?.description?.split('\n')[0] || e.text);
    throw new Error(`Readiness failure for ${path}: ${JSON.stringify({state,exceptions})}`, {cause:error});
  }
}
try {
  for (const [button, label] of [['#useExample','麻婆豆腐'], ['#otherExample','披萨']]) {
    await navigate('/');
    assert.equal(await evaluate("document.querySelector('#recognitionProfile').value"), 'auto');
    assert.equal(await evaluate("document.querySelector('#mode').value"), 'single');
    await until("!document.querySelector(" + JSON.stringify(button) + ").disabled");
    await click(button);
    await until("document.querySelector('#predictions .choose-prediction') && !busy", 100000);
    if (requireUnified) {
      assert.equal(await evaluate("document.querySelectorAll('#predictions .model-candidates').length"), 1);
      assert.equal(await evaluate("document.querySelectorAll('#predictions [data-model=unified] .choose-prediction').length"), 3);
      assert.ok(await evaluate("document.querySelector('#predictions h4').textContent.includes('180 类')"));
    }
    if (label === '麻婆豆腐') {
      const candidates = await evaluate("Array.from(document.querySelectorAll('#predictions [data-food^=vireo_]'), b => b.dataset.food)");
      assert.ok(candidates.length <= 3 && candidates.includes('vireo_063'), JSON.stringify(candidates));
      if (!requireUnified) assert.ok(await evaluate("document.querySelector('#predictions').textContent.includes('VIREO Food-172')"));
      await click('#predictions [data-food=vireo_063]');
    } else {
      const first = await evaluate("document.querySelector('#predictions .choose-prediction').textContent");
      assert.ok(first.startsWith(label), label + ' candidate: ' + first);
      await click('#predictions .choose-prediction');
    }
    assert.equal(await evaluate("document.querySelector('#food').selectedOptions[0].textContent.startsWith(" + JSON.stringify(label) + ")"), true);
    if (label === '麻婆豆腐') {
      assert.equal(await evaluate("document.querySelector('#food').value"), 'vireo_063');
      assert.equal(await evaluate("document.querySelector('#food option[value=chinese_000]') === null"), true);
      assert.equal(await evaluate("document.querySelector('#result').textContent"), '');
      await click('#singleMenu .matched-source-use[data-food=cfs_46c61010c721]');
      assert.equal(await evaluate("document.querySelector('#food').value"), 'cfs_46c61010c721');
      await choose('#grams', '100', 'input');
      await checkSingleCalories(130, 130, 191.2);
      assert.ok(await evaluate("document.querySelectorAll('#sources a').length > 0"));
      const unmapped = await evaluate("info.chinese_classes.find(f => f.id.startsWith('vireo_') && !f.legacy_class && !namedReferences(predictionReferenceNames(f)).length).id");
      await choose('#food', unmapped);
      assert.equal(await evaluate("document.querySelector('#singleMenu .matched-source-use')"), null);
      assert.ok(await evaluate("document.querySelector('#singleMenu .source-matches').textContent.includes('查询参考')"));
      await click('#singleMenu .chinese-menu-search summary');
      await choose('#food-menu', '红烧豆腐', 'input');
      await click('#singleMenu .menu-choose');
      assert.equal(await evaluate("document.querySelector('#food').value"), 'cfs_ae0c32c0e9f8');
      await choose('#grams', '150', 'input');
      await click('#estimate');
      await until("document.querySelector('#result').textContent === '141.0 千卡' && !busy");
      assert.ok(await evaluate("document.querySelector('#singleRange').hidden && document.querySelector('#singleRangeNote').innerText.includes('暂无')"));
    } else {
      await choose('#grams', '100', 'input');
      await checkSingleCalories(260.5, 234, 287);
      await choose('#grams', '200', 'input');
      assert.ok(await evaluate("document.querySelector('#result').textContent === '' && !document.querySelector('#singleEnergyRange').innerText.trim()"));
      await checkSingleCalories(521, 468, 574);
      await choose('#singleMenu .usda-variant', 'fdc_2708615');
      await choose('#singleMenu .usda-measure', '303671');
      await click('#singleMenu .usda-serving-use');
      assert.equal(await evaluate("document.querySelector('#grams').value"), '86');
      await checkSingleCalories(228.76, 201.24, 246.82);
    }
    if (requireUnified) {
      await choose('#recognitionProfile', label === '麻婆豆腐' ? 'chinese' : 'food101');
      await until("document.querySelectorAll('#predictions .choose-prediction').length === 3 && !busy", 100000);
      assert.ok(await evaluate(label === '麻婆豆腐'
        ? "Array.from(document.querySelectorAll('#predictions .choose-prediction')).every(b => b.dataset.food.startsWith('vireo_')) && Boolean(document.querySelector('#predictions [data-food=vireo_063]'))"
        : "Array.from(document.querySelectorAll('#predictions .choose-prediction')).every(b => info.classes.some(f => f.id === b.dataset.food)) && document.querySelector('#predictions .choose-prediction').dataset.food === 'pizza'"));
      assert.ok(await evaluate("document.querySelector('#profileStatus').textContent.includes('统一模型仅在')"));
    }
  }
  await navigate('/mixed-plate');
  await until("document.querySelector('#modeMixed').getAttribute('aria-pressed')==='true' && document.querySelector('#useExample').textContent.includes('混盘')");
  await click('#useExample');
  await until("!document.querySelector('#mixedResult').hidden", 220000);
  assert.equal(await evaluate("document.querySelector('#mixedRows').rows.length"), 4);
  assert.equal(await evaluate("document.querySelectorAll('#mixedRows input:checked').length"), 0);
  assert.ok(await evaluate("document.querySelector('#mixedTotals').hidden && document.querySelector('#mixedEnergy').textContent === ''"));
  assert.ok(await evaluate("document.querySelector('#mixedRange').hidden && document.querySelector('#mixedEnergyRange').textContent === ''"));
  const firstGram = await evaluate("parseFloat(document.querySelector('#mixedRows tr td:nth-child(2)').textContent)");
  const firstKcal = await evaluate("parseFloat(document.querySelector('#mixedRows tr td:nth-child(3)').textContent)");
  await click('#mixedRows input');
  assert.equal(await evaluate("document.querySelector('#mixedWeight').textContent"), String(firstGram));
  assert.equal(await evaluate("document.querySelector('#mixedEnergy').textContent"), firstKcal.toFixed(2));
  assert.equal(await evaluate("document.querySelector('#mixedEnergyRange').textContent"), '146.88–346.63');
  assert.ok(await evaluate("!document.querySelector('#mixedRange').hidden"));
  await click('#mixedRows input');
  assert.ok(await evaluate("document.querySelector('#mixedTotals').hidden && document.querySelector('#mixedWeight').textContent === '' && document.querySelector('#mixedEnergy').textContent === ''"));
  assert.ok(await evaluate("document.querySelector('#mixedRange').hidden && document.querySelector('#mixedRangeNote').hidden"));
  await evaluate("document.querySelectorAll('#mixedRows input').forEach(input => input.click())");
  assert.equal(await evaluate("document.querySelector('#mixedWeight').textContent"), '513');
  assert.equal(await evaluate("document.querySelector('#mixedEnergy').textContent"), '449.20');
  assert.equal(await evaluate("document.querySelector('#mixedEnergyRange').innerText"), '374.23–697.97');
  assert.ok(await evaluate("!document.querySelector('#mixedRange').hidden && !document.querySelector('#mixedRangeNote').hidden && document.querySelector('#mixedRangeNote').innerText.includes('香菇蒸鸡 7 位')"));
  await click('#mixedRows tr:nth-child(4) input');
  assert.equal(await evaluate("document.querySelector('#mixedEnergy').textContent"), '208.86');
  assert.equal(await evaluate("document.querySelector('#mixedEnergyRange').textContent"), '191.64–407.33');
  assert.ok(await evaluate("!document.querySelector('#mixedRangeNote').hidden && document.querySelector('#mixedRangeNote').textContent.includes('9 位')"));
  await click('#mixedRows tr:nth-child(4) input');
  const photo = await evaluate("document.querySelector('#preview').src");
  await click('#modeIdentify');
  assert.equal(await evaluate("document.querySelector('#preview').src"), photo);
  await click('#modeMixed');
  assert.equal(await evaluate("document.querySelector('#preview').src"), photo);
  assert.equal(await evaluate("document.querySelector('#mixedEnergy').textContent"), '449.20');
  assert.equal(await evaluate("document.querySelector('#mixedEnergyRange').innerText"), '374.23–697.97');
  await call('Emulation.setDeviceMetricsOverride', {width:390,height:844,deviceScaleFactor:1,mobile:true});
  assert.ok(await evaluate('document.documentElement.scrollWidth <= 390'));
  await upload('#photo', fileURLToPath(new URL('../foodcal/static/meal-example.jpg', import.meta.url)));
  await until("!document.querySelector('#mixedToSingle').hidden", 220000);
  assert.ok(await evaluate("document.querySelector('#mixedResult').hidden && document.querySelector('#mixedStatus').textContent.trim().length > 0"));
  assert.equal(await evaluate("document.querySelector('#mixedRows').rows.length"), 0);
  assert.equal(await evaluate("document.querySelector('#mixedWeight').textContent + document.querySelector('#mixedEnergy').textContent"), '');
  assert.ok(await evaluate("document.querySelector('#mixedRange').hidden && document.querySelector('#mixedEnergyRange').textContent === ''"));
  const mapoPhoto = await evaluate("document.querySelector('#preview').src");
  assert.notEqual(mapoPhoto, photo);
  await click('#mixedToSingle');
  await until("document.querySelector('#predictions .choose-prediction') && !busy", 100000);
  assert.equal(await evaluate("document.querySelector('#recognitionProfile').value"), 'auto');
  assert.equal(await evaluate("document.querySelector('#mode').value"), 'single');
  assert.equal(await evaluate("document.querySelector('#preview').src"), mapoPhoto);
  assert.ok(await evaluate("document.querySelector('#predictions [data-food=vireo_063]')?.textContent.startsWith('麻婆豆腐')"));
  // Render just the fallback contract, independently of the actual full-service inference checks above.
  await evaluate("showSinglePredictions({profile:'auto', predictions:[{class_name:'pizza', name_zh:'披萨', model_profile:'food101'}], routing:{status:'partial', preferred_profile:'food101'}})");
  assert.ok(await evaluate("document.querySelector('#predictions [data-model=food101] h4').textContent.includes('当前可用分支') && !document.querySelector('#predictions [data-model=unified]')"));
  // An older or sparse reference gallery can supply a valid point estimate without both bounds.
  await navigate('/mixed-plate');
  await evaluate(`{
    const original = window.fetch;
    window.fetch = (path, options) => path !== '/api/estimate-mixed-plate' ? original(path, options)
      : Promise.resolve(Response.json({status:'estimated',candidate_sum_kcal:35,candidates:[
        {name:'A',estimated_g:20,estimated_kcal:20,kcal_low:12.34,kcal_high:28.76},
        {name:'B',estimated_g:10,estimated_kcal:10,kcal_low:8.12,kcal_high:11.45},
        {name:'C',estimated_g:5,estimated_kcal:5}]}));
  }`);
  await click('#useExample');
  await until("document.querySelector('#mixedRows').rows.length === 3");
  await click('#mixedRows tr:nth-child(1) input'); await click('#mixedRows tr:nth-child(2) input');
  assert.equal(await evaluate("document.querySelector('#mixedEnergyRange').textContent"), '20.46–40.21');
  await click('#mixedRows tr:nth-child(3) input');
  assert.equal(await evaluate("document.querySelector('#mixedEnergy').textContent"), '35.00');
  assert.ok(await evaluate("document.querySelector('#mixedRange').hidden && document.querySelector('#mixedEnergyRange').textContent === ''"));
  assert.ok(await evaluate("!document.querySelector('#mixedRangeNote').hidden && document.querySelector('#mixedRangeNote').innerText.includes('C')"));
  await click('#mixedRows tr:nth-child(3) input');
  assert.equal(await evaluate("document.querySelector('#mixedEnergyRange').textContent"), '20.46–40.21');
  assert.deepEqual(browser.errors, []);
  console.log('Chinese and course examples, single-dish points and ranges at manual and standard portions, mixed-plate selection ranges, scope, mobile layout and fallback passed. Unified model required:', requireUnified);
} finally { await browser.close(); }

