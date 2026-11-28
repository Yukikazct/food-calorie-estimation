import assert from 'node:assert/strict';
import {mkdir, readFile, writeFile} from 'node:fs/promises';
import {join, resolve} from 'node:path';
import {openBrowser} from './browser_client.mjs';

const base = process.env.FOOD_APP_URL || 'http://127.0.0.1:8780/';
const args = process.argv.slice(2);
const runFaults = args.includes('--faults');
const output = resolve(args.find(arg => arg !== '--faults') || 'runs/dfood_accuracy_progress_20261128/batch_browser');
const viewport = {width: 1440, height: 900};
const photos = 'data/raw/dfood_tj_v3/portion_food_v1/photos';
const firstPhoto = '001793.png';
const secondPhoto = '001833.png';
const meals = JSON.parse(await readFile('data/chinese_portion_menu.json', 'utf8')).foods;
const recipes = new Map(meals.map(r => ['dfood_' + String(r.id).padStart(3, '0'), r]));
const requested = ['dfood_015', 'dfood_018'];
const weighed = {food: 'dfood_039', grams: '105', containerGrams: '212', grossGrams: '317'};
const route = '/api/named-portion-reference';
const batch = '#lookupMealReferences';
const relevant = 'imageReady && !busy && !pendingDetection && !detecting';
const node = selector => 'document.querySelector(' + JSON.stringify(selector) + ')';
const row = index => '.meal-item:nth-child(' + index + ')';
const applyButton = index => row(index) + ' .named-portion-apply';
const confirmation = index => row(index) + ' .item-confirmed';
const manualControl = 'scale_net';

await mkdir(output, {recursive: true});
const browser = await openBrowser(base, viewport);
const {choose, upload, until, evaluate} = browser;
const property = (selector, key) => evaluate(node(selector) + '?.' + key);
const available = selector => evaluate(`Boolean(${node(selector)}?.getClientRects().length && !${node(selector)}.disabled)`);

async function clickVisible(selector) {
  const {x, y, reachable} = await evaluate(`(() => {
    const element = ${node(selector)};
    element.scrollIntoView({block:'center', behavior:'instant'});
    const box = element.getBoundingClientRect(), x = box.left + box.width / 2, y = box.top + box.height / 2;
    return {x,y,reachable:!element.disabled && element.contains(document.elementFromPoint(x,y))};
  })()`);
  assert(reachable, selector + ' must be reachable on the desktop');
  await browser.call('Input.dispatchMouseEvent', {type:'mousePressed', x, y, button:'left', clickCount:1});
  await browser.call('Input.dispatchMouseEvent', {type:'mouseReleased', x, y, button:'left', clickCount:1});
}

async function load(name) {
  await upload('#photo', resolve(photos, name));
  await until(`file?.name === ${JSON.stringify(name)} && ${relevant}`, 100000);
}

async function emptyMenu() {
  while (await available('.item-remove')) await clickVisible('.item-remove');
}

async function addFood(code) {
  await clickVisible('#addManualItem');
  const selector = '.meal-item:last-child ';
  await clickVisible(selector + '.chinese-menu-search summary');
  await choose(selector + '.menu-query', recipes.get(code).name, 'input');
  await clickVisible(selector + '.menu-choose');
  assert.equal(await property(selector + '.item-food', 'value'), code);
}

async function setScaleReading(index, reading) {
  await clickVisible(row(index) + ' .item-options > summary');
  await clickVisible(row(index) + ' .scale-reading > summary');
  await choose(row(index) + ' .scale-base', reading.containerGrams, 'input');
  await choose(row(index) + ' .scale-gross', reading.grossGrams, 'input');
  await clickVisible(row(index) + ' .scale-use');
  assert.equal(await property(row(index) + ' .item-grams', 'value'), reading.grams);
}

async function snapshot() {
  return evaluate(`[...document.querySelectorAll('.meal-item')].map(row => ({
    code:row.querySelector('.item-food').value,
    grams:row.querySelector('.item-grams').value,
    confirmed:row.querySelector('.item-confirmed').checked,
  }))`);
}

async function singleReference(token, image, code) {
  const response = await fetch(new URL(route, base), {
    method: 'POST',
    headers: {'Content-Type': 'application/json', 'X-Food-Token': token},
    body: JSON.stringify({image, class_name: code}),
  });
  assert.equal(response.status, 200);
  return response.json();
}

async function setFaultMenu(photo, control) {
  await load(photo);
  await emptyMenu();
  for (const code of [...requested, control.food]) await addFood(code);
  await setScaleReading(3, control);
  await clickVisible(confirmation(3));
}

async function faultSnapshot() {
  return {
    rows: await snapshot(),
    methods: await evaluate('items.map(item => item.portionMethod)'),
    kcal: await property('#mealResult', 'textContent'),
    references: await Promise.all([1, 2, 3].map(index => available(applyButton(index)))),
    energyRequests: await evaluate('window.acceptanceCalls.energy'),
  };
}

async function checkBatchFaults(validItems) {
  await evaluate(`(() => {
    const currentFetch = window.fetch.bind(window);
    const items = ${JSON.stringify(validItems)};
    window.batchFaults = {next:null, reports:[], release:null};
    window.fetch = (input, init) => {
      const route = new URL(typeof input === 'string' ? input : input.url, location.href).pathname;
      if (route !== ${JSON.stringify(route)} || !window.batchFaults.next) return currentFetch(input, init);
      const stage = window.batchFaults.next;
      window.batchFaults.next = null;
      const request = JSON.parse(init.body);
      const report = {stage, classes:request.class_names, bodyRead:false};
      window.batchFaults.reports.push(report);
      const result = structuredClone(items);
      if (stage === 'reversed') result.reverse();
      if (stage === 'invalid_second') result[1].reference.grams = result[1].reference.range[1] + 1;
      const response = new Response(JSON.stringify({items:result}), {
        status:200, headers:{'Content-Type':'application/json'},
      });
      const json = response.json.bind(response);
      response.json = async () => {
        const data = await json();
        report.bodyRead = true;
        return data;
      };
      if (stage === 'cancelled_same_photo' || stage === 'cancelled_replaced_photo') {
        // Deliberately ignore fetch abort to exercise the application's stale-response guard.
        return new Promise(resolve => {
          window.batchFaults.release = () => {
            report.abortedWhenReleased = init.signal.aborted;
            window.batchFaults.release = null;
            resolve(response);
          };
        });
      }
      return Promise.resolve(response);
    };
  })()`);

  await setFaultMenu(firstPhoto, weighed);
  const original = await faultSnapshot();
  assert.deepEqual(original.rows, [
    {code:requested[0], grams:'', confirmed:false},
    {code:requested[1], grams:'', confirmed:false},
    {code:weighed.food, grams:weighed.grams, confirmed:true},
  ]);
  assert.equal(original.methods[2], manualControl);
  assert.deepEqual(original.references, [false, false, false]);

  const prepare = async stage => {
    await evaluate('window.batchFaults.next=' + JSON.stringify(stage));
    await clickVisible(batch);
  };
  const release = async stage => {
    await evaluate('window.batchFaults.release()');
    await until(`window.batchFaults.reports.find(row => row.stage === ${JSON.stringify(stage)})?.bodyRead && !busy`);
    // Let all promise continuations scheduled from the completed response settle.
    await evaluate('new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)))');
  };
  const errors = {};
  for (const [stage, expected] of [['reversed', '份量与本次菜品不符'], ['invalid_second', '实称参考数据不完整']]) {
    await prepare(stage);
    errors[stage] = await until(`!busy && ${node('#mealReferenceStatus')}.textContent.includes(${JSON.stringify(expected)}) && ${node('#mealReferenceStatus')}.textContent`);
    assert.deepEqual(await faultSnapshot(), original);
  }

  await prepare('cancelled_same_photo');
  await until('typeof window.batchFaults.release === "function" && busy');
  await clickVisible('#cancelRequest');
  await until('!busy');
  assert.deepEqual(await faultSnapshot(), original);
  await release('cancelled_same_photo');
  assert.deepEqual(await faultSnapshot(), original);
  assert.match(await property('#mealReferenceStatus', 'textContent'), /已取消份量查询/);

  await prepare('cancelled_replaced_photo');
  await until('typeof window.batchFaults.release === "function" && busy');
  await clickVisible('#cancelRequest');
  await until('!busy');
  const other = {food:'dfood_029', grams:'137', containerGrams:'212', grossGrams:'349'};
  await setFaultMenu(secondPhoto, other);
  const replacement = await faultSnapshot();
  assert.equal(replacement.methods[2], manualControl);
  assert.deepEqual(replacement.rows[2], {code:other.food, grams:other.grams, confirmed:true});
  await release('cancelled_replaced_photo');
  assert.deepEqual(await faultSnapshot(), replacement);
  assert.equal(await property('#mealReferenceStatus', 'hidden'), true);

  const attempts = await evaluate('window.batchFaults.reports');
  assert.equal(attempts.length, 4);
  assert(attempts.every(a => a.bodyRead));
  assert(attempts.filter(a => a.stage.startsWith('cancelled')).every(a => a.abortedWhenReleased));
  for (const attempt of attempts) assert.deepEqual(attempt.classes, requested);
  assert.deepEqual(browser.errors, []);
  const evidence = {
    kind: 'synthetic response faults on a real desktop, both original RGBs and the first successful response are real',
    viewport, real_rgb: [firstPhoto, secondPhoto], requests: attempts, shown_errors: errors,
    before: original, after_photo_replacement: replacement,
    outcome: {
      no_partial_update_after_mismatched_class_order_or_invalid_second_entry: true,
      late_body_ignored_after_cancel: true, late_body_ignored_after_cancel_and_photo_replacement: true,
      no_auto_filled_grams_or_auto_confirmations_on_target_rows: true,
      confirmed_scale_item_and_portion_source_unchanged: true,
    },
  };
  await writeFile(join(output, 'fault-verification.json'), JSON.stringify(evidence, null, 2) + '\n');
  console.log(evidence.outcome);
}

try {
  await until("typeof info !== 'undefined' && info?.named_portion_reference?.ready && !busy");
  assert(await evaluate(`${JSON.stringify([...requested, weighed.food])}.every(code => info.named_portion_reference.foods.includes(code))`));
  await evaluate(`(() => {
    const original = window.fetch.bind(window);
    window.acceptanceCalls = {reference: [], energy: 0};
    window.fetch = async (input, init) => {
      const path = new URL(typeof input === 'string' ? input : input.url, location.href).pathname;
      if (path === '/api/estimate-meal') window.acceptanceCalls.energy++;
      if (path !== ${JSON.stringify(route)}) return original(input, init);
      const body = JSON.parse(init.body);
      const capture = {classes:body.class_names || [body.class_name]};
      window.acceptanceCalls.reference.push(capture);
      const response = await original(input, init);
      capture.status = response.status;
      capture.result = await response.clone().json();
      return response;
    };
  })()`);
  await choose('#recognitionProfile', 'chinese');
  await choose('#mode', 'multi');
  assert.equal(await available(batch), false);
  await load(firstPhoto);
  await emptyMenu();

  await addFood(requested[0]);
  assert.equal(await available(batch), false);
  await addFood(requested[1]);
  await addFood(weighed.food);
  await setScaleReading(3, weighed);
  assert(await available(batch));
  await addFood(requested[0]);
  assert.equal(await available(batch), false);
  assert.equal(await property(row(1) + ' .named-portion-find', 'disabled'), true);
  assert.equal(await property(row(4) + ' .named-portion-find', 'disabled'), true);
  assert.equal(await evaluate('window.acceptanceCalls.reference.length'), 0);
  await clickVisible(row(4) + ' .item-remove');
  const before = await snapshot();
  assert.deepEqual(before, [
    {code: requested[0], grams:'', confirmed:false},
    {code: requested[1], grams:'', confirmed:false},
    {code: weighed.food, grams:weighed.grams, confirmed:false},
  ]);

  await clickVisible(batch);
  await until(`!busy && [${node(applyButton(1))}, ${node(applyButton(2))}].every(button => button && !button.hidden && !button.disabled)`, 95000);
  const calls = await evaluate('window.acceptanceCalls.reference');
  assert.equal(calls.length, 1);
  assert.deepEqual(calls[0].classes, requested);
  assert.equal(calls[0].status, 200);
  assert.deepEqual(calls[0].result.items.map(entry => entry.class_name), requested);
  assert.deepEqual(await snapshot(), before);
  assert.equal(await available(applyButton(3)), false);
  assert.equal(await property('#mealResult', 'textContent'), '');
  assert.equal(await evaluate('window.acceptanceCalls.energy'), 0);
  await evaluate(node(row(1) + ' .named-portion') + '.scrollIntoView({block:"center"})');
  await browser.capture(join(output, 'references-before-adoption.png'));

  const resultItems = calls[0].result.items;
  const token = await evaluate('info.token');
  const image = (await readFile(resolve(photos, firstPhoto))).toString('base64');
  for (const [index, entry] of resultItems.entries()) {
    assert.equal(entry.reference.people, 9);
    assert(entry.reference.range[0] <= entry.reference.grams && entry.reference.grams <= entry.reference.range[1]);
    assert.deepEqual(await singleReference(token, image, requested[index]), entry);
    await clickVisible(applyButton(index + 1));
  }
  const after = await snapshot();
  assert.deepEqual(after.map(r => r.grams), [...resultItems.map(r => String(r.reference.grams)), weighed.grams]);
  assert(after.every(r => !r.confirmed));
  await clickVisible('#estimateMeal');
  await until('!busy');
  assert.equal(await property('#mealResult', 'textContent'), '');
  assert.equal(await evaluate('window.acceptanceCalls.energy'), 0);
  for (const index of [1, 2, 3]) await clickVisible(confirmation(index));
  await clickVisible('#estimateMeal');
  const rendered = await until(`!busy && ${node('#mealResult')}.textContent.includes('千卡') && ${node('#mealResult')}.textContent`);
  assert.equal(await evaluate('window.acceptanceCalls.energy'), 1);
  const expected = after.reduce((sum, r) => sum + Number(r.grams) * recipes.get(r.code).kcal_per_100g / 100, 0);
  const actual = Number(rendered.match(/[0-9]+(?:\.[0-9]+)?/)[0]);
  assert(Math.abs(actual - expected) <= 0.051);
  await clickVisible('#saveMeal');
  const saved = await until("JSON.parse(localStorage.getItem('foodcal_meals_v1') || '[]').at(-1)?.items");
  for (const id of requested) assert.equal(saved.find(r => r.class_name === id).portion_method, 'retrieved_portion');
  const savedWeighed = saved.find(r => r.class_name === weighed.food);
  assert.equal(savedWeighed.grams, Number(weighed.grams));
  assert.equal(savedWeighed.portion_method, manualControl);
  await evaluate(node('#mealResult') + '.scrollIntoView({block:"center"})');
  await browser.capture(join(output, 'confirmed-meal.png'));

  await load(secondPhoto);
  await emptyMenu();
  for (const code of requested) await addFood(code);
  assert(await available(batch));
  assert.equal(await available(applyButton(1)), false);
  assert.equal(await available(applyButton(2)), false);
  assert.equal(await property('#mealResult', 'textContent'), '');
  assert((await snapshot()).every(r => !r.grams && !r.confirmed));
  assert.equal(await evaluate('window.acceptanceCalls.reference.length'), 1);
  assert(await evaluate('document.documentElement.scrollWidth <= innerWidth'));
  assert.deepEqual(browser.errors, []);
  const evidence = {
    viewport, real_rgb: [firstPhoto, secondPhoto], estimated_references: resultItems,
    one_request_and_exact_single_endpoint_parity: true, unsupported_duplicate_excluded: true,
    initial_reference_did_not_fill_grams: true, weighed_item_preserved: weighed,
    confirmed_kcal: actual, expected_kcal: expected, sourcing_saved_per_dish: true,
    unconfirmed_meal_blocked: true, photo_change_cleared_reference_and_calories: true,
  };
  await writeFile(join(output, 'verification.json'), JSON.stringify(evidence, null, 2) + '\n');
  console.log(evidence);
  if (runFaults) await checkBatchFaults(resultItems);
} finally {
  await browser.close();
}
