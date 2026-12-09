'use strict';

const mixedPlate = (() => {
  let request = null;
  let state = 'idle';

  function clearResults() {
    $('mixedRows').replaceChildren();
    $('mixedResult').hidden = true;
    $('mixedTotals').hidden = true;
    $('mixedRange').hidden = $('mixedRangeNote').hidden = true;
    $('mixedEnergyRange').textContent = '';
    $('mixedToSingle').hidden = true;
    $('mixedCount').textContent = '';
    $('mixedWeight').textContent = '';
    $('mixedEnergy').textContent = '';
  }

  function reset() {
    request?.abort();
    request = null;
    state = 'idle';
    clearResults();
    $('mixedEmpty').hidden = false;
    $('mixedStatus').hidden = true;
    $('mixedPanel').setAttribute('aria-busy', 'false');
    $('runMixed').hidden = true;
  }

  function showStatus(text, error = false) {
    $('mixedStatus').textContent = text;
    $('mixedStatus').className = error ? 'error' : 'muted';
    $('mixedStatus').hidden = !text;
  }

  function showCandidates(dishes) {
    if (dishes.some(dish => !dish || typeof dish.name !== 'string' || !dish.name.trim()
      || !Number.isFinite(dish.estimated_g) || dish.estimated_g <= 0
      || !Number.isFinite(dish.estimated_kcal) || dish.estimated_kcal < 0)) {
      throw Error('返回的菜名、份量或热量无效，请重新估算。');
    }
    const rows = $('mixedRows');
    function updateTotals() {
      let grams = 0, kcal = 0, count = 0, lowSum = 0, highSum = 0, rangeCount = 0;
      dishes.forEach((dish, index) => {
        if (rows.rows[index].querySelector('input').checked) {
          count++; grams += dish.estimated_g; kcal += dish.estimated_kcal;
          const low = dish.kcal_low, high = dish.kcal_high;
          if (Number.isFinite(low) && Number.isFinite(high) && low >= 0
              && low <= dish.estimated_kcal && dish.estimated_kcal <= high) {
            rangeCount++; lowSum += low; highSum += high;
          }
        }
      });
      $('mixedCount').textContent = '计入 ' + count + ' / ' + dishes.length + ' 道候选';
      $('mixedTotals').hidden = !count;
      $('mixedWeight').textContent = count ? String(Math.round(grams * 10) / 10) : '';
      $('mixedEnergy').textContent = count ? kcal.toFixed(2) : '';
      const hasRange = count > 0 && rangeCount === count;
      $('mixedRange').hidden = $('mixedRangeNote').hidden = !hasRange;
      $('mixedEnergyRange').textContent = hasRange ? lowSum.toFixed(2) + '–' + highSum.toFixed(2) : '';
    }
    for (const dish of dishes) {
      const row = rows.insertRow(), label = document.createElement('label'), input = document.createElement('input');
      input.type = 'checkbox';
      input.addEventListener('change', updateTotals);
      label.append(input, dish.name);
      row.insertCell().append(label);
      row.insertCell().textContent = dish.estimated_g + ' 克';
      row.insertCell().textContent = dish.estimated_kcal.toFixed(2) + ' 千卡';
    }
    updateTotals();
    $('mixedResult').hidden = false;
  }

  async function estimate() {
    if (!file || !imageReady || !isMixedPlateMode() || !info || request) return;
    const selected = file, controller = new AbortController();
    request = controller;
    state = 'busy';
    const timer = setTimeout(() => controller.abort(), 250000);
    clearResults();
    $('mixedEmpty').hidden = $('runMixed').hidden = true;
    $('mixedPanel').setAttribute('aria-busy', 'true');
    showStatus('正在识别盘中菜品并检索相似餐的称重记录…');
    try {
      const image = await encodedImage(selected);
      controller.signal.throwIfAborted();
      const response = await fetch('/api/estimate-mixed-plate', {
        method: 'POST', signal: controller.signal,
        headers: {'Content-Type': 'application/json', 'X-Food-Token': info.token},
        body: JSON.stringify({image}),
      });
      const data = await response.json();
      if (request !== controller || file !== selected) return;
      if (!response.ok) throw Error(data.error || '混盘估算失败，请重试。');
      if (data.status === 'out_of_scope' || data.status === 'needs_review') {
        state = 'withheld';
        showStatus(data.scope_message || '无法确认照片符合混盘估重条件。请核对照片，或识别单道菜。');
        $('mixedToSingle').hidden = false;
        return;
      }
      if (data.status !== 'estimated' || !Array.isArray(data.candidates) || !data.candidates.length
        || !Number.isFinite(data.candidate_sum_kcal)) throw Error('未收到可用的混盘估算结果，请重新估算。');
      showCandidates(data.candidates);
      showStatus('');
      state = 'complete';
    } catch (error) {
      if (request !== controller || file !== selected) return;
      state = 'error';
      showStatus(error.name === 'AbortError' ? '混盘估算超时，请重试。' : error.message, true);
    } finally {
      clearTimeout(timer);
      if (request === controller) {
        request = null;
        $('mixedPanel').setAttribute('aria-busy', 'false');
        $('runMixed').hidden = state === 'withheld';
      }
    }
  }

  function maybeRun() {
    if (state !== 'idle' || !isMixedPlateMode() || !file || !imageReady) return;
    if (info) { estimate(); return; }
    $('mixedEmpty').hidden = true;
    showStatus('正在连接本机估重服务…');
  }

  return {reset, maybeRun, estimate};
})();
