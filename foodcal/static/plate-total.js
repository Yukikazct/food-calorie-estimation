'use strict';

(() => {
  const weight = new Intl.NumberFormat('zh-CN', {maximumFractionDigits: 2});
  const measured = new Set(['scale_net', 'plate_scale', 'plate_measured']);
  function node(tag, className, text) {
    const result = document.createElement(tag);
    if (className) result.className = className;
    if (text) result.textContent = text;
    return result;
  }
  function scaleTicks(input, {allowZero = false, limit = 500000} = {}) {
    const value = input.valueAsNumber;
    const hundredths = Math.round(value * 100);
    return Number.isSafeInteger(hundredths) && hundredths >= (allowZero ? 0 : 1)
      && hundredths <= limit && Math.abs(value * 100 - hundredths) < 1e-7 ? hundredths : null;
  }
  function grams(input) {
    const ticks = scaleTicks(input);
    return ticks === null ? null : ticks / 100;
  }
  function gramInput(id, text) {
    const input = node('input');
    input.id = id; input.type = 'number'; input.inputMode = 'decimal';
    input.step = '0.01'; input.min = '0.01'; input.max = '5000';
    const label = node('label', '', text); label.htmlFor = id;
    return {input, label};
  }
  function action(className, text, secondary) {
    const button = node('button', (secondary ? 'secondary ' : '') + className, text);
    button.type = 'button';
    return button;
  }

  window.plateTotalGuide = function plateTotalGuide({launcher, draft, readOnly, reconcile, apply}) {
    const dialog = node('dialog', 'plate-total-dialog');
    dialog.id = 'plateTotalDialog';
    const title = node('h2', '', '已知整盘净重');
    title.id = 'plateTotalTitle'; dialog.setAttribute('aria-labelledby', title.id);
    const total = gramInput('plate-total-input', '整盘食物净重（克）');
    total.input.placeholder = '填写扣除餐具后的实称克数';
    const netFields = node('div');
    netFields.append(total.label, total.input);
    const modeLabel = node('label', '', '整盘称量方式');
    const mode = node('select');
    mode.id = 'plate-total-weighing-mode'; modeLabel.htmlFor = mode.id;
    for (const [value, label] of [['net', '已去皮，直接填食物净重'], ['gross', '未去皮，填写连盘重和空盘重']]) {
      const option = node('option', '', label); option.value = value; mode.append(option);
    }
    const containerFields = node('div');
    const gross = gramInput('plate-total-gross', '食物连盘总重（克）');
    const tare = gramInput('plate-total-tare', '同一空盘重量（克）');
    gross.input.removeAttribute('max'); tare.input.removeAttribute('max'); tare.input.min = '0';
    const netReading = node('output', 'muted');
    netReading.id = 'plate-total-net-reading';
    netReading.setAttribute('for', gross.input.id + ' ' + tare.input.id);
    containerFields.append(gross.label, gross.input, tare.label, tare.input, netReading);
    containerFields.hidden = true;
    const dishList = node('div', 'plate-total-dishes');
    const full = node('input'); full.type = 'checkbox';
    const fullLabel = node('label', 'item-confirm-label');
    fullLabel.append(full, node('span', '', '已列出并核对整盘所有菜品，填写的重量均为本盘实称净重。'));
    const status = node('p', 'muted plate-total-status');
    status.setAttribute('role', 'status');
    const evidence = node('p', 'muted plate-total-evidence');
    const summary = node('ul', 'plate-total-results');
    const preview = action('plate-total-preview', '核对逐菜克数', true);
    const adopt = action('plate-total-apply', '采用这些份量');
    const cancel = action('plate-total-cancel', '关闭', true);
    const controls = node('div', 'actions');
    controls.append(preview, adopt, cancel);
    dialog.append(title, node('p', 'muted', '填入你实际称过的每道菜，未称的留空。只缺一道时可算差值。四道均属于已验证的中餐菜单时，可尝试分配剩余净重。'),
      modeLabel, mode, netFields, containerFields, dishList, fullLabel, status, summary, evidence, controls);
    launcher.after(dialog);

    let snapshot = null, rows = [], output = null, request = null;
    function inputState() {
      let totalGrams = grams(total.input);
      let plateError = '';
      if (mode.value === 'gross') {
        const grossTicks = scaleTicks(gross.input, {limit: Number.MAX_SAFE_INTEGER});
        const tareTicks = scaleTicks(tare.input, {allowZero: true, limit: Number.MAX_SAFE_INTEGER});
        const net = grossTicks === null || tareTicks === null ? null : grossTicks - tareTicks;
        totalGrams = net !== null && net > 0 && net <= 500000 ? net / 100 : null;
        if (net === null) plateError = '填写连盘重和同一空盘的实称克数，最多两位小数。';
        else if (net <= 0) plateError = '连盘总重需要大于空盘重量。';
        else if (net > 500000) plateError = '扣除空盘后，食物净重需在 5000 克以内。';
      }
      const values = rows.map(({input}) => grams(input));
      const itemError = rows.some(({input}, i) => (input.value || input.validity.badInput) && values[i] === null);
      const missing = values.filter(value => value === null).length;
      const known = values.reduce((sum, value) => sum + Math.round((value || 0) * 100), 0);
      const rest = totalGrams === null ? null : Math.round(totalGrams * 100) - known;
      return {totalGrams, values, rest, invalid: itemError || rest === null, missing, plateError};
    }
    function showStatus(message, error = false) {
      status.textContent = message;
      status.classList.toggle('error', error);
    }
    function sameDraft() { return snapshot && draft().version === snapshot.version; }
    function refresh() {
      const current = draft();
      launcher.disabled = readOnly() || current.rows.length < 2 || current.rows.some(row => !row.className);
      if (!dialog.open) return;
      const stale = !sameDraft();
      const {invalid, missing, rest} = inputState();
      const locked = Boolean(request) || stale || readOnly();
      for (const input of [mode, total.input, gross.input, tare.input, full, ...rows.map(({input}) => input)]) input.disabled = locked;
      preview.disabled = locked || invalid || !full.checked || !missing || rest < missing;
      adopt.disabled = locked || !output;
      if (stale) showStatus('菜品或份量已变更，请关闭后重新核对。', true);
    }
    function changed() {
      output = null;
      summary.replaceChildren();
      evidence.replaceChildren();
      netFields.hidden = mode.value !== 'net';
      containerFields.hidden = mode.value !== 'gross';
      const {invalid, missing, rest, totalGrams, plateError} = inputState();
      netReading.textContent = mode.value === 'gross' && totalGrams !== null ? `扣除空盘后，食物净重 ${weight.format(totalGrams)} 克。` : '';
      if (invalid) showStatus(plateError || '克数需大于 0 且最多两位小数。未称的菜请留空。');
      else if (missing === 0) {
        if (rest === 0) showStatus('逐道实称克数之和与整盘净重一致。');
        else showStatus(`逐道实称合计与整盘相差 ${weight.format(Math.abs(rest / 100))} 克，请核对读数。`, true);
      } else if (rest < missing) showStatus('剩余重量不足。请核对整盘净重和每道菜的读数。', true);
      else showStatus(`剩余 ${weight.format(rest / 100)} 克，待核对 ${missing} 道菜。`);
      refresh();
    }
    launcher.addEventListener('click', () => {
      if (launcher.disabled) return;
      snapshot = draft(); output = null;
      mode.value = 'net'; total.input.value = ''; gross.input.value = ''; tare.input.value = ''; full.checked = false;
      if (snapshot.rows.length < 2 || snapshot.rows.some(row => !row.className)) return;
      rows = snapshot.rows.map((row, index) => {
        const field = gramInput('plate-total-dish-' + (index + 1), `${index + 1}. ${row.name} · 实称克数`);
        if (row.grams && measured.has(row.method)) field.input.value = row.grams;
        else field.input.placeholder = row.grams ? `原填 ${row.grams} 克，实称才可填入` : '未称请留空';
        const entry = node('div', 'plate-total-dish');
        entry.append(field.label, field.input);
        return {row, input: field.input, entry};
      });
      dishList.replaceChildren(...rows.map(({entry}) => entry));
      dialog.showModal();
      changed();
      total.input.focus();
    });
    dialog.addEventListener('input', changed);
    mode.addEventListener('change', changed);
    dialog.addEventListener('close', () => {
      request?.abort(); request = null; output = null; snapshot = null;
    });
    cancel.addEventListener('click', () => dialog.close());
    preview.addEventListener('click', async () => {
      if (preview.disabled) return;
      const controller = new AbortController();
      const timeout = setTimeout(() => controller.abort(), 15000);
      const {totalGrams, values} = inputState();
      const items = rows.map(({row}, index) => ({id: row.id, class_name: row.className, measured_grams: values[index]}));
      request = controller; output = null; summary.replaceChildren(); evidence.replaceChildren();
      const current = () => request === controller && dialog.open && sameDraft();
      showStatus('正在核对逐道份量…'); refresh();
      try {
        const result = await reconcile({total_grams: totalGrams, items, complete: full.checked}, controller.signal);
        if (!current()) return;
        if (!result.available) { showStatus(result.reason || '当前无法给出逐菜份量。'); return; }
        const consistent = result.total_grams === totalGrams
          && Array.isArray(result.items) && result.items.length === items.length
          && result.items.every((item, index) => item.id === items[index].id && item.class_name === items[index].class_name
            && Number.isFinite(item.grams) && item.grams > 0 && item.grams <= 5000
            && (values[index] === null ? ['net_difference', 'conditional_menu'].includes(item.method)
              : item.method === 'weighed' && item.grams === values[index]))
          && result.items.reduce((sum, item) => sum + Math.round(item.grams * 100), 0) === Math.round(totalGrams * 100);
        if (!consistent) throw Error('返回份量与当前重量或菜品列表不一致。');
        output = result.items;
        const origin = {weighed: '实称', net_difference: '差值', conditional_menu: '参考估计'};
        for (const [index, item] of output.entries()) {
          const previous = rows[index].row.grams;
          const replaced = previous && Number(previous) !== item.grams ? `（原填 ${previous} 克）` : '';
          summary.append(node('li', '', `${rows[index].row.name} · ${origin[item.method]} ${weight.format(item.grams)} 克${replaced}`));
        }
        const estimated = output.some(item => item.method === 'conditional_menu');
        showStatus(estimated
          ? '带“参考估计”的克数按实称中餐样本分配。菜品做法、份量和称重误差会影响结果。'
          : '已按实称净重计算差值。请核对每道菜对应的克数。');
        const v = result.validation;
        if (estimated && v && [v.mae_g, v.p90_absolute_error_g].every(Number.isFinite)
            && v.weighed_dishes === values.filter(x => x !== null).length
            && [v.four_dish_meals, v.covered_four_dish_meals].every(Number.isInteger)) {
          const participants = Number.isInteger(v.participants) && v.participants > 0 ? `，来自 ${v.participants} 位参与者` : '';
          evidence.textContent = `本组留出评估覆盖 ${v.covered_four_dish_meals}/${v.four_dish_meals} 餐${participants}。已称 ${v.weighed_dishes} 道时，未称菜平均绝对误差 ${weight.format(v.mae_g)} 克，第 90 百分位 ${weight.format(v.p90_absolute_error_g)} 克。`;
        }
        if (estimated && result.source === 'https://doi.org/10.57760/sciencedb.28012') {
          const source = node('a', '', 'DFood-TJ 实称数据来源');
          source.href = result.source; source.target = '_blank'; source.rel = 'noopener noreferrer';
          evidence.append(document.createTextNode(' '), source);
        }
      } catch (error) {
        if (current()) showStatus(controller.signal.aborted ? '核对重量超时，可重新尝试。' : error.message || '暂时无法核对重量。', true);
      } finally {
        clearTimeout(timeout);
        if (request === controller) { request = null; refresh(); }
      }
    });
    adopt.addEventListener('click', () => {
      if (adopt.disabled || !sameDraft()) return;
      const saved = output;
      apply(saved);
      dialog.close();
    });
    return {refresh};
  };
})();
