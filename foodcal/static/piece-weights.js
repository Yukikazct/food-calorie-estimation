'use strict';
window.pieceWeights = (() => {
  const units = ['个', '片', '块', '颗', '只', '条'];
  const display = new Intl.NumberFormat('zh-CN', {maximumSignificantDigits: 10});
  function grams(record) {
    if (!record || !units.includes(record.unit)) return null;
    const {weighed_count, net_grams, eaten_count} = record;
    if (![weighed_count, net_grams, eaten_count].every(n => Number.isFinite(n) && n > 0)) return null;
    const exact = net_grams / weighed_count * eaten_count;
    const net = Math.round(exact * 100) / 100;
    return exact <= 5000 && net > 0 ? net : null;
  }

  function describe(record) {
    return '实称 ' + display.format(record.weighed_count) + ' ' + record.unit + '共 ' + display.format(record.net_grams)
      + ' 克，实吃 ' + display.format(record.eaten_count) + ' ' + record.unit;
  }

  function previousSample(entries, foodId) {
    for (let index = entries.length - 1; index >= 0; index--) {
      const match = entries[index].items.findLast(item => item?.class_name === foodId &&
        item.portion_method === 'piece_weight' && Number.isFinite(item.grams) && grams(item.piece_weight) === item.grams);
      if (match) return match.piece_weight;
    }
    return null;
  }

  function guide(select, target, state, isBusy, readDiary = () => []) {
    const panel = document.createElement('details');
    panel.className = 'piece-weights';
    const summary = document.createElement('summary');
    summary.textContent = '按实称件数换算';
    const hint = document.createElement('p');
    hint.className = 'muted';
    hint.textContent = '称几个大小相近的同种食物，填去掉餐具和骨、壳后的总净重。实吃数量可以填半个。';
    const reuse = document.createElement('button');
    reuse.type = 'button'; reuse.className = 'secondary piece-reuse'; reuse.hidden = true;
    const fields = document.createElement('div');
    fields.className = 'scale-fields';
    const field = (name, text, tag = 'input') => {
      const wrap = document.createElement('div');
      const label = document.createElement('label');
      const control = document.createElement(tag);
      control.id = target.id + '-piece-' + name;
      control.className = 'piece-' + name;
      label.htmlFor = control.id;
      label.textContent = text;
      if (tag === 'input') {
        control.type = 'number'; control.min = '0'; control.step = 'any';
        control.inputMode = 'decimal';
      }
      wrap.append(label, control); fields.append(wrap);
      return control;
    };
    const unit = field('unit', '计数单位', 'select');
    for (const value of units) unit.add(new Option(value, value));
    const weighed = field('weighed', '称了多少');
    const mass = field('net', '这批共重（净克数）');
    const eaten = field('eaten', '实际吃了多少');
    const preview = document.createElement('p');
    preview.className = 'muted piece-result'; preview.setAttribute('role', 'status');
    const apply = document.createElement('button');
    apply.type = 'button'; apply.className = 'secondary piece-use'; apply.textContent = '采用换算克数';
    panel.append(summary, hint, reuse, fields, preview, apply);
    let currentId;
    function measurement() {
      return {unit: unit.value, weighed_count: weighed.valueAsNumber, net_grams: mass.valueAsNumber,
        eaten_count: eaten.valueAsNumber};
    }
    function update() {
      if (currentId !== select.value) {
        currentId = select.value;
        const draft = state.pieceDraft?.id === currentId ? state.pieceDraft : null;
        state.pieceDraft = draft;
        reuse.hidden = true;
        unit.value = draft?.unit ?? '个'; weighed.value = draft?.weighed ?? '';
        mass.value = draft?.mass ?? ''; eaten.value = draft?.eaten ?? '';
        panel.open = false;
      }
      panel.hidden = !currentId || currentId === '__excluded__' || target.hidden;
      const record = measurement(), net = grams(record);
      for (const input of [unit, weighed, mass, eaten]) input.disabled = isBusy() || panel.hidden;
      reuse.disabled = isBusy() || panel.hidden;
      apply.disabled = isBusy() || panel.hidden || net === null;
      if (net !== null) {
        const each = display.format(record.net_grams / record.weighed_count);
        preview.textContent = '平均每' + record.unit + ' ' + each + ' 克，实吃约 ' + display.format(net) + ' 克。';
      } else {
        preview.textContent = weighed.value && mass.value && eaten.value
          ? '请核对三个数值。数量和净重须大于零，换算结果须在 0.01 至 5000 克之间。' : '';
      }
    }
    function saveDraft() {
      state.pieceDraft = {id: select.value, unit: unit.value, weighed: weighed.value, mass: mass.value, eaten: eaten.value};
      update();
    }
    function refreshPrevious() {
      const previous = previousSample(readDiary(), select.value);
      reuse.hidden = !previous;
      if (previous) reuse.textContent = '沿用上次实称 · ' + display.format(previous.weighed_count) + ' '
        + previous.unit + '共 ' + display.format(previous.net_grams) + ' 克';
      return previous;
    }
    panel.addEventListener('toggle', () => { if (panel.open && !panel.hidden) refreshPrevious(); });
    reuse.addEventListener('click', () => {
      if (isBusy() || !panel.isConnected || !panel.open || panel.hidden) return;
      const previous = refreshPrevious();
      if (!previous) {
        preview.textContent = '这道菜的实称记录已变更，请填写本次样本。'; return;
      }
      if (unit.value !== previous.unit) eaten.value = '';
      unit.value = previous.unit;
      weighed.value = previous.weighed_count;
      mass.value = previous.net_grams;
      saveDraft(); eaten.focus();
    });
    unit.addEventListener('change', saveDraft);
    for (const input of [weighed, mass, eaten]) input.addEventListener('input', saveDraft);
    select.addEventListener('change', update);
    panel.addEventListener('piececontrols', update);
    panel.addEventListener('piececlear', () => {
      state.pieceDraft = null; currentId = undefined; update();
    });
    apply.addEventListener('click', () => {
      update();
      if (!panel.isConnected || !panel.open || apply.disabled || target.disabled) return;
      const record = measurement();
      target.value = String(grams(record));
      target.dispatchEvent(new CustomEvent('input', {bubbles: true,
        detail: {servingFood: select.value, portionMethod: 'piece_weight', pieceWeight: record}}));
      panel.open = false; target.focus();
    });
    update();
    return panel;
  }
  return {guide, grams, describe};
})();
