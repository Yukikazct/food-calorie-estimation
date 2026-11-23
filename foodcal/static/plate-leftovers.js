'use strict';

(() => {
  const weight = new Intl.NumberFormat('zh-CN', {maximumFractionDigits: 2});

  function hundredths(value) {
    if (typeof value !== 'number' || !Number.isFinite(value) || value < 0 || value > 5000) return null;
    const ticks = Math.round(value * 100);
    return Math.abs(value * 100 - ticks) < 1e-7 ? ticks : null;
  }

  function consumed(readings) {
    const before = hundredths(readings?.before_grams), after = hundredths(readings?.after_grams);
    return before === null || after === null || before < after ? null : (before - after) / 100;
  }

  function description(readings) {
    return `餐前 ${weight.format(readings.before_grams)} 克 − 餐后 ${weight.format(readings.after_grams)} 克`;
  }

  function element(tag, className, text) {
    const result = document.createElement(tag);
    if (className) result.className = className;
    if (text) result.textContent = text;
    return result;
  }

  function reading(label, id) {
    const field = element('div');
    const caption = element('label', '', label);
    const input = element('input');
    input.id = id;
    caption.htmlFor = id;
    input.type = 'number'; input.min = '0'; input.max = '5000'; input.step = '0.01'; input.inputMode = 'decimal';
    field.append(caption, input);
    return {field, input};
  }

  function button(label, secondary) {
    const control = element('button', secondary ? 'secondary' : '', label);
    control.type = 'button';
    return control;
  }

  function state({before, after}) {
    if ([before, after].some(input => input.validity.badInput || (input.value && hundredths(input.valueAsNumber) === null))) {
      return {error: '读数须在 0 至 5000 克之间，最多两位小数。'};
    }
    if (!before.value && !after.value) return {empty: true};
    if (!before.value || !after.value) return {incomplete: true};
    const readings = {before_grams: before.valueAsNumber, after_grams: after.valueAsNumber};
    const grams = consumed(readings);
    return grams === null ? {error: '餐后净重超过餐前，请核对。'} : {readings, grams};
  }

  function create({launcher, draft, readOnly, apply, onHold, persist}) {
    const dialog = element('dialog');
    dialog.id = 'plateLeftoversDialog'; dialog.setAttribute('aria-labelledby', 'plateLeftoversTitle');
    const title = element('h2', '', '餐前减餐后');
    title.id = 'plateLeftoversTitle';
    const help = element('p', 'muted', '逐道填入扣除餐具后的净重。餐后称同一道菜的剩余部分，保留骨、壳等残余。');
    const list = element('div', 'plate-leftover-rows');
    const status = element('p', 'muted');
    status.id = 'plateLeftoversStatus'; status.setAttribute('role', 'status');
    const adopt = button('采用实吃克数', false);
    adopt.id = 'plateLeftoversApply';
    const hold = button('暂存本页读数', true);
    hold.id = 'plateLeftoversHold';
    const save = button('保存称量草稿', true);
    save.id = 'plateLeftoversPersist';
    save.hidden = !persist;
    const cancel = button('取消', true);
    cancel.id = 'plateLeftoversCancel';
    const actions = element('div', 'actions');
    actions.append(adopt, hold, save, cancel);
    dialog.append(title, help, list, status, actions);
    launcher.after(dialog);

    // A draft row object belongs to one meal. Replacing or renaming it cannot revive previous readings.
    const pending = new WeakMap();
    let snapshot = null, inputs = [], saveOperation = null;

    function createRow(row, index) {
      const entry = element('fieldset', 'plate-leftover-row');
      const legend = element('legend', '', `${index + 1}. ${row.name}`);
      entry.append(legend);
      if (!row.eligible) {
        entry.append(element('p', 'muted', row.excluded ? '本次暂不计入热量。' : '请先在菜品列表选择有营养来源的菜名。'));
        list.append(entry);
        return null;
      }
      const before = reading('餐前净重（克）', `leftover-before-${row.id}`);
      const after = reading('餐后剩余（克）', `leftover-after-${row.id}`);
      const fields = element('div', 'scale-fields');
      fields.append(before.field, after.field);
      const output = element('p', 'leftover-row-result muted');
      const pair = pending.get(row.key);
      if (pair && pair.className === row.className && pair.oldGrams === row.grams && pair.method === row.method) {
        before.input.value = pair.before; after.input.value = pair.after;
      } else if (row.readings && consumed(row.readings) !== null) {
        before.input.value = row.readings.before_grams; after.input.value = row.readings.after_grams;
      }
      entry.append(fields, output);
      list.append(entry);
      return {row, before: before.input, after: after.input, output};
    }

    function refresh() {
      const current = draft();
      launcher.disabled = readOnly() || current.rows.length < 2 || !current.rows.some(row => row.eligible);
      if (!dialog.open) return null;
      const stale = current.version !== snapshot?.version || readOnly();
      const saving = Boolean(saveOperation);
      let invalid = false, incomplete = false, anyReading = false, totalTicks = 0, zeros = 0;
      const updates = [];
      for (const field of inputs) {
        const {row, before, after, output} = field;
        before.disabled = after.disabled = stale || saving;
        const result = state(field);
        const prior = row.notEaten ? '已标为未食用' : row.grams ? `原份量 ${row.grams} 克` : '原份量待填';
        let line;
        if (result.error) {
          line = result.error; invalid = true;
        } else if (result.incomplete) {
          line = '还差一次读数，可暂存后再填。'; incomplete = true;
        } else if (result.empty) {
          line = prior + '。';
        } else {
          const {grams, readings} = result;
          totalTicks += Math.round(grams * 100);
          if (grams === 0) zeros++;
          line = grams > 0 ? `实际食用 ${weight.format(grams)} 克。` : '实际食用 0 克。';
          if (row.grams && Number(row.grams) !== grams) line += `（${prior}）`;
          const unchanged = row.readings && row.readings.before_grams === readings.before_grams
            && row.readings.after_grams === readings.after_grams;
          if (!unchanged) updates.push({id: row.id, className: row.className, readings, grams});
        }
        output.textContent = line;
        output.classList.toggle('error', Boolean(result.error));
        anyReading ||= !result.empty;
      }
      status.classList.toggle('error', stale || invalid);
      if (stale) status.textContent = '菜品或份量已变更，请关闭后重新核对。';
      else if (invalid) status.textContent = '请先修正标出的读数。';
      else if (incomplete) status.textContent = '补齐餐前和餐后读数后可采用。可暂存在本页，也可保存称量草稿后重开网页继续。';
      else if (!anyReading) status.textContent = '未填写的菜品保留原份量。';
      else {
        status.textContent = `已填写菜品的实吃合计 ${weight.format(totalTicks / 100)} 克。`;
        if (zeros) status.textContent += ' 实吃 0 克的菜将标为未食用。';
      }
      adopt.disabled = saving || stale || invalid || incomplete || !updates.length;
      hold.disabled = saving || stale || invalid;
      save.disabled = saving || stale || invalid || !anyReading;
      return adopt.disabled ? null : updates;
    }

    launcher.addEventListener('click', () => {
      if (launcher.disabled || readOnly()) return;
      snapshot = draft();
      list.replaceChildren();
      inputs = snapshot.rows.map(createRow).filter(Boolean);
      dialog.showModal();
      refresh();
      inputs[0]?.before.focus();
    });
    dialog.addEventListener('input', refresh);
    const cancelSaving = () => { saveOperation?.abort(); saveOperation = null; };
    dialog.addEventListener('cancel', cancelSaving);
    dialog.addEventListener('close', () => {
      if (!dialog.open) { cancelSaving(); snapshot = null; inputs = []; }
    });
    cancel.addEventListener('click', () => { cancelSaving(); dialog.close(); });
    hold.addEventListener('click', () => {
      refresh();
      if (hold.disabled) return;
      for (const {row, before, after} of inputs) {
        pending.set(row.key, {className: row.className, oldGrams: row.grams, method: row.method,
          before: before.value, after: after.value});
      }
      const saved = inputs.filter(({before, after}) => before.value || after.value).length;
      dialog.close();
      onHold(saved);
    });
    save.addEventListener('click', async () => {
      refresh();
      if (save.disabled) return;
      const pairs = inputs.map(({row, before, after}) => ({id:row.id,
        before:before.value ? before.valueAsNumber : null, after:after.value ? after.valueAsNumber : null}));
      const operation = new AbortController();
      saveOperation = operation;
      refresh();
      try {
        const saved = await persist(pairs, operation.signal);
        if (!operation.signal.aborted && saved) dialog.close();
      } catch (error) {
        if (operation.signal.aborted) return;
        saveOperation = null;
        refresh();
        status.textContent = error.message;
        status.classList.add('error');
      } finally {
        if (saveOperation === operation) { saveOperation = null; refresh(); }
      }
    });
    adopt.addEventListener('click', () => {
      const updates = refresh();
      if (!updates) return;
      for (const field of inputs) pending.delete(field.row.key);
      dialog.close();
      apply(updates);
    });
    function restore(pairs) {
      const byId = new Map(pairs.map(pair => [pair.id, pair]));
      for (const row of draft().rows) {
        const pair = byId.get(row.id);
        if (!pair || !row.eligible) continue;
        pending.set(row.key, {className:row.className, oldGrams:row.grams, method:row.method,
          before:pair.before ?? '', after:pair.after ?? ''});
      }
      launcher.click();
    }
    return {refresh, restore, forget: row => pending.delete(row)};
  }

  function validSavedReadings(pair) {
    return pair && (pair.before === null || hundredths(pair.before) !== null)
      && (pair.after === null || hundredths(pair.after) !== null)
      && (pair.before === null || pair.after === null || pair.before >= pair.after);
  }

  window.plateLeftovers = {create, consumed, description, validSavedReadings};
})();
