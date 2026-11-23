'use strict';

(() => {
  const limit = 20;

  function node(tag, className, text) {
    const control = document.createElement(tag);
    if (className) control.className = className;
    if (text) control.textContent = text;
    return control;
  }

  function label(text, control) {
    const wrapper = node('div');
    const caption = node('label', '', text);
    caption.htmlFor = control.id;
    wrapper.append(caption, control);
    return wrapper;
  }

  function gramsField(id, className, maximum) {
    const control = node('input', className);
    control.id = id;
    control.type = 'number';
    control.min = '0';
    control.max = String(maximum);
    control.step = 'any';
    control.inputMode = 'decimal';
    return control;
  }

  function searchable(value) {
    return String(value ?? '').normalize('NFKC').trim().toLocaleLowerCase('zh-CN');
  }

  function optionText(food) {
    return food.source_label ? food.name + ' · ' + food.source_label : food.name + ' · ' + food.id;
  }

  window.recipeBuilder = function recipeBuilder({selectId, foods, getRecipe, onUse, isBusy, listSaved, onSelectSaved, onRemoveSaved, describeRecipe}) {
    const panel = node('details', 'recipe-builder');
    const shelf = node('fieldset', 'recipe-saved');
    const savedChoice = node('select', 'recipe-saved-choice');
    savedChoice.id = selectId + '-saved-recipe';
    const savedField = label('已保存的配方', savedChoice);
    const savedDetail = node('p', 'muted recipe-saved-detail');
    const savedActions = node('div', 'actions');
    const selectSaved = node('button', 'secondary recipe-saved-use', '采用已保存配方');
    const editSaved = node('button', 'secondary recipe-saved-edit', '修改并另存');
    const removeSaved = node('button', 'secondary recipe-saved-remove', '移出我的配方');
    for (const button of [selectSaved, editSaved, removeSaved]) button.type = 'button';
    savedActions.append(selectSaved, editSaved, removeSaved);
    shelf.append(node('legend', '', '我的配方'), savedField, savedDetail, savedActions);
    shelf.hidden = !(listSaved && onSelectSaved && onRemoveSaved);
    const fields = node('fieldset', 'recipe-fields');
    const name = node('input', 'recipe-name');
    name.id = selectId + '-recipe-name';
    name.type = 'text';
    name.autocomplete = 'off';
    const yieldGrams = gramsField(selectId + '-recipe-yield', 'recipe-yield', 50000);
    const ingredients = node('div', 'recipe-ingredients');
    const add = node('button', 'secondary recipe-add', '添加一种食材');
    add.type = 'button';
    const use = node('button', 'secondary recipe-use', '保存并采用配方');
    use.type = 'button';
    const actions = node('div', 'actions');
    actions.append(add, use);
    const status = node('p', 'muted recipe-status');
    status.setAttribute('role', 'status');

    fields.append(node('legend', '', '整锅用量'), label('菜名', name),
      label('整锅成品净重（克）', yieldGrams),
      node('p', 'muted', '按投入的可食克数记录食材，选择与称量时生熟状态、做法相符的来源。成品净重需扣除锅或容器。'),
      ingredients, actions);
    panel.append(node('summary', '', '自制菜配方'), shelf, fields, status);

    let library = [];
    let optionsById = new Map();
    let initialization;
    let savedSignature;
    let savedEntries = new Map();
    let editingSavedId = '';
    let dirty = false;
    let submitting = false;
    let nextRow = 0;
    let rows = [];

    function readLibrary() {
      library = [];
      optionsById = new Map();
      for (const food of foods() || []) {
        if (!food || typeof food.id !== 'string' || !food.id || typeof food.name !== 'string' || !food.name
            || optionsById.has(food.id)) continue;
        optionsById.set(food.id, food);
        library.push(food);
      }
    }

    function refreshControls() {
      fields.disabled = shelf.disabled = submitting || isBusy();
      add.disabled = rows.length >= limit;
      for (const button of [selectSaved, editSaved, removeSaved]) button.disabled = !savedChoice.value;
      for (const [index, row] of rows.entries()) {
        row.caption.textContent = '食材 ' + (index + 1);
        row.remove.setAttribute('aria-label', '移除食材 ' + (index + 1));
        row.remove.hidden = rows.length === 1;
      }
    }

    function showSavedChoice() {
      const picked = savedEntries.get(savedChoice.value);
      savedField.hidden = savedActions.hidden = !savedEntries.size;
      if (picked) {
        savedDetail.textContent = picked.recipe.ingredients.map(item =>
          (optionsById.get(item.class_name)?.name || item.class_name) + ' ' + item.grams + ' 克').join('、');
      } else {
        savedDetail.textContent = savedEntries.size ? '' : '还没有保存在本机的配方。';
      }
      refreshControls();
    }

    function refreshSaved() {
      if (shelf.hidden) return;
      let entries;
      try { entries = listSaved(); }
      catch {
        savedSignature = undefined;
        savedEntries = new Map();
        savedChoice.replaceChildren();
        showSavedChoice();
        savedDetail.textContent = '暂时无法读取本机配方。';
        return;
      }
      const signature = JSON.stringify(entries);
      if (signature === savedSignature) return;
      savedSignature = signature;
      const previous = savedChoice.value;
      savedEntries = new Map(entries.map(entry => [entry.id, entry]));
      const summaries = entries.map(({recipe}) => recipe.name + ' · '
        + (describeRecipe?.(recipe) || '成品 ' + recipe.yield_grams + ' 克'));
      const counts = new Map();
      for (const text of summaries) counts.set(text, (counts.get(text) || 0) + 1);
      const descriptions = entries.map(({recipe}, index) => describeRecipe && counts.get(summaries[index]) > 1
        ? recipe.name + ' · ' + describeRecipe(recipe, true) : summaries[index]);
      counts.clear();
      for (const text of descriptions) counts.set(text, (counts.get(text) || 0) + 1);
      savedChoice.replaceChildren(new Option('选择我的配方', ''));
      entries.forEach(({id}, index) => {
        const text = descriptions[index];
        savedChoice.add(new Option(counts.get(text) > 1 ? text + ' · 配方 ' + id.slice(-6) : text, id));
      });
      if (savedEntries.has(previous)) savedChoice.value = previous;
      showSavedChoice();
    }

    function selectedSaved() {
      const id = savedChoice.value;
      const before = savedEntries.get(id);
      refreshSaved();
      const latest = savedEntries.get(id);
      if (before && latest && JSON.stringify(before.recipe) === JSON.stringify(latest.recipe)) return latest;
      status.textContent = '已保存的配方发生变化，请重新选择。';
      return null;
    }

    function populate(row, selectedId = '') {
      const terms = searchable(row.search.value).split(/\s+/u).filter(Boolean);
      const matches = library.filter(food => {
        const aliases = Array.isArray(food.search_names) ? food.search_names.join(' ') : '';
        const value = searchable([food.name, food.source_label, food.id, aliases].join(' '));
        return terms.every(term => value.includes(term));
      });
      const texts = new Map();
      for (const food of matches) {
        const text = optionText(food);
        texts.set(text, (texts.get(text) || 0) + 1);
      }
      const prompt = matches.length ? '选择带来源的食物' : '没有匹配的食物';
      row.food.replaceChildren(new Option(prompt, ''));
      for (const food of matches) {
        const text = optionText(food);
        row.food.add(new Option(texts.get(text) > 1 ? text + ' · ' + food.id : text, food.id));
      }
      if (selectedId && matches.some(food => food.id === selectedId)) row.food.value = selectedId;
    }

    function appendIngredient(initial = null) {
      const box = node('fieldset', 'recipe-ingredient');
      const caption = node('legend');
      const prefix = selectId + '-recipe-' + (++nextRow);
      const search = node('input', 'recipe-search');
      search.type = 'search';
      search.id = prefix + '-search';
      search.placeholder = '菜名、来源或编号';
      search.autocomplete = 'off';
      const food = node('select', 'recipe-food');
      food.id = prefix + '-food';
      const grams = gramsField(prefix + '-grams', 'recipe-grams', 5000);
      const remove = node('button', 'secondary recipe-remove', '移除这项');
      remove.type = 'button';
      const row = {box, caption, search, food, grams, remove};
      box.append(caption, label('搜索参考食物', search), label('营养参考条目', food),
        label('该食材用量（克）', grams), remove);
      rows.push(row);
      ingredients.append(box);
      populate(row, initial?.class_name);
      if (initial?.grams != null) grams.value = String(initial.grams);
      search.addEventListener('input', () => {
        populate(row);
        status.textContent = '';
      });
      remove.addEventListener('click', () => {
        if (submitting || isBusy() || rows.length <= 1) return;
        const index = rows.indexOf(row);
        rows.splice(index, 1);
        box.remove();
        dirty = true;
        refreshControls();
        rows[Math.min(index, rows.length - 1)].search.focus();
      });
      return row;
    }

    function loadDraft(existing) {
      name.value = existing?.name || '';
      yieldGrams.value = existing?.yield_grams == null ? '' : String(existing.yield_grams);
      ingredients.replaceChildren();
      rows = [];
      const initial = Array.isArray(existing?.ingredients) && existing.ingredients.length ? existing.ingredients : [null];
      initial.forEach(appendIngredient);
      status.textContent = existing?.ingredients?.some(row => !optionsById.has(row.class_name))
        ? '原配方中有参考条目已不可用，请为对应食材重新选择。' : '';
    }

    function sync() {
      const existing = getRecipe?.() || null;
      const key = JSON.stringify(existing);
      readLibrary();
      if (!dirty && initialization !== key) {
        loadDraft(existing);
        editingSavedId = '';
      } else {
        for (const row of rows) populate(row, row.food.value);
      }
      initialization = key;
      refreshSaved();
      refreshControls();
    }

    function invalid(message, control) {
      status.textContent = message;
      control.focus();
      return null;
    }

    function collect() {
      const recipeName = name.value.trim();
      if (!recipeName || [...recipeName].length > 80 || /\p{C}/u.test(recipeName))
        return invalid('菜名须为 1 至 80 个可见字符。', name);
      const cooked = yieldGrams.valueAsNumber;
      if (!Number.isFinite(cooked) || cooked <= 0 || cooked > 50000)
        return invalid('成品净重须大于 0 且不超过 50000 克。', yieldGrams);
      if (!rows.length || rows.length > limit) return invalid('每个配方可添加 1 至 20 种食材。', add);
      const seen = new Map();
      const entries = [];
      readLibrary();
      for (const [index, row] of rows.entries()) {
        const number = index + 1;
        const id = row.food.value;
        if (!optionsById.has(id)) return invalid('请为食材 ' + number + ' 选择营养参考条目。', row.food);
        if (seen.has(id)) return invalid('食材 ' + number + ' 与第 ' + seen.get(id) + ' 项相同，请合并用量。', row.food);
        const grams = row.grams.valueAsNumber;
        if (!Number.isFinite(grams) || grams <= 0 || grams > 5000)
          return invalid('食材 ' + number + ' 的用量须大于 0 且不超过 5000 克。', row.grams);
        seen.set(id, number);
        const packageLabel = optionsById.get(id).package_label;
        entries.push({class_name:id, ...(packageLabel ? {package_label:{...packageLabel}} : {}), grams});
      }
      return {name:recipeName, yield_grams:cooked, ingredients:entries};
    }

    add.addEventListener('click', () => {
      if (submitting || isBusy() || rows.length >= limit) return;
      const row = appendIngredient();
      dirty = true;
      refreshControls();
      row.search.focus();
    });
    fields.addEventListener('input', () => { dirty = true; });
    fields.addEventListener('change', () => { dirty = true; });
    savedChoice.addEventListener('change', showSavedChoice);
    editSaved.addEventListener('click', () => {
      if (submitting || isBusy()) return;
      const entry = selectedSaved();
      if (!entry) return;
      loadDraft(entry.recipe);
      dirty = true;
      editingSavedId = entry.id;
      refreshControls();
      name.focus();
    });
    async function applySavedAction(remove) {
      if (submitting || isBusy()) return;
      const entry = selectedSaved();
      if (!entry) return;
      submitting = true;
      refreshControls();
      try {
        if (remove) await onRemoveSaved(entry.id);
        else await onSelectSaved(entry.id);
        if (!panel.isConnected) return;
        if (!remove && !dirty) loadDraft(getRecipe?.() || entry.recipe);
        initialization = JSON.stringify(getRecipe?.() || null);
        status.textContent = remove ? '已从我的配方移除，已保存的饮食记录仍可查看。'
          : dirty ? '已采用「' + entry.recipe.name + '」，下方仍保留未保存的配方草稿。'
            : '已采用配方，请填写本次食用克数。';
      } catch (error) {
        if (panel.isConnected) status.textContent = error?.message || '本机配方未更新，请重试。';
      } finally {
        submitting = false;
        refreshSaved();
        refreshControls();
      }
    }
    selectSaved.addEventListener('click', () => applySavedAction(false));
    removeSaved.addEventListener('click', () => applySavedAction(true));
    use.addEventListener('click', async () => {
      if (submitting || isBusy()) return;
      const recipe = collect();
      if (!recipe) return;
      submitting = true;
      refreshControls();
      status.textContent = '正在核对配方…';
      try {
        refreshSaved();
        const editing = savedEntries.get(editingSavedId);
        if (editing && JSON.stringify(editing.recipe) === JSON.stringify(recipe)) await onSelectSaved(editing.id);
        else await onUse(recipe);
        if (!panel.isConnected) return;
        dirty = false;
        editingSavedId = '';
        initialization = JSON.stringify(getRecipe?.() || null);
        status.textContent = shelf.hidden ? '已采用配方，请填入本次实际吃下的克数。'
          : '已采用配方并保存在本机，请填写本次食用克数。';
      } catch (error) {
        if (panel.isConnected) status.textContent = error?.message || '配方未保存，请核对所填用量后重试。';
      } finally {
        submitting = false;
        refreshSaved();
        refreshControls();
      }
    });
    panel.addEventListener('toggle', () => { if (panel.open && !submitting) sync(); });
    panel.addEventListener('recipecontrols', () => {
      if (panel.open && !submitting && initialization !== JSON.stringify(getRecipe?.() || null)) sync();
      else {
        if (panel.open && !submitting) refreshSaved();
        refreshControls();
      }
    });
    return panel;
  };
})();

window.recipeServings = (() => {
  const number = new Intl.NumberFormat('zh-CN', {maximumSignificantDigits:12});

  function grams(record, recipe) {
    if (!record || !recipe || record.yield_grams !== recipe.yield_grams) return null;
    const {yield_grams: batch, total_parts: total, eaten_parts: eaten} = record;
    if (!Number.isFinite(batch) || batch <= 0 || batch > 50000 || !Number.isSafeInteger(total) || total <= 0
        || !Number.isFinite(eaten) || eaten <= 0 || eaten > total) return null;
    const actual = batch * (eaten / total);
    if (!Number.isFinite(actual) || actual <= 0 || actual > 5000) return null;
    const rounded = actual >= 1 ? Number(actual.toFixed(2)) : Number(actual.toPrecision(3));
    return Math.min(batch, rounded);
  }

  function describe(record) {
    return '整锅 ' + number.format(record.yield_grams) + ' 克分成 ' + number.format(record.total_parts)
      + ' 等份，本次吃了 ' + number.format(record.eaten_parts) + ' 份';
  }

  function guide({targetId, recipe, previous, isBusy, onApply}) {
    const panel = document.createElement('details');
    panel.className = 'recipe-servings';
    const summary = document.createElement('summary');
    summary.textContent = '按配方等份换算';
    const hint = document.createElement('p');
    hint.className = 'muted';
    hint.textContent = '成品净重 ' + number.format(recipe.yield_grams) + ' 克。适合每份大小和配料比例接近的菜，半份可填 0.5。';
    const fields = document.createElement('div');
    fields.className = 'scale-fields';
    function input(key, text, step) {
      const wrapper = document.createElement('div');
      const label = document.createElement('label');
      const field = document.createElement('input');
      field.type = 'number';
      field.id = targetId + '-recipe-' + key;
      field.className = 'recipe-' + key;
      field.step = step;
      field.inputMode = step === '1' ? 'numeric' : 'decimal';
      field.min = step === '1' ? '1' : '0';
      label.htmlFor = field.id;
      label.textContent = text;
      wrapper.append(label, field);
      fields.append(wrapper);
      return field;
    }
    const total = input('total-parts', '整锅分成几等份', '1');
    const eaten = input('eaten-parts', '本次吃了几份', 'any');
    const preview = document.createElement('p');
    preview.className = 'muted recipe-portion-preview';
    preview.setAttribute('role','status');
    const apply = document.createElement('button');
    apply.type = 'button';
    apply.className = 'secondary recipe-portion-use';
    apply.textContent = '采用换算出的克数';
    apply.setAttribute('aria-controls',targetId);
    panel.append(summary, hint, fields, preview, apply);

    function details() {
      return {yield_grams:recipe.yield_grams, total_parts:total.valueAsNumber, eaten_parts:eaten.valueAsNumber};
    }
    function update() {
      const record = details();
      const amount = grams(record, recipe);
      total.disabled = eaten.disabled = isBusy();
      apply.disabled = isBusy() || amount === null;
      if (amount !== null) preview.textContent = '本次换算为 ' + number.format(amount) + ' 克。';
      else if (total.value && (!Number.isSafeInteger(record.total_parts) || record.total_parts < 1))
        preview.textContent = '整锅份数须为正整数。';
      else if (eaten.value && (record.eaten_parts <= 0 || (total.value && record.eaten_parts > record.total_parts)))
        preview.textContent = '本次份数须大于 0，且不超过整锅份数。';
      else if (total.value && eaten.value) preview.textContent = '本次换算重量须大于 0 且不超过 5000 克。';
      else preview.textContent = '';
    }
    if (grams(previous, recipe) !== null) {
      total.value = previous.total_parts;
      eaten.value = previous.eaten_parts;
    }
    for (const field of [total, eaten]) field.addEventListener('input', update);
    panel.addEventListener('recipeservingscontrols', update);
    panel.addEventListener('recipeservingsclear', () => {
      total.value = eaten.value = '';
      update();
    });
    apply.addEventListener('click', () => {
      const record = details();
      const amount = grams(record, recipe);
      if (amount === null || isBusy() || !panel.isConnected) return;
      onApply(record, amount);
    });
    update();
    return panel;
  }
  return {grams, describe, guide};
})();
