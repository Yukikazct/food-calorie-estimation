'use strict';

(() => {
  const formatted = new Intl.NumberFormat('zh-CN', {maximumFractionDigits: 2});
  const isId = id => typeof id === 'string' && /^label_[0-9a-f]{32}$/.test(id);
  function read(label) {
    if (!label || typeof label.name !== 'string' || !['kcal', 'kJ'].includes(label.unit)) return null;
    const name = label.name.trim();
    const {energy, unit, basis_grams: basis, package_grams: net = null} = label;
    if (!name || [...name].length > 80 || /\p{C}/u.test(name)) return null;
    if (!Number.isFinite(energy) || energy < 0 || energy > 209200 || !Number.isFinite(basis)
        || basis <= 0 || basis > 5000 || (net !== null && (!Number.isFinite(net) || net <= 0 || net > 5000))) return null;
    const density = energy * 100 / basis / (unit === 'kJ' ? 4.184 : 1);
    if (!Number.isFinite(density) || density > 1000 + 1e-9) return null;
    return {name, energy, unit, basis_grams: basis, package_grams: net};
  }

  function description(label, includeName = true) {
    const unit = label.unit === 'kJ' ? '千焦' : '千卡';
    const name = includeName ? label.name + ' · ' : '';
    return `包装营养成分表 · ${name}每 ${label.basis_grams} 克标示 ${label.energy} ${unit}`;
  }

  function node(tag, className, text) {
    const control = document.createElement(tag);
    if (className) control.className = className;
    if (text) control.textContent = text;
    return control;
  }

  function recordedLabel(item) {
    if (!isId(item?.class_name)) return null;
    const label = read(item.package_label);
    if (!label || label.name !== item.name || !Number.isFinite(item.grams) || item.grams <= 0 || item.grams > 5000
        || !Number.isFinite(item.kcal_low) || item.kcal_low < 0 || item.kcal_low !== item.kcal_high) return null;
    const expected = label.energy / label.basis_grams * item.grams / (label.unit === 'kJ' ? 4.184 : 1);
    return Math.abs(expected - item.kcal_low) <= 0.00500001 ? label : null;
  }

  function diaryLabels(entries) {
    const byId = new Map(), signatures = new Map(), conflicts = new Set();
    for (let i = entries.length - 1; i >= 0; i--) {
      for (const item of entries[i].items) {
        if (!isId(item?.class_name)) continue;
        const label = read(item.package_label);
        if (!label || label.name !== item.name) continue;
        const signature = JSON.stringify(label);
        if (signatures.has(item.class_name) && signatures.get(item.class_name) !== signature) conflicts.add(item.class_name);
        signatures.set(item.class_name, signature);
        if (!recordedLabel(item)) continue;
        if (!byId.has(item.class_name)) byId.set(item.class_name, {id:item.class_name, signature, label});
      }
    }
    const distinct = new Set();
    return [...byId.values()].filter(record => {
      if (conflicts.has(record.id) || distinct.has(record.signature)) return false;
      distinct.add(record.signature); return true;
    });
  }

  function productSpec(label) {
    return `每 ${label.basis_grams} 克含 ${label.energy} ${label.unit === 'kJ' ? '千焦' : '千卡'} · `
      + (label.package_grams === null ? '未填包装净含量' : `每包 ${label.package_grams} 克`);
  }

  function photoCrop(file, isBusy, onChange) {
    const panel = node('details', 'package-label-crop');
    panel.hidden = true;
    const frame = node('div', 'package-label-crop-frame');
    const image = node('img');
    image.alt = '待识别的包装照片'; image.draggable = false;
    const box = node('div', 'package-label-crop-box');
    const restore = node('button', 'secondary package-label-crop-reset', '改用整张照片');
    restore.type = 'button';
    const status = node('p', 'muted package-label-crop-status');
    status.setAttribute('role', 'status');
    let crop = null, drag = null, previewURL = null;

    function show(bounds) {
      box.hidden = !bounds;
      restore.hidden = !crop;
      if (!bounds) return;
      box.style.left = `${bounds[0] * 100}%`;
      box.style.top = `${bounds[1] * 100}%`;
      box.style.width = `${(bounds[2] - bounds[0]) * 100}%`;
      box.style.height = `${(bounds[3] - bounds[1]) * 100}%`;
    }

    function point(event) {
      const bounds = image.getBoundingClientRect();
      const limit = value => Math.max(0, Math.min(1, value));
      return [limit((event.clientX - bounds.left) / bounds.width),
        limit((event.clientY - bounds.top) / bounds.height)];
    }

    function selection(start, end) {
      return [Math.min(start[0], end[0]), Math.min(start[1], end[1]),
        Math.max(start[0], end[0]), Math.max(start[1], end[1])];
    }

    frame.addEventListener('pointerdown', event => {
      if (event.button !== 0 || drag || isBusy() || !image.naturalWidth) return;
      drag = {id: event.pointerId, start: point(event)};
      frame.setPointerCapture(event.pointerId);
      show(selection(drag.start, drag.start));
    });
    frame.addEventListener('pointermove', event => {
      if (drag?.id === event.pointerId) show(selection(drag.start, point(event)));
    });
    frame.addEventListener('pointerup', event => {
      if (drag?.id !== event.pointerId) return;
      const bounds = selection(drag.start, point(event));
      drag = null;
      const width = (bounds[2] - bounds[0]) * image.naturalWidth;
      const height = (bounds[3] - bounds[1]) * image.naturalHeight;
      if (width >= 20 && height >= 20) {
        crop = bounds; status.textContent = '将读取框内区域。'; onChange();
      } else {
        status.textContent = '请框住完整的营养表。';
      }
      show(crop);
    });
    frame.addEventListener('pointercancel', () => { drag = null; show(crop); });
    restore.addEventListener('click', () => {
      crop = null; status.textContent = '将读取整张照片。'; show(crop); onChange();
    });
    file.addEventListener('change', () => {
      const photo = file.files[0];
      crop = null; drag = null; show(crop);
      status.textContent = ''; panel.open = false; panel.hidden = true;
      if (previewURL) URL.revokeObjectURL(previewURL);
      previewURL = null;
      image.removeAttribute('src');
      if (!photo || photo.size > 8_000_000) return;
      const url = URL.createObjectURL(photo);
      previewURL = url;
      const release = () => {
        URL.revokeObjectURL(url);
        if (previewURL === url) previewURL = null;
      };
      image.onload = () => {
        release();
        if (file.files[0] === photo) panel.hidden = false;
      };
      image.onerror = release;
      image.src = url;
    });
    frame.append(image, box);
    panel.append(node('summary', '', '圈选照片里的营养表'),
      node('p', 'muted', '在照片上拖出一个框，包含营养栏标题和能量数值。'),
      frame, status, restore);
    show(crop);
    return {panel, selection: () => crop};
  }

  function photoReader(scanPhoto, panel, select, isBusy, fill) {
    const section = node('details', 'package-label-photo');
    const file = node('input', 'package-label-photo-file');
    file.type = 'file'; file.accept = 'image/jpeg,image/png,image/webp';
    file.id = select.id + '-label-photo';
    const label = node('label', '', '能拍清营养成分表或净含量的照片'); label.htmlFor = file.id;
    const read = node('button', 'secondary package-label-photo-read', '读取标签');
    const use = node('button', 'secondary package-label-photo-use', '把建议填入下面的输入栏');
    read.type = use.type = 'button';
    const status = node('p', 'muted package-label-photo-status'); status.setAttribute('role', 'status');
    const columns = node('div', 'package-label-photo-columns');
    const column = node('select', 'package-label-photo-column');
    column.id = select.id + '-label-column';
    const heading = node('label', '', '照片中要使用的营养栏'); heading.htmlFor = column.id;
    columns.append(heading, column);
    let request, suggestion, dishId = select.value;
    const hasEnergy = result => Number.isFinite(result.energy) && Number.isFinite(result.basis_grams)
      && ['kcal', 'kJ'].includes(result.unit);
    const options = () => suggestion?.energy_options || [];
    const selected = () => column.value ? options()[Number(column.value)] : null;

    function showEvidence() {
      const option = selected() || suggestion;
      const lines = [option?.recognized_energy, option?.recognized_basis, suggestion?.recognized_net];
      status.textContent = [...new Set(lines.filter(Boolean))].join(' · ');
      if (options().length && !selected()) status.textContent = '已识别到标签中的可用栏位。请选择与实际食物相符的一栏。';
    }

    function refresh() {
      if (dishId !== select.value) {
        dishId = select.value;
        request?.abort(); request = null; suggestion = null; status.textContent = '';
      }
      read.disabled = isBusy() || Boolean(request) || !file.files.length;
      columns.hidden = !options().length;
      column.disabled = isBusy();
      use.hidden = !suggestion;
      use.disabled = isBusy() || !suggestion || (options().length > 0 && !selected());
    }
    function reset() {
      request?.abort(); request = null; suggestion = null; status.textContent = ''; refresh();
    }
    const crop = photoCrop(file, isBusy, reset);
    file.addEventListener('change', reset);
    section.addEventListener('toggle', () => { if (!section.open) reset(); });
    panel.addEventListener('toggle', () => { if (!panel.open) reset(); });
    column.addEventListener('change', () => { showEvidence(); refresh(); });
    read.addEventListener('click', async () => {
      if (read.disabled) return;
      const image = file.files[0], dish = select.value, bounds = crop.selection(), controller = new AbortController();
      request = controller; suggestion = null;
      const timer = setTimeout(() => controller.abort(), 65000);
      const current = () => request === controller && panel.isConnected && panel.open
        && section.open && select.value === dish && file.files[0] === image && crop.selection() === bounds;
      status.textContent = '正在本机读取标签…';
      refresh();
      try {
        const result = await scanPhoto(image, controller.signal, bounds);
        if (!current()) return;
        const hasNet = Number.isFinite(result.package_grams);
        const choices = Array.isArray(result.energy_options) ? result.energy_options.filter(hasEnergy) : [];
        if (!hasEnergy(result) && !hasNet && !choices.length) {
          status.textContent = '没读到唯一的能量与对应克数或净含量。可以直接照录包装。';
          return;
        }
        suggestion = {...result, energy_options: choices};
        const names = {serving: '每份', package: '每包'};
        column.replaceChildren(new Option('请选择营养栏', ''), ...choices.map((choice, index) => {
          const unit = choice.unit === 'kJ' ? '千焦' : '千卡';
          const prefix = choice.column === 'grams' ? '' : (names[choice.column] || '标签栏') + ' · ';
          return new Option(`${prefix}${formatted.format(choice.basis_grams)} 克含 ${formatted.format(choice.energy)} ${unit}`, String(index));
        }));
        showEvidence();
      } catch (error) {
        if (current()) status.textContent = controller.signal.aborted ? '读取超时，可重新尝试或手动填写。' : error.message;
      } finally {
        clearTimeout(timer);
        if (request === controller) { request = null; refresh(); }
      }
    });
    use.addEventListener('click', () => {
      if (use.disabled) return;
      fill({...suggestion, ...selected()});
      suggestion = null;
      status.textContent = '建议已填入。请逐项对照手上这份包装，再使用标签。';
      refresh();
    });
    section.append(node('summary', '', '从包装照片读取标签'), label, file, crop.panel, read, columns, status, use);
    refresh();
    return {section, refresh};
  }

  function create({select, target, getLabel, onSelect, isBusy, scanPhoto, readDiary = () => []}) {
    const panel = node('details', 'package-label');
    const active = node('p', 'muted package-label-active');
    const activation = node('button', 'secondary package-label-activate', '使用此包装标签');
    const notice = node('p', 'muted package-label-status');
    notice.setAttribute('role', 'status');
    activation.type = 'button';
    const recent = node('div', 'package-label-recent');
    const recentSelect = node('select', 'package-label-recent-select');
    const recentLabel = node('label', '', '用过的包装标签');
    recentSelect.id = select.id + '-recent-label'; recentLabel.htmlFor = recentSelect.id;
    const recentFilter = node('input', 'package-label-recent-filter');
    recentFilter.type = 'search'; recentFilter.placeholder = '按食品名称筛选';
    recentFilter.setAttribute('aria-label', '按名称筛选用过的包装标签');
    const recentSpec = node('p', 'muted package-label-recent-spec');
    const reuse = node('button', 'secondary package-label-recent-use', '采用记录中的标签');
    reuse.type = 'button';
    recent.append(recentLabel, recentFilter, recentSelect, recentSpec, reuse);
    recent.hidden = true;
    let records = [];

    const field = (key, text, type) => {
      const input = node('input', 'package-label-' + key);
      input.id = select.id + '-label-' + key;
      input.type = type;
      if (type === 'number') { input.step = 'any'; input.inputMode = 'decimal'; }
      const caption = node('label', '', text); caption.htmlFor = input.id;
      return {caption, input};
    };
    const name = field('name', '包装上的食品名称', 'text');
    name.input.maxLength = 80;
    const energy = field('energy', '标签标示能量', 'number');
    energy.input.min = '0';
    const basis = field('basis', '该数值对应的克数', 'number');
    basis.input.min = '0'; basis.input.value = '100';
    const net = field('net', '一包装净含量（克，可选）', 'number');
    net.input.min = '0';
    const unit = node('select', 'package-label-unit');
    unit.id = select.id + '-label-unit';
    unit.add(new Option('千焦（kJ）', 'kJ')); unit.add(new Option('千卡（kcal）', 'kcal'));
    const unitLabel = node('label', '', '能量单位'); unitLabel.htmlFor = unit.id;
    const photo = scanPhoto && photoReader(scanPhoto, panel, select, isBusy, result => {
      if (Number.isFinite(result.energy)) {
        energy.input.value = result.energy; unit.value = result.unit; basis.input.value = result.basis_grams;
      }
      if (Number.isFinite(result.package_grams)) net.input.value = result.package_grams;
    });
    const labelFields = node('div', 'package-label-fields');
    for (const {caption, input} of [energy, {caption: unitLabel, input: unit}, basis, net]) {
      const cell = node('div');
      cell.append(caption, input);
      labelFields.append(cell);
    }
    const count = field('count', '吃了几包装（可填小数）', 'number');
    count.input.min = '0';
    const use = node('button', 'secondary package-label-portion-use', '采用计算出的克数');
    use.type = 'button';
    const portion = node('div', 'package-label-portion');
    const portionResult = node('p', 'muted package-label-portion-result');
    portionResult.setAttribute('role', 'status');
    portion.append(count.caption, count.input, portionResult, use);
    let currentId = null;
    const fields = [name.input, energy.input, basis.input, unit, net.input];
    function previewChoice() {
      const selected = records.find(r => r.id === recentSelect.value);
      recentSpec.hidden = !selected;
      recentSpec.textContent = selected ? selected.label.name + ' · ' + productSpec(selected.label) : '';
      reuse.disabled = !selected || isBusy();
    }
    function renderRecent() {
      const prior = recentSelect.value;
      const query = recentFilter.value.trim().normalize('NFKC').toLocaleLowerCase();
      const matches = records.filter(r => r.label.name.normalize('NFKC').toLocaleLowerCase().includes(query));
      recentSelect.replaceChildren(new Option(matches.length ? '选择一种包装食品' : '没有匹配的标签', ''),
        ...matches.map(r => new Option(r.label.name + ' · ' + productSpec(r.label), r.id)));
      recentSelect.value = matches.some(r => r.id === prior) ? prior : '';
      previewChoice();
    }
    function loadRecent() {
      records = diaryLabels(readDiary());
      recent.hidden = !records.length;
      recentFilter.hidden = records.length <= 6;
      if (recentFilter.hidden) recentFilter.value = '';
      renderRecent();
    }
    recentFilter.addEventListener('input', renderRecent);
    recentSelect.addEventListener('change', previewChoice);
    panel.addEventListener('toggle', () => { if (panel.open) loadRecent(); });
    reuse.addEventListener('click', () => {
      if (isBusy() || !panel.isConnected) return;
      const seen = records.find(r => r.id === recentSelect.value);
      if (!seen) return;
      const live = diaryLabels(readDiary()).find(r => r.id === seen.id && r.signature === seen.signature);
      const existing = getLabel(seen.id);
      if (!live || (existing && JSON.stringify(read(existing)) !== live.signature)) {
        loadRecent();
        notice.className = 'error package-label-status';
        notice.textContent = '这条历史标签已变更或删除，请重新选择或照录包装。'; return;
      }
      onSelect(live.label, live.id);
      // Reusing the source starts a fresh portion, even when the old draft used the same label.
      currentId = null; refresh();
      target.value = ''; target.dispatchEvent(new Event('input', {bubbles:true}));
      count.input.value = ''; refresh();
      recentSelect.value = ''; previewChoice();
      notice.textContent = '已采用日记中的包装标签，请填写本次实际食用量。';
      (portion.hidden ? target : count.input).focus();
    });

    function foodGrams() {
      const netGrams = getLabel(select.value)?.package_grams;
      const grams = netGrams * count.input.valueAsNumber;
      return Number.isFinite(grams) && grams > 0 && grams <= 5000 ? Number(grams.toFixed(2)) : 0;
    }
    function refresh() {
      const label = getLabel(select.value);
      if (select.value !== currentId) {
        currentId = select.value;
        notice.textContent = '';
        notice.className = 'muted package-label-status';
        if (label) {
          name.input.value = label.name; energy.input.value = label.energy; unit.value = label.unit;
          basis.input.value = label.basis_grams; net.input.value = label.package_grams ?? '';
          count.input.value = '';
        }
      }
      active.textContent = label ? description(label) : '';
      active.hidden = !label;
      portion.hidden = !(label?.package_grams > 0) || target.hidden;
      const grams = foodGrams();
      use.disabled = isBusy() || !grams || target.hidden || portion.hidden;
      for (const control of [...fields, activation, count.input]) control.disabled = isBusy();
      recentSelect.disabled = recentFilter.disabled = isBusy();
      photo?.refresh();
      previewChoice();
      portionResult.textContent = grams
        ? `按每包 ${formatted.format(label.package_grams)} 克换算为 ${formatted.format(grams)} 克`
        : '请输入食用包装数，换算重量需大于 0 克且不超过 5000 克。';
    }

    activation.addEventListener('click', () => {
      if (isBusy()) return;
      const label = read({name: name.input.value, energy: energy.input.valueAsNumber,
        unit: unit.value, basis_grams: basis.input.valueAsNumber,
        package_grams: net.input.value ? net.input.valueAsNumber : null});
      if (!label) {
        notice.className = 'error package-label-status';
        notice.textContent = '请核对食品名称、克数、能量值和单位。输入对应的质量，换算后须在 0 至 1000 千卡/100 克之间。';
        return;
      }
      const existing = getLabel(select.value);
      if (JSON.stringify(label) !== JSON.stringify(existing)) {
        onSelect(label);
        refresh();
        count.input.value = '1';
        refresh();
      }
      notice.className = 'muted package-label-status';
      notice.textContent = '已采用包装营养成分表。请核对实际食用克数。';
      (portion.hidden ? target : count.input).focus();
    });
    count.input.addEventListener('input', refresh);
    panel.addEventListener('packagelabelcontrols', refresh);
    use.addEventListener('click', () => {
      const grams = foodGrams();
      if (isBusy() || !grams || target.hidden || portion.hidden) return;
      target.value = String(grams);
      target.dispatchEvent(new CustomEvent('input', {bubbles: true,
        detail: {servingFood: select.value, portionMethod: 'package_net'}}));
      panel.open = false;
      target.focus();
    });
    panel.append(node('summary', '', '使用食品包装上的营养标签'),
      node('p', 'muted', '照录手上这一款产品的原始能量值。若写着每份，填该份的克数。仅标每毫升时需先取得对应的质量。'),
      recent, active, name.caption, name.input, labelFields, activation, notice, portion);
    if (photo) recent.after(photo.section);
    refresh();
    return panel;
  }

  window.foodPackageLabels = {isId, read, recordedLabel, diaryLabels, description, productSpec, create};
})();
