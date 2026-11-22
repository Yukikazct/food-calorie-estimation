// Weighed photo references stay with the exact nutrition entry on this browser.
(() => {
  'use strict';

  const keyPrefix = 'foodcal_portion_photo_v1/';
  const lockName = 'foodcal_portion_photo_writes';
  const maxPhotos = 24, maxPerDish = 6, maxThumbnailChars = 75000;
  const validGrams = n => Number.isFinite(n) && n > 0 && n <= 5000;
  const dishPrefix = id => keyPrefix + encodeURIComponent(id) + '/';

  function element(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text) node.textContent = text;
    return node;
  }

  function keysWith(prefix) {
    return Object.keys(localStorage).filter(key => key.startsWith(prefix));
  }

  function readRecord(key) {
    const raw = localStorage.getItem(key);
    if (!raw || raw.length > maxThumbnailChars + 2000) return null;
    let record;
    try { record = JSON.parse(raw); } catch { return null; }
    if (!record || typeof record.foodId !== 'string' || !key.startsWith(dishPrefix(record.foodId))
      || !validGrams(record.grams) || typeof record.vessel !== 'string'
      || !record.vessel.trim() || record.vessel.length > 60
      || !Number.isFinite(record.savedAt) || typeof record.photo !== 'string'
      || record.photo.length > maxThumbnailChars || !/^data:image\/jpeg;base64,[A-Za-z0-9+/]+=*$/.test(record.photo)) return null;
    return record;
  }

  function refreshOpen(foodId) {
    for (const panel of document.querySelectorAll('details.personal-portions[open]')) {
      if (!foodId || panel.dataset.food === foodId) panel.dispatchEvent(new Event('personalportionrefresh'));
    }
  }

  window.addEventListener('storage', event => {
    if (event.key === null || event.key.startsWith(keyPrefix)) refreshOpen();
  });

  async function writeExclusively(action) {
    if (navigator.locks) return navigator.locks.request(lockName, action);
    // Each entry owns its key. Concurrent inserts and deletes never rewrite a shared array.
    return action();
  }

  function saveRecord(record) {
    const prefix = dishPrefix(record.foodId);
    const limitMessage = '本浏览器最多保存 24 张，每道菜最多 6 张。请删除一张已有参考后重试。';
    if (keysWith(keyPrefix).length >= maxPhotos || keysWith(prefix).length >= maxPerDish) throw Error(limitMessage);
    const bytes = crypto.getRandomValues(new Uint8Array(16));
    const key = prefix + Array.from(bytes, n => n.toString(16).padStart(2, '0')).join('');
    if (localStorage.getItem(key) !== null) throw Error('未能生成新的照片编号，请重试。');
    localStorage.setItem(key, JSON.stringify(record));
    if (keysWith(keyPrefix).length > maxPhotos || keysWith(prefix).length > maxPerDish) {
      localStorage.removeItem(key);
      throw Error(limitMessage);
    }
  }

  async function thumbnail(file) {
    if (!file || file.size > 20 * 1024 * 1024 || !file.size) throw Error('请选择 20 MB 以内的单菜照片。');
    const header = new Uint8Array(await file.slice(0, 12).arrayBuffer());
    const match = (...values) => values.every((v, i) => header[i] === v);
    const webp = match(82, 73, 70, 70) && String.fromCharCode(...header.slice(8, 12)) === 'WEBP';
    if (!match(255, 216, 255) && !match(137, 80, 78, 71, 13, 10, 26, 10) && !webp) {
      throw Error('请选择 JPEG、PNG 或 WebP 照片。');
    }
    const url = URL.createObjectURL(file);
    try {
      const image = new Image();
      image.src = url;
      try { await image.decode(); } catch { throw Error('照片无法读取，请重新选择。'); }
      const canvas = document.createElement('canvas');
      const ratio = Math.min(1, 360 / Math.max(image.naturalWidth, image.naturalHeight));
      canvas.width = Math.max(1, Math.round(image.naturalWidth * ratio));
      canvas.height = Math.max(1, Math.round(image.naturalHeight * ratio));
      const ctx = canvas.getContext('2d');
      ctx.fillStyle = 'white';
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      ctx.drawImage(image, 0, 0, canvas.width, canvas.height);
      // Canvas re-encodes pixels, dropping original metadata, orientation tags and GPS.
      for (const quality of [.8, .6, .4]) {
        const photo = canvas.toDataURL('image/jpeg', quality);
        if (photo.startsWith('data:image/jpeg;base64,') && photo.length <= maxThumbnailChars) return photo;
      }
      throw Error('照片缩略图超过本机存储限制，请裁切到单道菜后重试。');
    } finally { URL.revokeObjectURL(url); }
  }

  function storageMessage(error) {
    if (error?.name === 'QuotaExceededError') return '本机存储空间已满，请删除旧照片后重试。';
    if (error?.name === 'SecurityError') return '浏览器禁止访问本机存储，请检查浏览器设置。';
    return error?.message || '无法访问本机存储，请重试。';
  }

  window.personalPortionGuide = function personalPortionGuide({foodId, name, onApply, isBusy = () => false}) {
    if (!foodId || !name || typeof onApply !== 'function') throw Error('个人参考需要明确的营养条目。');
    const panel = element('details', 'personal-portions');
    panel.dataset.food = foodId;
    const list = element('div', 'personal-portion-list');
    const form = element('form', 'personal-portion-form');
    form.noValidate = true;
    const fields = element('fieldset', 'personal-portion-fields');
    const status = element('p', 'muted personal-portion-status');
    status.setAttribute('role', 'status');
    function labeledInput(title, type, className) {
      const label = element('label', '', title);
      const input = element('input', className);
      input.type = type; input.required = true;
      label.append(input); fields.append(label);
      return input;
    }
    fields.append(element('legend', '', '添加一张实称参考'));
    const file = labeledInput('单菜照片', 'file', 'personal-portion-file');
    file.accept = 'image/jpeg,image/png,image/webp';
    const grams = labeledInput('扣除餐具后的实称净重（克）', 'number', 'personal-portion-grams');
    grams.min = '0'; grams.max = '5000'; grams.step = 'any';
    const vessel = labeledInput('餐具或容器', 'text', 'personal-portion-vessel');
    vessel.maxLength = 60; vessel.placeholder = '例如：家里的 15 厘米白碗';
    const save = element('button', 'secondary personal-portion-save', '保存实称照片');
    save.type = 'submit';
    fields.append(save); form.append(fields);
    panel.append(element('summary', '', '我的实称照片'),
      element('p', 'muted', name + '的参考照片仅保存在当前浏览器。请用相同餐具和相近视角对照食用量。'),
      list, form, status);
    let saving = false;

    function render() {
      list.replaceChildren();
      try {
        const cards = keysWith(dishPrefix(foodId)).map(key => [key, readRecord(key)])
          .filter(([, record]) => record?.foodId === foodId).sort((a, b) => b[1].savedAt - a[1].savedAt);
        for (const [key, record] of cards) {
          const card = element('article', 'personal-portion-card');
          const photo = element('img', 'personal-portion-image');
          photo.alt = name + '，' + record.vessel + '，实称 ' + record.grams + ' 克';
          photo.src = record.photo;
          const use = element('button', 'secondary personal-portion-use', '采用 ' + record.grams + ' 克');
          use.type = 'button';
          use.addEventListener('click', () => {
            if (isBusy() || saving || !panel.isConnected) return;
            try {
              const current = readRecord(key);
              if (!current || current.foodId !== foodId) {
                render(); status.textContent = '这张参考已删除。'; return;
              }
              if (!photo.complete || !photo.naturalWidth) {
                status.textContent = '参考照片尚未载入，请稍后重试。'; return;
              }
              onApply(current.grams);
              status.textContent = '已采用参考份量，可按本餐实际食用量修改。';
            } catch (error) { status.textContent = storageMessage(error); }
          });
          const remove = element('button', 'secondary personal-portion-delete', '删除');
          remove.type = 'button';
          remove.setAttribute('aria-label', '删除' + photo.alt);
          remove.addEventListener('click', async () => {
            if (isBusy() || saving) return;
            try {
              await writeExclusively(() => localStorage.removeItem(key));
              status.textContent = '已删除参考照片。';
              refreshOpen(foodId);
            } catch (error) { status.textContent = storageMessage(error); }
          });
          const actions = element('div', 'actions'); actions.append(use, remove);
          card.append(photo, element('p', '', record.vessel), actions);
          list.append(card);
        }
      } catch (error) { status.textContent = storageMessage(error); }
    }

    form.addEventListener('submit', async event => {
      event.preventDefault();
      if (saving || isBusy()) return;
      const selected = file.files[0], amount = grams.valueAsNumber, description = vessel.value.trim();
      if (!selected) { status.textContent = '请选择一张实称单菜照片。'; file.focus(); return; }
      if (!validGrams(amount)) { status.textContent = '实称净重须大于 0 且不超过 5000 克。'; grams.focus(); return; }
      if (!description || description.length > 60) { status.textContent = '请填写 60 字以内的餐具或容器描述。'; vessel.focus(); return; }
      saving = true; fields.disabled = true;
      status.textContent = '正在生成本机缩略图…';
      try {
        const photo = await thumbnail(selected);
        await writeExclusively(() => {
          if (!panel.isConnected) throw Error('菜品已切换，请在所选菜品中重新保存。');
          saveRecord({foodId, grams: amount, vessel: description, photo, savedAt: Date.now()});
        });
        form.reset();
        status.textContent = '实称照片已保存到当前浏览器。';
        refreshOpen(foodId);
      } catch (error) { status.textContent = storageMessage(error); }
      finally { saving = false; fields.disabled = false; }
    });
    panel.addEventListener('personalportionrefresh', render);
    panel.addEventListener('toggle', () => { if (panel.open) render(); });
    return panel;
  };
})();
