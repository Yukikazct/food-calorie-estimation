'use strict';

window.mealTiming = (() => {
  const types = new Map([['breakfast', '早餐'], ['lunch', '午餐'], ['dinner', '晚餐'], ['snack', '加餐']]);
  const pad = value => String(value).padStart(2, '0');
  function localMinute(date) {
    return `${String(date.getFullYear()).padStart(4, '0')}-${pad(date.getMonth()+1)}-${pad(date.getDate())}T${pad(date.getHours())}:${pad(date.getMinutes())}`;
  }

  function parseTime(value, now) {
    if (!/^\d{4}-\d\d-\d\dT\d\d:\d\d$/.test(value)) throw Error('请填写完整的进餐日期和时间。');
    const date = new Date(value);
    if (!Number.isFinite(date.getTime()) || localMinute(date) !== value) throw Error('所选日期或本地时间无效，请核对。');
    if (date > now) throw Error('进餐时间不能晚于现在。');
    return date;
  }

  function fields(date, type) {
    const local = localMinute(date);
    return {at:date.toISOString(), date:local.slice(0, 10), local_time:local.slice(11),
      ...(types.has(type) ? {meal_type:type} : {})};
  }

  function recordedMinute(entry) {
    const clock = /^(?:[01]\d|2[0-3]):[0-5]\d$/.test(entry.local_time || '')
      ? entry.local_time : localMinute(new Date(entry.at)).slice(11);
    return entry.date + 'T' + clock;
  }

  function create(onChange) {
    const panel = document.getElementById('mealTiming'), summary = document.getElementById('mealTimingSummary');
    const mode = document.getElementById('mealTimeMode'), custom = document.getElementById('mealTimeCustom');
    const time = document.getElementById('mealOccurredAt'), type = document.getElementById('mealType');
    const error = document.getElementById('mealTimingError');
    const signature = () => JSON.stringify([mode.value, mode.value === 'custom' ? time.value : '', type.value]);
    const defaultTime = () => mode.value === 'now' && !type.value;
    const selectedTime = now => mode.value === 'custom' ? parseTime(time.value, now) : now;

    function refresh() {
      custom.hidden = mode.value !== 'custom'; time.disabled = custom.hidden;
      time.max = localMinute(new Date());
      const when = custom.hidden ? '当前时间' : time.value.replace('T', ' ') || '待填进餐时间';
      summary.textContent = [when, types.get(type.value)].filter(Boolean).join(' · ');
      error.hidden = true; error.textContent = '';
    }
    function changed() { refresh(); onChange(true); }
    mode.addEventListener('change', () => {
      if (mode.value === 'custom' && !time.value) time.value = localMinute(new Date());
      changed();
    });
    time.addEventListener('input', changed); type.addEventListener('change', changed);
    time.addEventListener('focus', () => { time.max = localMinute(new Date()); });
    refresh();
    return {
      signature, defaultTime,
      matchesOccurrence(item, today) {
        if (mode.value === 'custom') return item.minute === time.value && item.type === type.value;
        return item.minute.slice(0, 10) === today && (!type.value || type.value === item.type);
      },
      cutoff() {
        try { return selectedTime(new Date()).getTime(); }
        catch { return -Infinity; }
      },
      read(now) {
        try {
          return fields(selectedTime(now), type.value);
        } catch (err) {
          panel.open = true; time.focus();
          error.textContent = err.message; error.hidden = false;
          throw err;
        }
      },
      reset() {
        mode.value = 'now'; type.value = ''; time.value = ''; refresh(); onChange(false);
      },
    };
  }
  function editor({changeLog, report, onSaved}) {
    const form = document.getElementById('mealLogRetime'), diary = document.getElementById('mealLog');
    const input = document.getElementById('mealLogRetimeAt'), type = document.getElementById('mealLogRetimeType');
    const submit = document.getElementById('mealLogRetimeSave');
    for (const option of document.getElementById('mealType').options) type.add(option.cloneNode(true));
    let editing = null;
    function setPending(value) { input.disabled = value; type.disabled = value; submit.disabled = value; }
    function close() { editing = null; form.hidden = true; setPending(false); }
    document.getElementById('mealLogRetimeCancel').addEventListener('click', () => { close(); report('已取消修改。'); });
    input.addEventListener('focus', () => { input.max = localMinute(new Date()); });
    form.addEventListener('submit', async event => {
      event.preventDefault();
      const session = editing;
      if (!session || submit.disabled) return;
      const entry = session.entry;
      const updated = {...entry};
      if (input.value !== session.originalMinute) {
        try { Object.assign(updated, fields(parseTime(input.value, new Date()))); }
        catch (error) { report(error.message, true); input.focus(); return; }
      } else if (Date.parse(entry.at) > Date.now()) {
        report('进餐时间不能晚于现在。', true); input.focus(); return;
      }
      if (type.value !== session.originalType) {
        if (type.value) updated.meal_type = type.value;
        else delete updated.meal_type;
      }
      setPending(true);
      try {
        await changeLog(entries => {
          if (session !== editing || !diary.open) return;
          const current = entries.find(item => item.id === entry.id);
          if (JSON.stringify(current) !== session.snapshot) throw Error('这餐记录已变更或删除，请重新查看。');
          if (JSON.stringify(updated) !== session.snapshot) return entries.map(item => item.id === entry.id ? updated : item);
        });
        if (session !== editing || !diary.open) return;
        close(); onSaved(updated.date);
      } catch (error) {
        if (editing === session) {
          setPending(false);
          const reason = ['QuotaExceededError', 'SecurityError'].includes(error.name)
            ? '浏览器无法写入本机存储，请检查存储空间及权限。' : error.message;
          report('修改未保存。' + reason, true);
        }
      }
    });
    return {
      close,
      start(entry) {
        const originalMinute = recordedMinute(entry);
        const originalType = types.has(entry.meal_type) ? entry.meal_type : '';
        editing = {entry, originalMinute, originalType, snapshot:JSON.stringify(entry)};
        setPending(false); input.value = originalMinute; type.value = originalType;
        report(''); form.hidden = false; input.focus();
      },
      reconcile(entries) {
        if (!editing) return;
        const current = entries.find(entry => entry.id === editing.entry.id);
        if (JSON.stringify(current) !== editing.snapshot) {
          close(); report('这餐记录已变更或移除，请查看最新记录。');
        }
      },
    };
  }
  return {create, editor, parseTime, fields, localMinute, recordedMinute, typeLabel: key => types.get(key)};
})();
