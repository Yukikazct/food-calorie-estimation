/* Local-only meal log backup and seven-day review helpers. */
(() => {
  const FORMAT = 'foodcal-meal-log-backup';
  const VERSION = 1;
  const MAX_ENTRIES = 200;
  const MAX_ITEMS = 40;
  const MAX_FILE_BYTES = 2 * 1024 * 1024;
  const WEEKDAYS = '日一二三四五六';

  const object = value => value !== null && typeof value === 'object' && !Array.isArray(value);
  const pad = value => String(value).padStart(2, '0');
  const dayKey = date => `${String(date.getFullYear()).padStart(4, '0')}-${pad(date.getMonth() + 1)}-${pad(date.getDate())}`;

  function validEntry(entry) {
    return object(entry)
      && typeof entry.id === 'string' && entry.id.length > 0 && entry.id.length <= 80
      && typeof entry.date === 'string' && /^\d{4}-\d{2}-\d{2}$/.test(entry.date)
      && typeof entry.at === 'string' && Number.isFinite(Date.parse(entry.at))
      && Number.isFinite(entry.kcal_low) && Number.isFinite(entry.kcal_high)
      && entry.kcal_low >= 0 && entry.kcal_low <= entry.kcal_high
      && Array.isArray(entry.items) && entry.items.length <= MAX_ITEMS
      && entry.items.every(item => object(item));
  }

  function unique(entries) {
    const seen = new Set();
    const kept = [];
    for (const entry of Array.isArray(entries) ? entries : []) {
      if (!validEntry(entry) || seen.has(entry.id)) continue;
      seen.add(entry.id);
      kept.push(entry);
    }
    return kept;
  }

  function recent(entries) {
    const kept = unique(entries);
    if (kept.length <= MAX_ENTRIES) return kept;
    const newest = kept.map((entry, index) => ({index, time:Date.parse(entry.at)}))
      .sort((a, b) => b.time - a.time || b.index - a.index).slice(0, MAX_ENTRIES);
    const keep = new Set(newest.map(item => item.index));
    return kept.filter((entry, index) => keep.has(index));
  }

  function payload(entries) {
    return {format:FORMAT, version:VERSION, exported_at:new Date().toISOString(), entries:recent(entries)};
  }

  function parse(text) {
    if (typeof text !== 'string') return {error:'备份文件无法读取。'};
    if (text.length > MAX_FILE_BYTES) return {error:'备份文件超过 2 MB，无法导入。'};
    let data;
    try { data = JSON.parse(text); }
    catch { return {error:'不是有效的 JSON 文件。'}; }
    if (!object(data) || data.format !== FORMAT) return {error:'不是本应用的饮食记录备份。'};
    if (data.version !== VERSION) return {error:'备份版本不支持，请使用当前版本导出的文件。'};
    if (!Array.isArray(data.entries)) return {error:'备份缺少记录列表。'};
    const entries = recent(data.entries);
    if (data.entries.length && !entries.length) return {error:'备份中没有可用的饮食记录。'};
    return {entries};
  }

  function merge(existing, incoming) {
    const current = recent(existing);
    const source = unique(incoming).sort((a, b) => Date.parse(a.at) - Date.parse(b.at));
    const known = new Set(current.map(entry => entry.id));
    const fresh = source.filter(entry => !known.has(entry.id));
    const duplicates = source.length - fresh.length;
    const room = Math.max(0, MAX_ENTRIES - current.length);
    const added = room ? fresh.slice(-room) : [];
    return {entries:current.concat(added), added, duplicates, overflow:fresh.length - added.length};
  }

  function week(entries, now = new Date()) {
    const kept = recent(entries);
    const days = [];
    let low = 0, high = 0, meals = 0, partial = 0, recorded = 0;
    for (let offset = 6; offset >= 0; offset -= 1) {
      const date = new Date(now.getFullYear(), now.getMonth(), now.getDate() - offset, 12);
      const key = dayKey(date);
      const dayEntries = kept.filter(entry => entry.date === key);
      const dayLow = Math.round(dayEntries.reduce((sum, entry) => sum + entry.kcal_low, 0) * 100) / 100;
      const dayHigh = Math.round(dayEntries.reduce((sum, entry) => sum + entry.kcal_high, 0) * 100) / 100;
      const dayPartial = dayEntries.filter(entry => entry.partial).length;
      low += dayLow;
      high += dayHigh;
      meals += dayEntries.length;
      partial += dayPartial;
      if (dayEntries.length) recorded += 1;
      days.push({date:key, label:key.slice(5), weekday:WEEKDAYS[date.getDay()],
        meals:dayEntries.length, kcal_low:dayLow, kcal_high:dayHigh, partial:dayPartial});
    }
    return {days, kcal_low:Math.round(low * 100) / 100, kcal_high:Math.round(high * 100) / 100,
      meals, partial, recorded};
  }

  window.mealLogBackup = {FORMAT, VERSION, MAX_ENTRIES, MAX_FILE_BYTES, validEntry, recent, payload, parse, merge, week, dayKey};
})();