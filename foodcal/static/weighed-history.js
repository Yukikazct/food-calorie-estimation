'use strict';

window.weighedHistory = (() => {
  const weighed = new Set(['scale_net', 'plate_scale', 'plate_measured']);
  const dateTime = new Intl.DateTimeFormat('zh-CN', {
    year: 'numeric', month: '2-digit', day: '2-digit', hour: '2-digit', minute: '2-digit', hour12: false,
  });
  const formatGrams = new Intl.NumberFormat('zh-CN', {maximumSignificantDigits: 10});

  function samples(entries, foodId, matchesNutrition, cutoff) {
    const records = [];
    const now = Date.now();
    if (cutoff !== undefined && !Number.isFinite(cutoff)) return records;
    for (const entry of entries) {
      const time = Date.parse(entry.at);
      if (!Number.isFinite(time) || time > now || (cutoff !== undefined && time >= cutoff)) continue;
      entry.items.forEach((item, index) => {
        if (item?.class_name !== foodId || item.status === 'excluded'
            || !Number.isFinite(item.grams) || item.grams <= 0 || item.grams > 5000 || !matchesNutrition(item)) return;
        const beforeAfter = item.portion_method === 'leftover_difference'
          && window.plateLeftovers?.consumed(item.leftover_weights) === item.grams;
        if (!weighed.has(item.portion_method) && !beforeAfter) return;
        const readings = beforeAfter ? [item.leftover_weights.before_grams, item.leftover_weights.after_grams] : [];
        const key = JSON.stringify([entry.id, entry.at, index, foodId, item.portion_method, item.grams, ...readings]);
        records.push({key, entryId: entry.id, time, grams: item.grams});
      });
    }
    return records;
  }

  // Keep distinct measured portions if the most recent meal recorded this food more than once.
  function latest(records) {
    const recent = records.reduce((best, record) => !best || record.time >= best.time ? record : best, null);
    if (!recent) return [];
    const byGrams = new Map();
    for (const record of records) {
      if (record.time === recent.time && record.entryId === recent.entryId) byGrams.set(record.grams, record);
    }
    return [...byGrams.values()];
  }

  function guide({foodId, name, readDiary, matchesNutrition, isBusy, getCutoff = () => undefined, getApplied, onApply, onExpired}) {
    const panel = document.createElement('div');
    panel.className = 'weighed-history';
    const caption = document.createElement('p');
    caption.className = 'muted';
    const actions = document.createElement('div');
    actions.className = 'actions';
    panel.append(caption, actions);

    function update(entries) {
      const all = samples(entries, foodId, matchesNutrition, getCutoff());
      const key = getApplied();
      if (key && !all.some(record => record.key === key)) onExpired();
      const available = latest(all);
      actions.replaceChildren();
      panel.hidden = !available.length;
      if (panel.hidden) return;
      caption.textContent = name + '上次实称 · ' + dateTime.format(available[0].time)
        + (available.length > 1 ? '（同餐分开称了多份）' : '');
      for (const record of available) {
        const use = document.createElement('button');
        use.type = 'button';
        use.className = 'secondary weighed-history-use';
        use.textContent = '用 ' + formatGrams.format(record.grams) + ' 克作本次参考';
        use.disabled = isBusy();
        use.addEventListener('click', () => {
          if (isBusy() || !use.isConnected) return;
          const current = readDiary();
          const allowed = latest(samples(current, foodId, matchesNutrition, getCutoff()));
          if (allowed.some(sample => sample.key === record.key)) onApply(record);
          else update(current);
        });
        actions.append(use);
      }
    }

    panel.addEventListener('weighedhistoryrefresh', event => update(event.detail));
    update(readDiary());
    return panel;
  }

  function refresh(entries) {
    for (const panel of document.querySelectorAll('.weighed-history')) {
      panel.dispatchEvent(new CustomEvent('weighedhistoryrefresh', {detail: entries}));
    }
  }
  function contains(entries, foodId, key, matchesNutrition, cutoff) {
    return samples(entries, foodId, matchesNutrition, cutoff).some(record => record.key === key);
  }

  return {guide, refresh, contains};
})();
