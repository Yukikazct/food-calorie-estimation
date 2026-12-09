'use strict';

// Each example is a normal upload to the active model. Only the photo and its attribution are provided.
window.foodExamples = (() => {
  const examples = {
    chinese: {
      label: '麻婆豆腐', file: '麻婆豆腐示例.jpg', url: '/meal-example.jpg', type: 'image/jpeg',
      author: 'Archon6812', source: 'https://commons.wikimedia.org/wiki/File:Billyfoodmabodofu3.jpg',
      license: 'CC BY-SA 3.0', terms: 'https://creativecommons.org/licenses/by-sa/3.0/'
    },
    food101: {
      label: '披萨', file: '披萨示例.png', url: '/meal-example-pizza.png', type: 'image/png',
      author: 'Nutrition5k', source: 'https://github.com/google-research-datasets/Nutrition5k',
      license: 'CC BY 4.0', terms: 'https://creativecommons.org/licenses/by/4.0/'
    },
    mixed: {
      label: '中餐混盘', file: '中餐混盘示例.png', url: '/meal-example-mixed.png', type: 'image/png',
      author: 'DFood-TJ', source: 'https://doi.org/10.57760/sciencedb.28012',
      license: 'CC0 1.0', terms: 'https://creativecommons.org/publicdomain/zero/1.0/'
    }
  };
  let view = '';
  function current() {
    if (isMixedPlateMode()) return examples.mixed;
    if (profile() === 'food101' || (profile() === 'auto' && info && !unifiedReady() && !info.chinese_recognizer?.ready && info.model_ready)) return examples.food101;
    return examples.chinese;
  }

  function creditLink(label, href) {
    const link = document.createElement('a');
    link.textContent = label;
    link.href = href;
    return link;
  }

  function update() {
    const sample = current();
    const button = document.getElementById('useExample');
    const second = document.getElementById('otherExample');
    const paired = !isMixedPlateMode() && profile() === 'auto' && (unifiedReady() || (info?.model_ready && info?.chinese_recognizer?.ready));
    button.disabled = !info;
    second.hidden = !paired;
    second.disabled = !paired;
    const key = sample.url + (paired ? '+pizza' : '');
    if (view === key) return;
    view = key;
    const preview = document.getElementById('examplePreview');
    preview.src = sample.url;
    preview.alt = sample.label + '示例';
    button.textContent = '试用' + sample.label + '示例';
    const credit = document.getElementById('exampleCredit');
    credit.replaceChildren(
      creditLink(sample.author, sample.source), ' · ', creditLink(sample.license, sample.terms)
    );
    if (paired) {
      credit.append(' / ', creditLink(examples.food101.author, examples.food101.source), ' · ',
        creditLink(examples.food101.license, examples.food101.terms));
    }
  }

  async function load(second = false) {
    if (!info || busy || imageReady) return;
    const currentView = view;
    const sample = second === true ? examples.food101 : current();
    const choice = ++photoChoice;
    const modeAtClick = document.getElementById('mode').value;
    clearOversizedPhoto();
    setPickerPhoto(file);
    showLoadedPhoto();
    try {
      const response = await fetch(sample.url);
      if (!response.ok) throw Error('示例照片读取失败，可选择自己的照片。');
      const photo = new File([await response.blob()], sample.file, {type: sample.type});
      if (choice !== photoChoice || currentView !== view || busy || imageReady || cameraDialog.open ||
          modeAtClick !== document.getElementById('mode').value) return;
      selectGeneratedPhoto(photo);
    } catch (error) {
      if (choice === photoChoice && currentView === view) uploadError(error.message);
    }
  }
  document.getElementById('otherExample').addEventListener('click', () => load(true));
  return {update, load};
})();

