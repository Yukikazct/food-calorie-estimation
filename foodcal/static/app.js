'use strict';
const $ = id => document.getElementById(id);
function openLinkedDiary() {
  if (location.hash === '#mealLog') $('mealLog').open = true;
}
$('diaryLink').addEventListener('click', () => { setAnalysisMode(false); $('mealLog').open = true; });
window.addEventListener('hashchange', openLinkedDiary);
openLinkedDiary();
const SVG = 'http://www.w3.org/2000/svg';
const MAX_ITEMS = 12, MAX_POINTS = 32;
const MAX_PHOTO_BYTES = 8_000_000, MAX_PHOTO_PIXELS = 20_000_000, RESIZED_PHOTO_EDGE = 4096;
const REQUEST_TIMEOUT_MS = 90000;
const colors = ['#376847', '#ab5929', '#435ba5', '#86479a', '#267d85', '#96661f'];
let info, file = null, previewURL = null, busy = false, imageReady = false;
let items = [], draft = [], editingId = null, nextItem = 1, revision = 0;
let keyboardCursor = [.5, .5], keyboardFocus = false;
let pendingDetection = false, detecting = false, serverRegionWarnings = [];
let pendingMass = false, profileInitialized = false, openFoodCatalog = [];
let pendingComponents = false, componentOperation = null, componentPhase = 'idle', uploadGeneration = 0;
let photoChoice = 0;
let mixedMode = location.pathname === '/mixed-plate';
function isMixedPlateMode() { return mixedMode; }
let oversizedPhoto = null;
let imagePredictions = [];
let chinesePlateResult = null;
let plateQuestion = null, plateAnswer = null;
let regionalCandidates = [];
let selectedGroups = new Set(), activeOperation = null, nextOperation = 1, lastDetectionMetadata = null;
let lastMealEstimate = null, lastSingleEstimate = null;
let appliedPlatePortions = null;
const savedMealDrafts = new Map();
const savingMealModes = new Set();
let mealLogDate = '';
let mealLogEdit = null;
let pendingMealLogImport = null;
const MEAL_LOG_KEY = 'foodcal_meals_v1';
const plateDerivedMethods = new Set(['net_difference', 'conditional_menu']);
const photoHistoryMethods = new Map([
  ['photo_model', 'photo_model_history'], ['fused_photo_model', 'fused_photo_model_history'],
  ['retrieved_portion', 'retrieved_portion_history'], ['ingredient_photo_model', 'ingredient_photo_model_history'],
  ['ingredient_retrieval', 'ingredient_retrieval_history'],
]);
const photoWeightMethods = new Set([...photoHistoryMethods.keys(), ...photoHistoryMethods.values()]);
const weighedPhotoEvidence = new WeakMap();
const portionMethodLabels = new Map([
  ['history_portion','上次记录的份量参考'],
  ['photo_model','照片模型估重'], ['photo_model_history','上次照片模型估重'],
  ['fused_photo_model','照片融合估重'], ['fused_photo_model_history','上次照片融合估重'],
  ['retrieved_portion','按本餐照片检索的同菜实称参考'], ['retrieved_portion_history','上次照片检索的同菜份量参考'],
  ['ingredient_photo_model','按已选食材照片估重'], ['ingredient_photo_model_history','上次已选食材的照片估重'],
  ['ingredient_retrieval','同食材照片与实称样本估重'], ['ingredient_retrieval_history','上次同食材照片与实称样本估重'],
  ['piece_weight','自称样本按件换算'],
  ['recipe_servings','配方等份换算'],
  ['entered','手动填写'], ['manual_edit','手动修正'], ['scale_net','秤读数差值'],
  ['leftover_difference','餐前与餐后净重差值'],
  ['draft_portion','称量草稿中原填的克数'],
  ['package_net','包装净含量换算'],
  ['plate_measured','本盘逐菜实称'], ['net_difference','整盘实称净重差值'],
  ['conditional_menu','按整盘净重与同菜样本估计'],
  ['prior_plate_estimate','沿用旧整盘估计，待复核'],
  ['plate_scale','逐道实称'], ['public_photo','公开实称照片对照'],
  ['personal_photo','个人实称照片对照'], ['serving','参考份量换算'], ['dish_median','同菜实称中位数'],
]);
const singlePortion = {};
const packageLabels = new Map();
const recipes = new Map();
const RECIPE_BOOK_KEY = 'foodcal_recipes_v1';
const LEFTOVER_DRAFT_KEY = 'foodcal_leftover_draft_v1';
const recipeId = id => typeof id === 'string' && /^recipe_[0-9a-f]{32}$/.test(id);
const multi = () => $('mode').value === 'multi';
const profile = () => $('recognitionProfile').value;
const catalog = () => [...(info?.classes || []), ...(info?.chinese_classes || []), ...openFoodCatalog];
const legacyChineseEntry = id => info?.legacy_chinese_classes?.find(food => food.id === id);
const chineseModelLabel = () => {
  const count = info?.chinese_recognizer?.metadata?.class_count;
  return count === 172 ? 'VIREO Food-172 中餐模型' : count ? `中餐模型（${count} 类）` : '中餐模型';
};
const unifiedReady = () => Boolean(info?.unified_recognizer?.ready);
const unifiedLabel = () => {
  const count = info?.unified_recognizer?.metadata?.class_count;
  return count ? `中西餐统一模型（${count} 类）` : '中西餐统一模型';
};
const autoReady = () => Boolean(unifiedReady() || info?.unified_recognizer?.retryable ||
  info?.model_ready || info?.chinese_recognizer?.ready || info?.chinese_recognizer?.retryable);
function autoDescription() {
  if (multi()) return '多菜区域检测需指定范围，中餐拼盘可使用混盘估重。';
  if (unifiedReady()) return `${unifiedLabel()}同时识别中餐和课程十类，在同一组候选中核对菜名。`;
  if (info && Boolean(info.model_ready) !== Boolean(info.chinese_recognizer?.ready)) {
    return `当前可用${info.model_ready ? '课程十类模型' : chineseModelLabel()}，请核对候选菜名。`;
  }
  return '同一张照片同时匹配常见中餐和课程十类，核对候选菜名后可计算热量。';
}
const chineseMenu = () => info?.chinese_reference_foods || [];
const ingredientMenu = () => info?.recipe_ingredient_foods || [];
const searchableMenu = () => [...chineseMenu(), ...ingredientMenu()];
const usdaMenu = () => info?.usda_reference_foods || [];
const usdaEntry = id => usdaMenu().find(food => food.id === id);
const profileClasses = () => profile() === 'auto' ? [...(info?.classes || []), ...(info?.chinese_classes || [])]
  : profile() === 'open_food' ? openFoodCatalog : profile() === 'chinese' ? (info?.chinese_classes || []) : (info?.classes || []);
const recognizerReady = () => profile() === 'auto' ? autoReady()
  : profile() === 'open_food' ? (info?.open_food_recognizer?.ready || info?.open_food_recognizer?.retryable)
  : profile() === 'chinese' ? (info?.chinese_recognizer?.ready || info?.chinese_recognizer?.retryable) : info?.model_ready;
const fpbPortions = () => profile() === 'open_food' && $('openDetector').value === 'fpb_portions';
const fpbReady = () => info?.instance_mass_model?.fpb_menu_available
  && (info.instance_mass_model.ready || info.instance_mass_model.retryable);
const detectorReady = () => profile() === 'auto' ? false : fpbPortions() ? fpbReady() : profile() === 'open_food' ? recognizerReady()
  : profile() === 'chinese' ? (info?.chinese_recognizer?.detector_ready || info?.chinese_recognizer?.detector_retryable) : (info?.detector_ready || info?.detector_retryable);
const massReady = () => Boolean(info?.mass_model?.ready || info?.mass_model?.retryable);
const componentsReady = () => Boolean(info?.component_mass_model?.ready || info?.component_mass_model?.retryable);
const menuEntry = id => chineseMenu().find(food => food.id === id) || ingredientMenu().find(food => food.id === id);
const foodEntry = id => menuEntry(id) || usdaEntry(id) || packagedFood(id) || recipeFood(id) || catalog().find(food => food.id === id) || legacyChineseEntry(id);
function packagedFood(id) {
  const label = packageLabels.get(id);
  return label ? {id, name: label.name, nutrition_ready: true} : null;
}
function appendPackageOption(select, id) {
  const label = packageLabels.get(id);
  if (label && ![...select.options].some(option => option.value === id)) {
    select.add(new Option(label.name + ' · 包装标签 · ' + window.foodPackageLabels.productSpec(label), id));
  }
}
function packagePanel(select, target) {
  return window.foodPackageLabels?.create({
    select, target, getLabel: id => packageLabels.get(id), isBusy: () => busy || !info, readDiary:readMealLog,
    scanPhoto: info?.package_label_photo_ready ? async (photo, signal, crop) => {
      const image = await encodedImage(photo);
      signal.throwIfAborted();
      const response = await fetch('/api/package-label-preview', {method: 'POST', signal,
        headers: {'Content-Type': 'application/json', 'X-Food-Token': info.token}, body: JSON.stringify({image, crop})});
      const result = await response.json();
      if (!response.ok) throw Error(result.error || '未能读取包装照片。');
      return result;
    } : null,
    onSelect(label, savedId) {
      const id = savedId || 'label_' + crypto.randomUUID().replaceAll('-', '');
      packageLabels.set(id, label);
      appendPackageOption(select, id);
      select.value = id;
      select.dispatchEvent(new Event('change', {bubbles: true}));
    },
  }) ?? element('span');
}
function recipeFood(id) {
  const recipe = recipes.get(id);
  return recipe ? {id, name: recipe.name, nutrition_ready: true} : null;
}
function recipeSpec(recipe, detailed = false) {
  const weights = detailed ? String : value => gramReading.format(value);
  const chosen = detailed ? recipe.ingredients : recipe.ingredients.slice(0, 2);
  const sample = chosen.map(ingredient => {
    const label = ingredient.package_label;
    const spec = detailed && label ? '（' + window.foodPackageLabels.productSpec(label) + '）' : '';
    return (label?.name || foodName(ingredient.class_name)) + ' ' + weights(ingredient.grams) + ' 克' + spec;
  });
  const more = recipe.ingredients.length > sample.length ? `等 ${recipe.ingredients.length} 项` : '';
  return `成品 ${weights(recipe.yield_grams)} 克 · ${sample.join('、')}${more}`;
}
function portionFoodName(id) {
  const recipe = recipes.get(id);
  if (recipe) {
    const summary = recipeSpec(recipe);
    const similar = [...recipes].filter(([otherId, other]) => otherId !== id && other.name === recipe.name && recipeSpec(other) === summary);
    const description = similar.length ? recipeSpec(recipe, true) : summary;
    const suffix = similar.some(([, other]) => recipeSpec(other, true) === description) ? ' · 配方 ' + id.slice(-6) : '';
    return recipe.name + ' · ' + description + suffix;
  }
  const label = packageLabels.get(id);
  return label ? label.name + ' · ' + window.foodPackageLabels.productSpec(label) : foodName(id);
}
function appendRecipeOption(select, id) {
  const food = recipeFood(id);
  if (food && ![...select.options].some(option => option.value === id)) {
    select.add(new Option(portionFoodName(id), id));
  }
}
function recipeFoodLibrary() {
  return [
    ...ingredientMenu(),
    ...(info?.classes || []).filter(food => food.nutrition_ready).map(food => ({...food, source_label:'USDA 参考配方范围'})),
    ...usdaMenu().map(food => ({...food, source_label:'USDA FoodData Central'})),
    ...chineseMenu(),
  ];
}
function readRecipe(recipe) {
  if (!recipe || typeof recipe.name !== 'string'
      || !recipe.name.trim() || [...recipe.name].length > 80 || /\p{C}/u.test(recipe.name)
      || !Number.isFinite(recipe.yield_grams) || recipe.yield_grams <= 0 || recipe.yield_grams > 50000
      || !Array.isArray(recipe.ingredients) || recipe.ingredients.length < 1 || recipe.ingredients.length > 20) return null;
  const allowed = new Set(recipeFoodLibrary().map(food => food.id));
  const used = new Set();
  const ingredients = [];
  for (const ingredient of recipe.ingredients) {
    const id = ingredient?.class_name;
    const label = window.foodPackageLabels.isId(id) && window.foodPackageLabels.read(ingredient.package_label);
    if ((!allowed.has(id) && !label) || used.has(id) || !Number.isFinite(ingredient.grams)
        || ingredient.grams <= 0 || ingredient.grams > 5000) return null;
    used.add(id);
    ingredients.push({class_name:id, ...(label ? {package_label:label} : {}), grams:ingredient.grams});
  }
  return {name:recipe.name.trim(), yield_grams:recipe.yield_grams, ingredients};
}
function savedRecipe(item) {
  if (!recipeId(item?.class_name) || item.recipe?.name !== item.name) return null;
  return readRecipe(item.recipe);
}
function readRecipeBook() {
  const records = JSON.parse(localStorage.getItem(RECIPE_BOOK_KEY) || '[]');
  if (!Array.isArray(records)) throw Error('保存的配方目录无法读取。');
  return records;
}
function listSavedRecipes() {
  return readRecipeBook().slice().reverse().flatMap(record => {
    const recipe = recipeId(record?.id) && readRecipe(record.recipe);
    return recipe ? [{id:record.id, recipe}] : [];
  });
}
function refreshRecipePanels() {
  for (const panel of document.querySelectorAll('.recipe-builder')) panel.dispatchEvent(new Event('recipecontrols'));
}
function changeRecipeBook(mutate, signal) {
  const update = () => {
    signal?.throwIfAborted();
    const records = readRecipeBook();
    const {entries, value} = mutate(records);
    if (entries) {
      try { localStorage.setItem(RECIPE_BOOK_KEY, JSON.stringify(entries)); }
      catch { throw Error('浏览器无法保存自制配方，请检查本机存储空间。'); }
      refreshRecipePanels();
    }
    return value;
  };
  return navigator.locks ? navigator.locks.request(RECIPE_BOOK_KEY, signal ? {signal} : {}, update) : update();
}
function selectRecipe(select, target, id, recipe) {
  recipes.set(id, recipe);
  appendRecipeOption(select, id);
  for (const option of document.querySelectorAll('#food option, .item-food option')) {
    if (recipes.has(option.value)) option.text = portionFoodName(option.value);
  }
  if (select.value !== id && target.value) {
    target.value = '';
    target.dispatchEvent(new Event('input', {bubbles:true}));
  }
  select.value = id;
  select.dispatchEvent(new Event('change', {bubbles:true}));
  message('自制配方已选用，请填写本次食用克数。');
}
function recipeOptions(selected) {
  const labels = new Map();
  const add = (id, label) => {
    if (!labels.has(id) && label) labels.set(id, {id, name:label.name, package_label:label,
      source_label:'包装标签 · ' + window.foodPackageLabels.productSpec(label)});
  };
  const addFromRecipe = recipe => {
    for (const {class_name, package_label} of recipe?.ingredients || []) add(class_name, package_label);
  };
  addFromRecipe(recipes.get(selected));
  for (const [id, label] of packageLabels) add(id, label);
  const entries = readMealLog();
  for (const {id, label} of window.foodPackageLabels.diaryLabels(entries)) add(id, label);
  try { for (const {recipe} of listSavedRecipes()) addFromRecipe(recipe); }
  catch { /* The saved recipes panel reports storage errors. */ }
  return [...recipeFoodLibrary(), ...labels.values()];
}
function recipePanel(select, target) {
  return window.recipeBuilder?.({
    selectId: select.id, foods: () => recipeOptions(select.value), getRecipe: () => recipes.get(select.value),
    isBusy: () => busy || !info, describeRecipe:recipeSpec,
    listSaved: listSavedRecipes,
    async onSelectSaved(id) {
      const saved = listSavedRecipes().find(record => record.id === id);
      if (busy || !select.isConnected || !saved) throw Error('配方已被移除或当前暂不可用。');
      selectRecipe(select, target, id, saved.recipe);
    },
    async onRemoveSaved(id) {
      if (busy || !select.isConnected || !recipeId(id)) return;
      await changeRecipeBook(records => ({entries:records.filter(record => record?.id !== id)}));
    },
    async onUse(recipe) {
      const current = recipes.get(select.value);
      const candidateId = current && JSON.stringify(current) === JSON.stringify(recipe) ? select.value
        : 'recipe_' + crypto.randomUUID().replaceAll('-', '');
      const operation = beginOperation('正在核对配方食材和成品净重…');
      try {
        const result = await post('/api/estimate', {class_name:candidateId, grams:Math.min(1, recipe.yield_grams), recipe}, operation);
        if (!currentOperation(operation) || !select.isConnected) throw Error('配方核对已取消，请重试。');
        const verified = readRecipe(result.recipe);
        if (result.class_name !== candidateId || !verified) throw Error('没有收到可采用的配方，请重试。');
        const signature = JSON.stringify(verified);
        const id = await changeRecipeBook(records => {
          if (!currentOperation(operation) || !select.isConnected) throw Error('配方核对已取消，请重试。');
          const existing = records.find(record => recipeId(record?.id) && JSON.stringify(readRecipe(record.recipe)) === signature);
          if (existing) return {value:existing.id};
          return {entries:[...records, {id:candidateId, recipe:verified}], value:candidateId};
        }, operation.controller.signal);
        if (!currentOperation(operation) || !select.isConnected) throw Error('配方已保存，可从我的配方选用。');
        selectRecipe(select, target, id, verified);
      } catch (error) {
        if (currentOperation(operation)) message(error.message, true);
        throw error;
      } finally { finishOperation(operation); }
    },
  }) ?? document.createDocumentFragment();
}
function nutritionInput(id, saved) {
  if (window.foodPackageLabels?.isId(id)) {
    const label = saved ? saved.package_label : packageLabels.get(id);
    return label ? {package_label: label} : {};
  }
  if (recipeId(id)) {
    const recipe = saved ? savedRecipe(saved) : recipes.get(id);
    return recipe ? {recipe} : {};
  }
  return {};
}
function namedReferences(names) {
  return chineseMenu().filter(food => names.has(food.name) || names.has(food.name.replace(/（香港参考）$/, ''))
    || (food.search_names || []).some(name => names.has(name)));
}
const regionalReferences = dish => namedReferences(new Set([dish.name, ...dish.aliases]));
const referenceAliases = new Map([
  ['白米饭', '米饭'], ['白饭', '米饭'], ['番茄炒蛋', '西红柿炒鸡蛋'], ['西红柿炒蛋', '西红柿炒鸡蛋'],
  ['番茄炒鸡蛋', '西红柿炒鸡蛋'], ['干炒牛河', '干炒牛肉河粉'], ['奶黄包', '奶皇包'],
  ['比萨', '披萨'], ['汉堡包', '汉堡'], ['煎饺子', '煎饺'], ['冰激凌', '冰淇淋'],
]);
const nutritionReferenceNames = name => new Set([name, referenceAliases.get(name)].filter(Boolean));
function predictionReferenceNames(food) {
  const names = nutritionReferenceNames(food?.name);
  const legacy = food?.legacy_class && legacyChineseEntry(food.legacy_class);
  if (legacy) names.add(legacy.name);
  return names;
}
const searchKey = value => value.normalize('NFKC').toLowerCase().replace(/[^\p{L}\p{N}]/gu,'');
const gramReading = new Intl.NumberFormat('zh-CN', {maximumFractionDigits:2});
function referenceEnergy(food) {
  const low = food.kcal_per_100g_low, high = food.kcal_per_100g_high;
  if (!Number.isFinite(low) || !Number.isFinite(high)) return '';
  return `${low === high ? low : low + '–' + high} 千卡/100 克`;
}
const nutritionReady = name => Boolean(foodEntry(name)?.nutrition_ready);
const regionsOf = item => item.regions || [];
const allRegions = () => items.flatMap(regionsOf);
const foodName = name => foodEntry(name)?.name || name || '待核对';
const findRegion = id => allRegions().find(region => region.id === id);
const ownerOf = id => items.find(item => regionsOf(item).some(region => region.id === id));
function reviewReasons(item) {
  const reasons = regionsOf(item).flatMap((region, index) => {
    const top = region.predictions?.[0]?.class_name;
    if (region.detectedClass?.startsWith('open_food_') && region.rechecked
        && !region.predictions.some(p => p.class_name === region.detectedClass)) {
      return [`全图建议“${foodName(region.detectedClass)}”，圈内主要候选未支持这个菜名，请对照原图核对`];
    }
    if (region.detectedClass?.startsWith('open_food_') && region.needsReview) return ['开放菜名是模型建议，请核对实际菜品与边框；菜名和重量估计不代表营养来源已核验'];
    if (region.reviewReason === 'chinese_candidate_requires_confirmation') return ['中餐候选需主动选择实际菜品，不能仅凭分数确认'];
    return region.detectedClass && top && region.detectedClass !== top
      ? [`区域 ${index + 1}：定位为${foodName(region.detectedClass)}，局部分类为${foodName(top)}`] : [];
  });
  const candidates = new Set(regionsOf(item).map(region => region.predictions?.[0]?.class_name).filter(Boolean));
  if (regionsOf(item).length > 1 && candidates.size > 1) reasons.push('这一份的不同可见区域给出了不同分类候选');
  return reasons;
}
function message(text, bad = false) {
  $('message').textContent = text;
  $('message').className = bad ? 'error' : '';
}
function uploadError(text) {
  $('uploadStatus').textContent = text;
  $('uploadStatus').className = 'error';
  message(text, true);
}
function clearSingle() {
  lastSingleEstimate = null; $('saveSingleMeal').disabled = true; $('saveSingleMeal').hidden = true;
  $('singleEnergySummary').hidden = $('singleRange').hidden = true;
  $('result').textContent = '';
  $('singleEnergyRange').textContent = '';
  $('singleRangeNote').textContent = '';
  $('note').textContent = '';
  $('sources').replaceChildren();
}
function clearMeal() {
  lastMealEstimate = null;
  $('saveMeal').disabled = true; $('saveMeal').hidden = true;
  $('mealReferenceStatus').hidden = true;
  $('mealResult').textContent = '';
  $('mealNote').textContent = '';
  for (const row of $('mealItems').children) {
    row.querySelector('.item-subtotal').textContent = '';
    row.querySelector('.item-sources').replaceChildren();
    row.querySelector('.item-note').textContent = '';
  }
}
function changed() {
  revision++;
  pendingDetection = false;
  $('redetectConfirm').hidden = true;
  invalidatePlatePortions();
  clearSingle();
  clearMeal();
  $('annotationComplete').checked = false;
  $('weighedPhotoAttested').checked = false;
  $('weighedPhotoStatus').textContent = '';
}
function invalidatePlatePortions() {
  if (!items.length) $('plateTotalNotice').hidden = true;
  if (!appliedPlatePortions) return;
  const stillCurrent = appliedPlatePortions.size === items.length && items.every(item => {
    const previous = appliedPlatePortions.get(item.id);
    return previous && item.className === previous.className && Number(item.grams) === previous.grams
      && item.portionMethod === previous.portionMethod;
  });
  if (stillCurrent) return;
  const affected = appliedPlatePortions;
  appliedPlatePortions = null;
  let cleared = false;
  for (const item of items) {
    const previous = affected.get(item.id);
    if (!previous?.dependsOnPlate || item.portionMethod !== previous.portionMethod) continue;
    item.grams = ''; item.servingFood = ''; item.portionMethod = ''; item.confirmed = false;
    const row = [...$('mealItems').children].find(row => row.dataset.id === item.id);
    if (row) {
      row.querySelector('.item-grams').value = '';
      row.querySelector('.item-confirmed').checked = false;
    }
    cleared = true;
  }
  if (cleared) $('plateTotalNotice').hidden = false;
}
function refreshControls() {
  refreshComponentMassControls();
  $('photoResults').hidden = mixedMode || !imageReady;
  $('openDetectorChoice').hidden = !multi() || profile() !== 'open_food' || (!fpbReady() && !fpbPortions());
  $('openDetector').disabled = busy;
  const plate = info?.chinese_plate_model;
  $('chinesePlateCard').hidden = profile() === 'food101' || !(plate?.ready || Object.keys(plate?.references || {}).length);
  $('analyzeChinesePlate').hidden = !plate?.ready;
  $('analyzeChinesePlate').disabled = busy || !file || !imageReady || !plate?.ready;
  $('regionBagCard').hidden = profile() === 'food101' || !info?.region_bag_preview?.ready;
  $('previewPlateDishes').disabled = busy || !file || !imageReady || $('regionBagCard').hidden;
  $('regionBagMissing').disabled = busy || items.length >= MAX_ITEMS;
  $('regionBagAddDrink').disabled = $('regionBagMissing').disabled;
  $('regionBagAddDrink').hidden = !ingredientMenu().some(food => food.category === '饮品');
  for (const id of ['regionBagAsk','regionBagYes','regionBagNo','regionBagSkip']) $(id).disabled = busy;
  $('regionalCard').hidden = profile() === 'food101' || !info?.regional_dish_lookup?.ready;
  $('lookupRegional').disabled = busy || !file || !imageReady || $('regionalCard').hidden;
  $('mode').disabled = busy;
  $('recognitionProfile').disabled = false;
  $('estimateMass').disabled = busy || !file || !imageReady || !massReady();
  $('estimateDpfMass').hidden = !info?.dpf_mass_model?.available;
  $('estimateDpfMass').disabled = busy || !file || !imageReady || !info?.dpf_mass_model?.available;
  $('photo').disabled = busy && !mixedMode;
  $('resizeOversizedPhoto').disabled = busy || Boolean(oversizedPhoto?.resizing);
  $('openCamera').disabled = busy && !mixedMode;
  $('useExample').hidden = busy || imageReady;
  $('recognize').disabled = busy || !file || !imageReady || !recognizerReady();
  $('detectFoods').disabled = busy || !file || !imageReady || !detectorReady() || draft.length > 0 || !!editingId;
  $('detectFoods').textContent = detecting ? '正在识别…' : items.length ? '重新识别菜品' : '识别照片里的菜';
  $('confirmRedetect').disabled = busy;
  $('cancelRedetect').disabled = busy;
  $('estimate').disabled = busy || !info;
  $('food').disabled = busy;
  $('grams').disabled = busy;
  $('finishRegion').disabled = busy || draft.length < 3;
  $('undoPoint').disabled = busy || !draft.length;
  $('clearDraft').disabled = busy || (!draft.length && !editingId);
  $('recognizeRegions').disabled = busy || !imageReady || !recognizerReady() || !allRegions().length || draft.length > 0 || !!editingId;
  $('addManualItem').disabled = busy || !info || items.length >= MAX_ITEMS;
  const canLookupMenu = multi() && imageReady && dfoodItemsWithoutWeight().length >= 2;
  $('lookupMealReferences').hidden = !canLookupMenu;
  $('lookupMealReferences').disabled = busy || !canLookupMenu;
  $('mealItemCount').hidden = !multi();
  $('openPlateScale').disabled = busy || !items.some(canWeighItem);
  plateTotal?.refresh();
  plateLeftovers?.refresh();
  refreshLeftoverDraft();
  $('estimateMeal').disabled = busy || !items.length || !info || draft.length > 0 || !!editingId;
  refreshMealSaveButtons();
  for (const button of $('mealLogList').querySelectorAll('.meal-log-reuse, .meal-log-edit, .meal-log-retime')) button.disabled = busy || !info;
  const canMerge = items.filter(item => regionsOf(item).length && item.status !== 'excluded').length > 1;
  $('mergeItems').parentElement.hidden = !canMerge;
  $('mergeItems').disabled = busy || selectedGroups.size < 2 || draft.length > 0 || !!editingId;
  $('cancelRequest').hidden = mixedMode || !busy;
  $('cancelRequest').disabled = !activeOperation;
  $('exportAnnotation').disabled = busy || !file || !imageReady || !info || draft.length > 0 || !!editingId;
  $('exportWeighedPhoto').disabled = busy || !file || !imageReady || !info || !multi() || draft.length > 0 || !!editingId;
  $('annotationFile').disabled = busy || !file || !imageReady || !info;
  for (const control of $('annotationForm').querySelectorAll('input:not(#annotationFile), select, textarea')) control.disabled = busy;
  $('regionCanvas').setAttribute('aria-disabled', String(busy));
  for (const control of $('mealItems').querySelectorAll('input, select, button')) control.disabled = busy;
  for (const control of $('singleMenu').querySelectorAll('input, select, button')) control.disabled = busy;
  for (const button of document.querySelectorAll('.apply-serving')) button.disabled = busy || !button.dataset.grams;
  for (const button of document.querySelectorAll('.weighed-history-use')) button.disabled = busy;
  for (const helper of document.querySelectorAll('.scale-reading')) helper.dispatchEvent(new Event('scalecontrols'));
  for (const helper of document.querySelectorAll('.piece-weights')) helper.dispatchEvent(new Event('piececontrols'));
  for (const helper of document.querySelectorAll('.recipe-servings')) helper.dispatchEvent(new Event('recipeservingscontrols'));
  for (const helper of document.querySelectorAll('.package-label')) helper.dispatchEvent(new Event('packagelabelcontrols'));
  for (const panel of $('mealItems').querySelectorAll('.named-portion')) panel.dispatchEvent(new Event('portioncontrols'));
  refreshRecipePanels();
  if (!busy) {
    for (const row of $('mealItems').children) {
      const item = items.find(item => item.id === row.dataset.id);
      for (const button of row.querySelectorAll('.item-recheck')) {
        button.disabled = !imageReady || !recognizerReady() || draft.length > 0 || !!editingId;
      }
      for (const button of row.querySelectorAll('.item-use-photo-weight, .item-fused-weight')) {
        button.disabled = button.hidden || !imageReady || draft.length > 0 || !!editingId;
      }
      const merge = row.querySelector('.item-merge-select');
      merge.disabled = !regionsOf(item).length || item.status === 'excluded';
      merge.closest('label').hidden = !canMerge || merge.disabled;
      row.querySelector('.item-confirmed').disabled = item.status === 'excluded' || !nutritionReady(item.className)
        || (!item.classReviewed && reviewReasons(item).length > 0);
    }
  }
}
function setBusy(value) { busy = value; refreshControls(); }
function currentOperation(operation) { return activeOperation === operation && operation.revision === revision && operation.profile === profile() && operation.generation === uploadGeneration && !operation.controller.signal.aborted; }
function beginOperation(text) {
  const operation = {id: nextOperation++, revision, profile: profile(), generation: uploadGeneration, controller: new AbortController(), timer: null};
  activeOperation = operation;
  operation.timer = setTimeout(() => cancelOperation('等待已超过90秒，当前列表已保留。可以重试或手动操作；服务器可能仍在处理。', operation), REQUEST_TIMEOUT_MS);
  setBusy(true); message(text);
  return operation;
}
function finishOperation(operation) {
  clearTimeout(operation.timer);
  if (activeOperation !== operation) return;
  activeOperation = null; detecting = false; setBusy(false);
  queueMicrotask(maybeEstimateMass);
}
function cancelOperation(reason, operation = activeOperation) {
  if (!operation || activeOperation !== operation) return;
  operation.controller.abort(); clearTimeout(operation.timer);
  activeOperation = null; revision++; pendingDetection = false; pendingMass = false; detecting = false;
  setBusy(false); message(reason);
  if (multi()) $('detectionProgress').textContent = reason;
}
$('cancelRequest').addEventListener('click', () => cancelOperation('已取消等待，当前列表和份量已保留。服务器可能仍在处理，旧响应不会覆盖当前结果。'));
async function updateInfo() {
  const controller = new AbortController(), timer = setTimeout(() => controller.abort(), 5000);
  try {
    const response = await fetch('/api/info', {signal: controller.signal});
    if (!response.ok) throw Error('无法读取服务状态');
    const data = await response.json();
    info = data;
    if (!profileInitialized) {
      profileInitialized = true;
      $('chinesePlateNames').replaceChildren(...chineseMenu().filter(food => food.id.startsWith('dfood_')).map(food => new Option(food.name, food.name)));
      populateSingleClasses();
      renderMealLog();
    }
    updateModeDescription();
    window.foodExamples.update();
    refreshModelStatus();
    refreshControls();
    maybeDetectFoods(); maybeEstimateMass(); maybeEstimateComponents(); mixedPlate.maybeRun();
  } catch (error) { if (!busy) message(error.name === 'AbortError' ? '服务状态查询超时，可稍后重试。' : error.message, true); }
  finally { clearTimeout(timer); }
}
function refreshModelStatus() {
  renderChineseValidation();
  if (!info) return;
  const plateStudy = info.region_bag_preview?.calibration;
  $('regionBagValidation').textContent = plateStudy
    ? `在 DFood-TJ 的 ${plateStudy.meals} 顿校准餐中，模型报出 ${plateStudy.reported} 份，命中实称 ${plateStudy.portions} 份中的 ${plateStudy.hits} 份，${plateStudy.exact_meals} 顿菜名完全正确。命中菜品的平均绝对误差为 ${plateStudy.matched_g.toFixed(2)} 克；把漏菜和多报也计入后，每份实称菜的平均克差为 ${plateStudy.inclusive_g.toFixed(2)} 克。`
    : '';
  const questionStudy = info.region_bag_preview?.presence_review;
  if (questionStudy) {
    $('regionBagValidation').textContent += ` 另用同一批餐模拟每餐追问一道可能漏掉的菜。按实称菜单回答，${questionStudy.present} 次有，${questionStudy.absent} 次没有。`;
  }
  const dpf = info.dpf_mass_model;
  $('dpfGuide').hidden = !dpf?.available;
  $('dpfChineseGuide').hidden = profile() === 'food101' || !info.chinese_plate_model?.ready;
  $('dpfEvidence').hidden = !dpf?.available;
  if (dpf?.available) {
    const benchmarks = [['nutrition5k_official_test', 'Nutrition5k 官方俯拍测试'],
      ['dfood_tj_development', 'DFood-TJ 中餐开发集'], ['fpb_external', 'FPB 跨来源样本']];
    $('dpfScores').textContent = benchmarks.flatMap(([key, name]) => {
      const result = dpf.metadata?.domain_results?.[key];
      return result ? [`${name}（${result.photos} 张）的整餐平均绝对误差为 ${result.mae_grams} 克。`] : [];
    }).join('');
    $('dpfSource').href = dpf.metadata.source;
  }
  const regional = info.regional_dish_lookup;
  if (regional?.ready) {
    const v = regional.validation;
    $('regionalVocabulary').textContent = (regional.dish_names || []).join('、');
    $('regionalValidation').textContent = `词表含 ${regional.names} 道菜。独立验证覆盖 ${v.dishes} 道菜，${v.photos} 张照片中给出 ${v.suggested} 次候选，其中 ${v.correct_suggestions} 次前三含实际菜名。其余照片留空。`;
  }
  refreshComponentMassStatus();
  const chinese = profile() === 'chinese', open = profile() === 'open_food', combined = profile() === 'auto';
  $('profileStatus').textContent = combined ? autoDescription() : open ? info.open_food_recognizer?.message || '开放菜品模型尚未准备；当前范围不会退回固定类别模型。'
    : unifiedReady() ? (chinese ? '统一模型仅在 VIREO 的 172 个类别内排序。' : '统一模型仅在 Food-101 的十个课程类别内排序。')
    : chinese ? info.chinese_recognizer?.message || '中餐模型尚未准备。' : '原十类课程模型，适合列出的十类。';
  if (!busy && !$('massResult').textContent) $('massStatus').textContent = info.mass_model?.message || '重量模型尚未准备。';
  const autoStatus = unifiedReady() ? (info.unified_recognizer.message || unifiedLabel() + '已就绪。')
    : [info.chinese_recognizer?.message, info.model_message].filter(Boolean).join(' ');
  let status = combined ? autoStatus : open ? info.open_food_recognizer?.message || '开放菜品模型尚未准备。' : chinese ? info.chinese_recognizer?.message || '中餐模型尚未准备。' : info.model_message;
  if (!chinese && !open && info.data_preparation?.state === 'downloading') status += ' 数据准备：' + info.data_preparation.percent + '%。';
  if (!chinese && !open && info.data_preparation?.state === 'prepared') status += ' 训练数据已准备好。';
  $('status').textContent = status + ' ' + (open ? info.instance_mass_model?.message || '逐菜重量模型尚未准备。' : info.mass_model?.message || '重量模型尚未准备。');
  $('detectorStatus').textContent = combined ? '自动范围用于整图识别。进行区域检测时请选择专用范围，中餐拼盘也可直接切换到中餐混盘估重。' : fpbPortions()
    ? 'FPB 菜单以中亚菜品为主。在 85 张验证照片上，205 份正确检出的菜平均相差 113 克，另有 50 份实称菜漏检。请核对菜名和食用量。'
    : (open ? info.open_food_recognizer?.message : chinese ? info.chinese_recognizer?.message : info.detector_message) || '自动识别尚未就绪，可以先圈选可见食物或手动添加菜品。';
  $('singlePredictionHeading').textContent = open ? '整图发现的食物' : '整图分类候选';
  $('recognize').textContent = open ? '识别整图食物名称' : '识别菜品';
}
function renderImagePredictions(predictions = []) {
  imagePredictions = predictions;
  predictionsInto($('imagePredictions'), imagePredictions);
  const open = profile() === 'open_food';
  $('imageReferenceHeading').textContent = open ? '整图发现的食物' : '整图参考候选';
  $('imageReferenceNote').textContent = open
    ? '这些名称可能对应照片中的多种食物，不是同一道菜的Top-3备选；请核对实际食物。菜名不会自动成为营养来源，也不会填入份量。'
    : '针对照片中的主要菜肴，不能当成三种食物。整图候选不会自动添加菜品、填入克数或确认热量；请结合图片核对。';
  $('imageReference').hidden = (!open && profile() !== 'chinese') || !imagePredictions.length;
  refreshMenuCandidates();
}
function populateSingleClasses() {
  const old = $('food').value; $('food').replaceChildren(new Option('请选择菜品', ''));
  for (const food of profileClasses()) $('food').add(foodOption(food));
  const historical = legacyChineseEntry(old);
  if (historical && ![...$('food').options].some(option => option.value === old)) $('food').add(foodOption(historical));
  if (singleMenuUpdate) $('food').removeEventListener('change', singleMenuUpdate);
  singleMenuUpdate = null;
  $('singleMenu').replaceChildren();
  if (profile() !== 'food101') {
    if (profile() !== 'auto') appendFood101References($('food'));
    if (chineseMenu().length) {
      const previous = menuEntry(old);
      if (previous) $('food').add(foodOption(previous));
    }
  }
  const previousUsda = usdaEntry(old);
  if (previousUsda) $('food').add(activeUsdaOption(previousUsda));
  appendPackageOption($('food'), old);
  appendRecipeOption($('food'), old);
  $('food').value = [...$('food').options].some(option => option.value === old) ? old : '';
  if (profile() !== 'food101' && chineseMenu().length) {
    $('singleMenu').append(menuSearch($('food'), $('grams'), () => imagePredictions));
  }
  $('singleMenu').append(usdaServingChoices($('food'), $('grams')));
  $('singleMenu').append(packagePanel($('food'), $('grams')));
  $('singleMenu').append(recipePanel($('food'), $('grams')));
  syncPersonalPortion($('singlePersonal'), $('food'), $('grams'));
}

function servingShortcuts(count) {
  const choices = element('div', 'actions serving-shortcuts');
  choices.setAttribute('role', 'group');
  choices.setAttribute('aria-label', '常用份量倍数');
  for (const [value, prefix] of [['0.5', '半'], ['1', '一'], ['2', '两']]) {
    const button = element('button', 'secondary', prefix + '份');
    button.type = 'button';
    button.dataset.count = value;
    button.dataset.prefix = prefix;
    button.setAttribute('aria-controls', count.id);
    button.addEventListener('click', () => {
      if (busy) return;
      count.value = value;
      count.dispatchEvent(new Event('input', {bubbles: true}));
    });
    choices.append(button);
  }
  return choices;
}

function referenceGrams(count, unitGrams, precision) {
  const grams = count * unitGrams;
  return Number.isFinite(grams) && grams > 0 && grams <= 5000 ? Number(grams.toFixed(precision)) : 0;
}

function servingApplyButton(select, target, className) {
  const button = element('button', 'secondary apply-serving ' + className, '填入参考克数');
  button.type = 'button';
  button.addEventListener('click', () => {
    if (busy || !button.dataset.grams || select.value !== button.dataset.food) return;
    target.value = button.dataset.grams;
    const portionMethod = className === 'portion-photo-use' ? 'public_photo' : 'serving';
    target.dispatchEvent(new CustomEvent('input', {bubbles: true, detail: {servingFood: select.value, portionMethod}}));
    target.focus();
  });
  return button;
}

function servingMatchesFood(state, id) {
  return !state.servingFood || state.servingFood === id
    || (state.portionMethod === 'serving' && id === usdaEntry(state.servingFood)?.base_class_name);
}

function measuredRegionSignature(item) {
  return JSON.stringify(regionsOf(item).map(({id, polygon}) => [id, polygon]));
}

function rememberWeighedPhoto(item, measurement, grams = Number(item.grams)) {
  if (!measurement || !file || !imageReady || !items.includes(item) || !regionsOf(item).length) return;
  weighedPhotoEvidence.set(item, {measurement, generation:uploadGeneration, className:item.className,
    grams, regions:measuredRegionSignature(item), method:item.portionMethod});
}

function trackServingSource(select, grams, state) {
  grams.addEventListener('input', event => {
    plateLeftovers?.forget(state);
    weighedPhotoEvidence.delete(state);
    delete state.leftoverWeights;
    state.servingFood = event.detail?.servingFood || '';
    state.portionMethod = grams.value ? event.detail?.portionMethod || 'entered' : '';
    state.weighedHistoryKey = event.detail?.weighedHistoryKey || '';
    state.pieceWeight = state.portionMethod === 'piece_weight' ? event.detail.pieceWeight : null;
    if (state.recipeServings && state.portionMethod !== 'recipe_servings') {
      (grams.closest('.meal-item') || $('singleForm'))?.querySelector('.recipe-servings')
        ?.dispatchEvent(new Event('recipeservingsclear'));
    }
    state.recipeServings = state.portionMethod === 'recipe_servings' ? event.detail?.recipeServings : null;
    rememberWeighedPhoto(state, event.detail?.weighedPhotoMeasurement, grams.valueAsNumber);
  });
  select.addEventListener('change', () => {
    plateLeftovers?.forget(state);
    if (servingMatchesFood(state, select.value)) return;
    grams.value = '';
    grams.dispatchEvent(new Event('input', {bubbles: true}));
  });
}

function matchesWeighedNutrition(id, record) {
  if (window.foodPackageLabels.isId(id)) {
    return JSON.stringify(window.foodPackageLabels.recordedLabel(record)) === JSON.stringify(packageLabels.get(id));
  }
  if (recipeId(id)) return JSON.stringify(savedRecipe(record)) === JSON.stringify(recipes.get(id));
  return true;
}

function recipePartsFor(portion, id, grams, recipe = recipes.get(id)) {
  return portion?.portionMethod === 'recipe_servings' && portion.servingFood === id && recipe
    && window.recipeServings?.grams(portion.recipeServings, recipe) === grams ? portion.recipeServings : null;
}

function syncPersonalPortion(slot, select, target, item) {
  const id = !target.hidden && nutritionReady(select.value) ? select.value : '';
  if (slot.dataset.food === id) return;
  slot.dataset.food = id; slot.replaceChildren(); slot.hidden = !id;
  if (!id) return;
  const inactive = () => busy || !slot.isConnected || select.value !== id || target.hidden;
  const state = item || singlePortion;
  const recipe = recipes.get(id);
  if (recipe && window.recipeServings) slot.append(window.recipeServings.guide({
    targetId:target.id, recipe, isBusy:() => busy,
    previous:state.portionMethod === 'recipe_servings' && state.servingFood === id ? state.recipeServings : null,
    onApply(record, grams) {
      if (inactive()) return;
      target.value = String(grams);
      target.dispatchEvent(new CustomEvent('input', {bubbles:true,
        detail:{servingFood:id, portionMethod:'recipe_servings', recipeServings:record}}));
      target.focus();
    },
  }));
  if (window.weighedHistory) slot.append(window.weighedHistory.guide({
    foodId:id, name:foodName(id), readDiary:readMealLog, isBusy:() => busy,
    getCutoff:() => $('mealTimeMode').value === 'custom' ? recordingTime.cutoff() : undefined,
    matchesNutrition: record => matchesWeighedNutrition(id, record),
    getApplied: () => state.servingFood === id && state.portionMethod === 'history_portion' && state.weighedHistoryKey,
    onApply(record) {
      if (inactive()) return;
      target.value = String(record.grams);
      target.dispatchEvent(new CustomEvent('input', {bubbles:true,
        detail:{servingFood:id, portionMethod:'history_portion', weighedHistoryKey:record.key}}));
      target.focus();
      message('已填入' + foodName(id) + '上次实称的份量，请核对本餐的实际食用量。');
    },
    onExpired() {
      target.value = '';
      target.dispatchEvent(new Event('input', {bubbles:true}));
      message('所引用的实称记录已变更，或不早于本餐时间，请重新核对份量。');
    },
  }));
  slot.append(window.personalPortionGuide({
    foodId:id, name:foodName(id), isBusy:inactive,
    getMealPhoto() {
      const image = $('preview');
      if (!imageReady || !file || !image.naturalWidth || image.src !== previewURL) return null;
      const points = item ? regionsOf(item).flatMap(region => region.polygon) : [];
      return {image, bounds:points.length ? polygonBounds(points) : null, meal:Boolean(item)};
    },
    onApply(grams) {
      if (inactive()) return;
      target.value = String(grams);
      target.dispatchEvent(new CustomEvent('input', {bubbles:true, detail:{servingFood:id, portionMethod:'personal_photo'}}));
      target.focus();
    },
  }));
}

const usdaServingRefresh = new WeakMap();
function activeUsdaOption(food) {
  return new Option(`${foodName(food.base_class_name)} · 已选 USDA 做法`, food.id);
}
function usdaServingChoices(select, grams) {
  const panel = element('div', 'usda-serving');
  const variant = element('select', 'usda-variant'); variant.id = select.id + '-usda-food';
  const label = element('label', '', 'USDA 具体做法与份量（可选）'); label.htmlFor = variant.id;
  const measures = element('div', 'usda-measures');
  const measure = element('select', 'usda-measure'); measure.id = select.id + '-usda-measure';
  const measureLabel = element('label', '', '参考份量'); measureLabel.htmlFor = measure.id;
  const count = element('input', 'usda-serving-count'); count.id = select.id + '-usda-count';
  count.type = 'number'; count.min = '0'; count.step = 'any'; count.value = '1';
  const countLabel = element('label', '', '吃了几份所选规格'); countLabel.htmlFor = count.id;
  const preview = element('p', 'muted usda-serving-result'); preview.setAttribute('aria-live', 'polite');
  const source = element('a', 'usda-serving-source', '查看 USDA 参考记录');
  source.target = '_blank'; source.rel = 'noopener noreferrer';
  const apply = servingApplyButton(select, grams, 'usda-serving-use');
  const actions = element('div', 'actions'); actions.append(apply, source);
  measures.append(measureLabel, measure, countLabel, count, servingShortcuts(count), preview, actions);
  panel.append(label, variant, measures);

  const updateMeasure = () => {
    const active = usdaEntry(select.value);
    const ref = active?.servings.find(serving => serving.id === measure.value);
    const previewResult = ref ? referenceGrams(count.valueAsNumber, ref.grams, 2) : 0;
    const valid = previewResult > 0;
    apply.dataset.grams = valid ? String(previewResult) : '';
    apply.dataset.food = active?.id || '';
    apply.disabled = busy || !valid;
    preview.textContent = ref ? `${referenceEnergy(active)}。${valid ? `所选份量约 ${gramReading.format(previewResult)} 克。` : '请输入有效倍数。'} 请按实际食用量核对克数。` : '';
    if (ref) { source.href = ref.source; source.title = ref.source_description; }
    else source.removeAttribute('href');
  };
  const render = () => {
    const active = usdaEntry(select.value);
    for (const option of [...select.options]) {
      if (option.value !== select.value && usdaEntry(option.value)) option.remove();
    }
    const variants = usdaMenu().filter(food => food.base_class_name === (active?.base_class_name || select.value));
    panel.hidden = grams.hidden || !variants.length;
    variant.replaceChildren(new Option('按克数使用类别参考范围', ''), ...variants.map(foodOption));
    variant.value = active?.id || '';
    measures.hidden = !active;
    const previous = measure.value;
    measure.replaceChildren(...(active?.servings || []).map(ref => new Option(`${ref.label} · ${gramReading.format(ref.grams)} 克`, ref.id)));
    if ([...measure.options].some(option => option.value === previous)) measure.value = previous;
    else count.value = '1';
    updateMeasure();
  };
  variant.addEventListener('change', () => {
    if (busy) return;
    const picked = usdaEntry(variant.value);
    const next = picked?.id || usdaEntry(select.value)?.base_class_name;
    if (!next) return;
    if (picked && ![...select.options].some(option => option.value === next)) select.add(activeUsdaOption(picked));
    select.value = next;
    select.dispatchEvent(new Event('change'));
  });
  measure.addEventListener('change', updateMeasure);
  count.addEventListener('input', updateMeasure);
  usdaServingRefresh.set(select, render);
  render();
  return panel;
}

function sameFoodInAnotherItem(item) {
  return items.some(other => other !== item && other.className === item.className && other.status === 'included');
}
function dfoodItemsWithoutWeight() {
  const references = info?.named_portion_reference;
  if (!references?.ready) return [];
  return items.filter(item => item.status === 'included' && item.classReviewed && !item.grams
    && references.foods?.includes(item.className) && !sameFoodInAnotherItem(item));
}
function parseDfoodReference(data, food) {
  if (data?.class_name !== food || typeof data.located !== 'boolean') {
    throw Error('返回的份量与本次菜品不符。');
  }
  if (!data.located) return null;
  const ref = data.reference, bounds = ref?.range;
  if (ref?.people !== 9 || !Array.isArray(bounds) || bounds.length !== 2
      || ![ref.grams, ...bounds].every(v => Number.isFinite(v) && v > 0 && v <= 5000)
      || ref.grams < bounds[0] || ref.grams > bounds[1]) throw Error('实称参考数据不完整。');
  return ref;
}
function namedPortionReference(item, select, grams) {
  const panel = element('div', 'named-portion');
  const find = element('button', 'secondary named-portion-find', '按本餐照片查同菜份量');
  const compare = element('button', 'secondary ingredient-retrieval-find', '按相似餐盘实称再估');
  const apply = element('button', 'secondary named-portion-apply');
  const status = element('p', 'muted named-portion-status');
  const source = element('a', 'muted');
  source.target = '_blank'; source.rel = 'noopener noreferrer';
  find.type = compare.type = apply.type = 'button';
  status.setAttribute('role', 'status');
  let food = '', generation = -1, suggestedGrams = null, ingredient = false;
  let firstGrams = null, chosenMethod = '';
  function refresh() {
    if (food !== select.value || generation !== uploadGeneration) {
      food = select.value; generation = uploadGeneration;
      firstGrams = suggestedGrams = null; chosenMethod = ''; status.textContent = '';
    }
    const direct = info?.ingredient_photo_portion?.ready && info.ingredient_photo_portion.foods?.includes(food);
    const retrieval = info?.ingredient_retrieval_portion?.ready && info.ingredient_retrieval_portion.foods?.includes(food);
    ingredient = Boolean(direct || retrieval);
    const dfood = info?.named_portion_reference?.ready && info.named_portion_reference.foods?.includes(food);
    panel.hidden = !imageReady || !file || item.status !== 'included' || !item.classReviewed || !(ingredient || dfood);
    find.textContent = ingredient ? '按已选食材估克数' : '按本餐照片查同菜份量';
    find.hidden = ingredient && !direct;
    compare.hidden = !retrieval || (direct && firstGrams === null);
    compare.textContent = direct ? '按相似餐盘实称再估' : '按相似餐盘实称估克数';
    source.href = ingredient ? 'https://github.com/google-research-datasets/Nutrition5k' : 'https://doi.org/10.57760/sciencedb.28012';
    source.textContent = ingredient ? '估重参考数据 Nutrition5k' : 'DFood-TJ 实称来源';
    const duplicate = sameFoodInAnotherItem(item);
    if (duplicate && !panel.hidden) {
      firstGrams = suggestedGrams = null;
      status.textContent = '同一道菜分成了多项，请分别填写食用克数，或合并后查全盘这道菜的份量。';
      status.dataset.duplicate = 'true';
    } else if (status.dataset.duplicate) {
      delete status.dataset.duplicate;
      status.textContent = '';
    }
    find.disabled = busy || panel.hidden || duplicate;
    compare.disabled = busy || panel.hidden || duplicate;
    apply.hidden = source.hidden = suggestedGrams === null;
    apply.disabled = busy || panel.hidden || duplicate || suggestedGrams === null;
    status.hidden = !status.textContent;
  }
  function showDfoodReference(ref) {
    suggestedGrams = ref?.grams ?? null;
    chosenMethod = ref ? 'retrieved_portion' : '';
    if (!ref) {
      status.textContent = '未定位到单一餐盘，可填写实称克数或选择份量照片。';
      return;
    }
    const [low, high] = ref.range;
    status.textContent = `同菜实称参考 ${gramReading.format(low)}–${gramReading.format(high)} 克，中位数 ${gramReading.format(ref.grams)} 克。请按实际食用量核对。`;
    apply.textContent = `填入参考中位数 ${gramReading.format(ref.grams)} 克`;
  }
  async function lookup(useRetrieval) {
    refresh();
    const control = useRetrieval ? compare : find;
    if (control.disabled || control.hidden) return;
    const selected = file, name = food, useIngredient = ingredient;
    const operation = beginOperation(useIngredient ? '正在按已选食材估克数…' : '正在本机检索同菜实称参考…');
    suggestedGrams = null; status.textContent = ''; refresh();
    try {
      const endpoint = useRetrieval ? '/api/ingredient-retrieval-portion'
        : useIngredient ? '/api/ingredient-photo-portion' : '/api/named-portion-reference';
      const data = await post(endpoint, {image:await encodedImage(selected), class_name:name}, operation);
      if (!currentOperation(operation) || !panel.isConnected || file !== selected || food !== name) return;
      if (data.class_name !== name) throw Error('返回的份量与本次菜品不符。');
      if (useIngredient) {
        if (typeof data.target_name !== 'string' || !data.target_name.trim() || data.confirmation_required !== true
            || !Number.isFinite(data.estimated_g) || data.estimated_g <= 0 || data.estimated_g > 5000) throw Error('未取得可核对的食材估重。');
        const weight = referenceGrams(1, data.estimated_g, 1);
        if (!weight) throw Error('估重低于可填写的克数精度。');
        suggestedGrams = weight;
        chosenMethod = useRetrieval ? 'ingredient_retrieval' : 'ingredient_photo_model';
        if (!useRetrieval) firstGrams = weight;
        const first = useRetrieval && firstGrams !== null ? `首次估计 ${gramReading.format(firstGrams)} 克。` : '';
        const basis = useRetrieval ? '结合相似餐盘的同食材实称记录，' : '';
        const precedent = {pasta:'一盘有记录的 115 克意面，两次照片估计都低于 35 克。',
          'white rice':'一份实称 95.3 克的米饭，两次照片估计都低于 20 克。'}[data.target_name] || '';
        status.textContent = `${first}${basis}整张照片中「${foodName(name)}」合计约 ${gramReading.format(weight)} 克。${precedent}请核对实际吃下的可食份量，可在填入后修改克数。`;
        apply.textContent = `填入${useRetrieval ? '实称样本参考' : '估重'} ${gramReading.format(weight)} 克`;
      } else {
        showDfoodReference(parseDfoodReference(data, name));
      }
      message(useIngredient ? '已取得所选食材的照片估重，请核对食用量。' : '已完成本餐的同菜份量查询。');
    } catch (error) {
      if (currentOperation(operation)) { status.textContent = error.message; message(error.message, true); }
    } finally { finishOperation(operation); refresh(); }
  }
  find.addEventListener('click', () => lookup(false));
  compare.addEventListener('click', () => lookup(true));
  panel.addEventListener('dfoodreference', event => {
    refresh();
    if (!ingredient && !panel.hidden && !item.grams) {
      showDfoodReference(event.detail);
      refresh();
    }
  });
  apply.addEventListener('click', () => {
    refresh();
    if (apply.disabled || !panel.isConnected) return;
    grams.value = String(suggestedGrams);
    grams.dispatchEvent(new CustomEvent('input', {bubbles:true, detail:{servingFood:food, portionMethod:chosenMethod}}));
    grams.focus();
  });
  panel.addEventListener('portioncontrols', refresh);
  panel.append(find, compare, status, apply, source);
  refresh();
  return panel;
}

$('lookupMealReferences').addEventListener('click', async () => {
  if (busy || !file || !imageReady || !multi()) return;
  const targets = dfoodItemsWithoutWeight();
  if (targets.length < 2) return;
  const status = $('mealReferenceStatus');
  const operation = beginOperation('正在查询已选菜品的份量参考…');
  status.hidden = false;
  status.textContent = '正在查询份量参考…';
  try {
    const classNames = targets.map(item => item.className);
    const data = await post('/api/named-portion-reference', {image: await encodedImage(file), class_names: classNames}, operation);
    if (!currentOperation(operation)) return;
    if (!Array.isArray(data.items) || data.items.length !== targets.length) throw Error('返回的菜品列表不完整。');
    const refs = data.items.map((entry, index) => parseDfoodReference(entry, classNames[index]));
    if (refs.some(Boolean) && refs.some(ref => !ref)) throw Error('同一餐盘的份量定位结果不一致。');
    const panels = targets.map(item => $('mealItems')
      .querySelector(`[data-id="${CSS.escape(item.id)}"] .named-portion`));
    if (panels.some(panel => !panel)) throw Error('当前菜品清单已变化，请重试。');
    panels.forEach((panel, index) => panel.dispatchEvent(new CustomEvent('dfoodreference', {detail: refs[index]})));
    status.textContent = refs[0] ? '份量参考已显示在各道菜下方，可逐道采用。' : '未定位到单一餐盘，可手动填写实称克数。';
  } catch (error) {
    if (currentOperation(operation)) status.textContent = error.message;
  } finally {
    if (!activeOperation && operation.generation === uploadGeneration && operation.profile === profile()
        && operation.controller.signal.aborted && status.textContent === '正在查询份量参考…') {
      status.textContent = '已取消份量查询。';
    }
    finishOperation(operation);
  }
});

const portionPhotoRequests = new Map();
function portionPhotos(select, grams) {
  const panel = element('details', 'portion-photos');
  const title = element('summary');
  const cards = element('div', 'portion-photo-grid');
  const defaultHint = '对照食物的厚度和铺开的范围。点选最接近的一份，再按实际食用量修改克数。';
  const hint = element('p', 'muted', defaultHint);
  const status = element('p', 'muted');
  status.setAttribute('role', 'status');
  const credit = element('a', 'muted');
  credit.target = '_blank'; credit.rel = 'noopener noreferrer';
  panel.append(title, hint, cards, status, credit);
  let foodId = '', guideUrl = '';
  const refresh = () => {
    const id = select.value;
    const guides = info?.portion_photo_guides || {dfood_000:'/portion-photos/rice.json'};
    const url = guides[id] || '';
    if (foodId !== id || guideUrl !== url) {
      foodId = id; guideUrl = url;
      panel.open = false; cards.replaceChildren(); status.textContent = credit.textContent = '';
      hint.textContent = defaultHint;
      credit.removeAttribute('href');
    }
    panel.hidden = !url;
    if (url) title.textContent = `对照实称照片选${foodName(id)}份量`;
  };
  panel.addEventListener('toggle', async () => {
    if (!panel.open || panel.hidden || cards.children.length) return;
    const id = foodId, url = guideUrl;
    const current = () => panel.isConnected && panel.open && !panel.hidden && foodId === id && guideUrl === url;
    status.textContent = '正在载入实称照片…';
    try {
      if (!portionPhotoRequests.has(url)) {
        portionPhotoRequests.set(url, fetch(url).then(async response => {
          if (!response.ok) throw Error('无法读取份量参考');
          const guide = await response.json();
          if (guide.class_name !== id || !guide.photos?.length) throw Error('份量参考无效');
          return guide;
        }).catch(error => { portionPhotoRequests.delete(url); throw error; }));
      }
      const guide = await portionPhotoRequests.get(url);
      if (!current() || cards.children.length) return;
      hint.textContent = guide.selection_hint || defaultHint;
      for (const photo of guide.photos) {
        const button = servingApplyButton(select, grams, 'portion-photo-use');
        button.dataset.food = guide.class_name;
        button.setAttribute('aria-label', `采用 ${photo.grams} 克${guide.name}参考份量`);
        const image = element('img');
        image.alt = photo.alt;
        // A reference must be visible before its weight can be chosen.
        button.disabled = true; button.dataset.grams = '';
        image.addEventListener('load', () => {
          button.dataset.grams = String(photo.grams); button.disabled = busy;
        });
        image.addEventListener('error', () => {
          button.dataset.grams = ''; button.disabled = true;
          if (foodId === id && button.isConnected) status.textContent = '部分照片未能载入，可直接填写克数。';
        });
        image.src = photo.url;
        button.replaceChildren(image, element('span', '', photo.grams + ' 克'));
        cards.append(button);
      }
      credit.href = guide.source_url; credit.textContent = guide.source_label;
      status.textContent = '';
    } catch {
      if (current()) status.textContent = '份量照片暂时无法载入。可重新展开重试，或直接填写克数。';
    }
  });
  refresh();
  return {panel, refresh};
}

let singleMenuUpdate = null;
function menuSearch(select, target, predictions, item) {
  const details = element('details', 'chinese-menu-search');
  const field = element('input', 'menu-query');
  field.id = select.id + '-menu'; field.maxLength = 80;
  const label = element('label', '', '参考菜名'); label.htmlFor = field.id;
  field.placeholder = '例如：米饭、虾饺、鸡蛋';
  const match = menuEntry(select.value);
  if (match) field.value = match.name;
  const category = element('select','menu-category');
  category.id = select.id + '-menu-category';
  category.append(new Option('全部类别',''));
  const categories = new Set(searchableMenu().map(food => food.category).filter(Boolean));
  for (const title of categories) category.append(new Option(title,title));
  category.hidden = !categories.size;
  const categoryLabel = element('label','','类别'); categoryLabel.htmlFor = category.id;
  categoryLabel.hidden = category.hidden;
  const matches = element('ul','menu-results');
  const searchCount = element('p','muted menu-count'); searchCount.setAttribute('role','status');
  const more = element('button','secondary menu-more','显示更多');
  const preview = element('p','muted menu-preview');
  let limit = 6;
  const use = element('button', 'secondary menu-choose', '采用该参考菜品');
  const feedback = element('p', 'muted'); feedback.setAttribute('role', 'status');
  const sample = element('p', 'muted');
  const photos = portionPhotos(select, target);
  const exactChoices = element('div', 'source-matches');
  const serving = element('div', 'serving-reference');
  const fraction = element('input', 'serving-count');
  fraction.type = 'number'; fraction.min = '0'; fraction.step = 'any'; fraction.value = '1';
  fraction.id = select.id + '-servings';
  const fractionLabel = element('label', '', '按餐馆参考份量估重（份）');
  fractionLabel.htmlFor = fraction.id;
  const servingResult = element('p', 'muted serving-result');
  servingResult.setAttribute('aria-live', 'polite');
  const source = element('a');
  source.target = '_blank'; source.rel = 'noopener noreferrer';
  const apply = servingApplyButton(select, target, 'serving-use');
  const actions = element('div', 'actions'); actions.append(apply, source);
  const shortcuts = servingShortcuts(fraction);
  serving.append(fractionLabel, fraction, shortcuts, servingResult, actions);
  function renderServing() {
    const ref = menuEntry(select.value)?.serving;
    const count = fraction.valueAsNumber;
    const grams = ref ? referenceGrams(count, ref.grams, 0) : 0;
    apply.dataset.grams = grams ? String(grams) : '';
    apply.dataset.food = select.value;
    apply.disabled = busy || !grams;
    serving.hidden = !ref;
    if (!ref) { servingResult.textContent = ''; source.removeAttribute('href'); return; }
    const piece = ref.method === 'energy_ratio';
    const unit = ref.unit || '份';
    for (const button of shortcuts.children) button.textContent = button.dataset.prefix + unit;
    fractionLabel.textContent = piece ? `实际吃了多少${unit}` : `按参考份量估重（${unit}）`;
    source.textContent = ref.source_label || (piece ? '香港点心研究 · 附件 V、VI' : '香港食安中心研究 · 附件 V');
    source.href = ref.source;
    const amount = grams ? `，${count} ${unit}约合 ${grams} 克。` : '。请输入份数，使换算重量在 1 至 5000 克之间。';
    const basis = piece ? `由研究的每${unit}及每100克能量折算，一${unit}约` : `来源参考一${unit}约`;
    servingResult.textContent = `${basis} ${Math.round(ref.grams)} 克${amount}`;
  }
  fraction.addEventListener('input', renderServing);
  function adoptReference(food) {
    if (busy) return;
    if (![...select.options].some(option => option.value === food.id)) select.add(foodOption(food));
    choosePrediction(select, food.id);
    details.open = false; feedback.textContent = '';
  }
  const updateSample = () => {
    const selected = menuEntry(select.value);
    exactChoices.replaceChildren();
    const picked = foodEntry(select.value);
    if (picked && !picked.nutrition_ready) {
      const names = predictionReferenceNames(picked);
      const fpbReference = item && select.value === regionsOf(item)[0]?.detectedClass
        ? fpbPreparationReference(item) : null;
      if (fpbReference) {
        const button = element('button', 'secondary matched-source-use');
        button.type = 'button';
        button.dataset.food = fpbReference.id;
        button.append(element('strong', '', `核对并采用 · ${fpbReference.name}`),
          element('span', 'muted', `${referenceEnergy(fpbReference)} · ${fpbReference.source_label}`));
        button.addEventListener('click', () => adoptReference(fpbReference));
        exactChoices.append(button);
      }
      for (const food of namedReferences(names)) {
        const button = element('button', 'secondary matched-source-use');
        button.type = 'button';
        button.dataset.food = food.id;
        button.append(element('strong', '', `采用营养条目 · ${food.name}`),
          element('span', 'muted', [food.source_label, referenceEnergy(food)].filter(Boolean).join(' · ')));
        button.addEventListener('click', () => adoptReference(food));
        exactChoices.append(button);
      }
      if (picked.id.startsWith('vireo_') && !exactChoices.childElementCount) {
        exactChoices.append(element('p', 'muted', '尚无与该候选同名的营养条目。请在下方按实际菜名或做法查询参考。'));
      }
      if (multi() && select.id !== 'food' && info?.ingredient_photo_portion?.ready) {
        const supported = info.ingredient_photo_portion.foods;
        for (const food of ingredientMenu()) {
          if (!supported.includes(food.id)) continue;
          const base = food.name.split('（')[0];
          if (!names.has(base) && !(food.search_names || []).some(alias => names.has(alias))) continue;
          const button = element('button', 'secondary ingredient-portion-choice');
          button.type = 'button';
          button.dataset.food = food.id;
          button.append(element('strong', '', `核对食材做法 · ${food.name}`),
            element('span', 'muted', `${referenceEnergy(food)} · 选定后可按照片估克数`));
          button.addEventListener('click', () => adoptReference(food));
          exactChoices.append(button);
        }
      }
    }
    photos.refresh();
    sample.textContent = chineseSampleText(select.value); sample.hidden = !sample.textContent;
    preview.textContent = selected ? [referenceEnergy(selected), selected.source_label].filter(Boolean).join(' · ') : '';
    preview.hidden = !preview.textContent;
    fraction.value = '1'; renderServing();
  };
  select.addEventListener('change', updateSample);
  if (select === $('food')) singleMenuUpdate = updateSample;
  updateSample();
  const queryIndex = searchableMenu().map(food => ({food, name:searchKey(food.name),
    other:(food.search_names || []).map(searchKey)}));
  const updateMatches = () => {
    const input = field.value.trim(), query = searchKey(input);
    const alias = referenceAliases.get(input);
    const ranked = [];
    for (const entry of queryIndex) {
      const {food,name,other} = entry;
      if (category.value && category.value !== food.category) continue;
      const rank = !input || name === query ? 0 : food.name === alias || other.includes(query) ? 1
        : query && name.startsWith(query) ? 2 : query && [name,...other].some(value => value.includes(query)) ? 3 : -1;
      if (rank >= 0) ranked.push({food,rank});
    }
    ranked.sort((a,b) => a.rank - b.rank);
    searchCount.textContent = ranked.length
      ? `${ranked.length} 个参考条目` : '未找到对应参考。可输入菜名的一部分或切换类别。';
    matches.replaceChildren(...ranked.slice(0,limit).map(({food}) => {
      const item = element('li');
      const button = element('button','secondary menu-result');
      button.type = 'button';
      button.append(element('strong','',food.name),
        element('span','muted',[referenceEnergy(food),food.source_label].filter(Boolean).join(' · ')));
      button.addEventListener('click', () => {
        if (busy) return;
        field.value = food.name;
        field.dispatchEvent(new Event('input'));
        use.focus();
      });
      item.append(button);
      return item;
    }));
    more.hidden = ranked.length <= limit;
  };
  const suggestions = element('div', 'actions');
  const showCandidates = () => {
    suggestions.replaceChildren();
    const names = new Set();
    const inputAlias = referenceAliases.get(field.value.trim());
    if (inputAlias) names.add(inputAlias);
    for (const item of predictions()) {
      const food = foodEntry(item.class_name) || {name: item.name_zh};
      for (const name of predictionReferenceNames(food)) names.add(name);
    }
    const matched = namedReferences(names);
    if (select.id === 'food') {
      for (const dish of regionalCandidates) {
        for (const entry of regionalReferences(dish)) {
          if (!matched.includes(entry)) matched.push(entry);
        }
      }
    }
    const nameMatch = matched.length > 0;
    if (!matched.length && select.id === 'food') {
      for (const id of chinesePlateResult?.suggestions || []) {
        const food = menuEntry(id);
        if (food) matched.push(food);
      }
    }
    suggestions.hidden = !matched.length;
    if (matched.length) suggestions.append(element('span', 'muted', nameMatch ? '同名或常用别名的参考菜品' : '本盘候选，点选后核对做法'));
    for (const food of matched.slice(0,6)) {
      const button = element('button', 'secondary menu-suggestion', food.name);
      button.type = 'button';
      button.addEventListener('click', () => { if (!busy) { field.value = food.name; field.focus(); } });
      suggestions.append(button);
    }
  };
  details.addEventListener('toggle', () => { if (details.open) { showCandidates(); updateMatches(); } });
  field.addEventListener('input', () => { limit = 6; feedback.textContent = ''; showCandidates(); updateMatches(); });
  category.addEventListener('change', () => { limit = 6; updateMatches(); });
  more.addEventListener('click', () => {
    if (busy) return;
    const firstNew = limit;
    limit += 12;
    updateMatches();
    matches.children[firstNew]?.querySelector('button').focus();
  });
  details.addEventListener('platecandidates', showCandidates);
  use.addEventListener('click', () => {
    if (busy) return;
    const picked = searchableMenu().find(food => food.name === field.value.trim());
    if (!picked) { feedback.textContent = '请从列表中选择与实际做法相符的菜品。'; return; }
    adoptReference(picked);
  });
  details.append(element('summary', '', '查找有营养来源的菜品和食材'), label, field, suggestions,
    categoryLabel, category, searchCount, matches, more, use, feedback);
  const content = document.createDocumentFragment();
  content.append(exactChoices, details, preview, sample, serving, photos.panel);
  return content;
}

function scaleReading(select, target) {
  const details = element('details','scale-reading');
  const mode = element('select','scale-mode');
  mode.id = target.id + '-scale-mode';
  mode.append(new Option('扣除餐具','container'),new Option('餐前减餐后','leftovers'));
  const modeLabel = element('label','','计算方式'); modeLabel.htmlFor = mode.id;
  const readings = element('div','scale-fields');
  const reader = (id, title) => {
    const label = element('label','',title);
    const input = element('input','scale-' + id);
    input.type = 'number'; input.min = '0'; input.step = 'any'; input.id = target.id + '-scale-' + id;
    label.htmlFor = input.id;
    const wrapper = element('div'); wrapper.append(label,input); readings.append(wrapper);
    return {label,input};
  };
  const gross = reader('gross','食物连餐具（克）');
  const base = reader('base','空餐具（克）');
  const help = element('p','muted scale-hint','只称这一份可食食物和餐具。');
  const result = element('p','muted scale-result'); result.setAttribute('role','status');
  const use = element('button','secondary scale-use','采用计算出的克数');
  use.type = 'button';
  use.disabled = true;
  const netWeight = () => {
    const full = gross.input.valueAsNumber, less = base.input.valueAsNumber;
    const net = Math.round((full-less) * 100) / 100;
    return Number.isFinite(net) && Number.isFinite(less) && less >= 0 && net > 0 && net <= 5000 ? net : null;
  };
  const update = () => {
    const net = netWeight();
    mode.disabled = gross.input.disabled = base.input.disabled = busy;
    use.disabled = busy || net === null || !select.value || select.value === '__excluded__';
    result.textContent = net !== null ? `可食重量 ${gramReading.format(net)} 克`
      : gross.input.value && base.input.value ? '请核对读数，差值需大于 0 克且不超过 5000 克。' : '';
  };
  gross.input.addEventListener('input',update); base.input.addEventListener('input',update);
  mode.addEventListener('change', () => {
    const leftovers = mode.value === 'leftovers';
    gross.label.textContent = leftovers ? '餐前连餐具（克）' : '食物连餐具（克）';
    base.label.textContent = leftovers ? '餐后连餐具（克）' : '空餐具（克）';
    help.textContent = leftovers ? '两次使用同一餐具，只称同一道菜。称餐后重量前保留骨、壳等残余。' : '只称这一份可食食物和餐具。';
    gross.input.value = ''; base.input.value = ''; update();
  });
  details.addEventListener('scalecontrols', update);
  details.addEventListener('scaleclear', () => {
    gross.input.value = ''; base.input.value = ''; update();
  });
  use.addEventListener('click', () => {
    const grams = netWeight();
    if (busy || grams === null || target.disabled || target.hidden || !select.value || select.value === '__excluded__') return;
    target.value = String(grams);
    const before = scaleHundredths(base.input), after = scaleHundredths(gross.input);
    const weighedPhotoMeasurement = mode.value === 'container' && before !== null && after !== null && after - before === Math.round(grams * 100)
      ? {method:'scale_container', readings:[{before_grams:before / 100, after_grams:after / 100}]} : null;
    target.dispatchEvent(new CustomEvent('input',{bubbles:true, detail:{servingFood:select.value, portionMethod:'scale_net', weighedPhotoMeasurement}}));
    details.open = false;
    target.focus();
  });
  details.append(element('summary','','用电子秤读数计算克数'),help,modeLabel,mode,readings,result,use);
  return details;
}

const plateScaleDialog = $('plateScaleDialog');
let plateScaleRevision = 0;

function canWeighItem(item) {
  return !notEaten(item) && Boolean(item.className && (nutritionReady(item.className) || item.className.startsWith('open_food_')));
}

function scaleHundredths(input) {
  const value = input.valueAsNumber, scaled = Math.round(value * 100);
  return value >= 0 && Number.isSafeInteger(scaled) ? scaled : null;
}

function appendPlateScaleStep() {
  const steps = $('plateScaleSteps'), n = steps.children.length + 1;
  const row = element('div', 'plate-scale-step'), fields = element('div','scale-fields');
  const dish = element('select', 'plate-scale-food'), reading = element('input', 'plate-scale-reading');
  dish.id = 'plate-scale-dish-' + n; reading.id = 'plate-scale-reading-' + n;
  dish.add(new Option('选择本次称的菜品', ''));
  items.forEach((item, i) => {
    if (canWeighItem(item)) dish.add(new Option(`菜品 ${i + 1} · ${portionFoodName(item.className)}${item.status === 'excluded' ? '（暂不计热量）' : ''}`, item.id));
  });
  reading.type = 'number'; reading.min = '0'; reading.step = 'any'; reading.inputMode = 'decimal';
  for (const [control, title] of [[dish, `第 ${n} 次称哪道菜`], [reading, '操作后秤读数（克）']]) {
    const wrap = element('div'), label = element('label', '', title);
    label.htmlFor = control.id; wrap.append(label, control); fields.append(wrap);
  }
  row.append(fields, element('p','plate-scale-net')); steps.append(row);
  return dish;
}

function previewPlateScale() {
  const adding = $('plateScaleMode').value === 'add';
  $('plateScaleBaseLabel').textContent = adding ? '加第一道菜前的秤读数（克）' : '取第一道菜前的整盘秤读数（克）';
  $('plateScaleBase').placeholder = adding ? '已去皮可填 0' : '输入取菜之前的读数';
  let previous = scaleHundredths($('plateScaleBase'));
  let valid = previous !== null;
  const totals = new Map();
  const measurements = new Map();
  const rows = [...$('plateScaleSteps').children];
  for (const row of rows) {
    const id = row.querySelector('select').value;
    const reading = scaleHundredths(row.querySelector('input'));
    const net = previous === null || reading === null ? null : (adding ? reading - previous : previous - reading);
    const item = items.find(item => item.id === id && canWeighItem(item));
    const netValid = net !== null && net > 0 && net <= 500000;
    valid &&= Boolean(item && netValid);
    const line = row.querySelector('.plate-scale-net');
    line.textContent = net === null ? '' : netValid
      ? `${adding ? '本次加入' : '本次取出'} ${gramReading.format(net / 100)} 克`
      : `请核对读数：${adding ? '加菜后应变重' : '取菜后应变轻'}，每次相差应在 0 到 5000 克之间。`;
    line.classList.toggle('error', net !== null && !netValid);
    if (item && netValid) {
      totals.set(item, (totals.get(item) || 0) + net);
      if (!measurements.has(item)) measurements.set(item, []);
      measurements.get(item).push({before_grams:previous / 100, after_grams:reading / 100});
    }
    previous = reading;
  }
  const summary = $('plateScaleSummary');
  if (plateScaleRevision !== revision || !multi()) {
    valid = false; summary.textContent = '菜品列表已更新，请关闭后重新称重。';
  } else if ([...totals.values()].some(v => v > 500000)) {
    valid = false; summary.textContent = '同一道菜的累计份量超过 5000 克，请核对读数。';
  } else if (valid && totals.size) {
    const lines = [...totals].map(([item, weight]) => {
      const old = item.grams && Number(item.grams) !== weight / 100 ? `（原填 ${item.grams} 克）` : '';
      return `菜品 ${items.indexOf(item) + 1} · ${portionFoodName(item.className)}　${gramReading.format(weight / 100)} 克${old}`;
    });
    summary.textContent = '将填入以下实称份量：\n' + lines.join('\n');
  } else summary.textContent = '选好菜品并填入前后两次读数，即可核对份量。';
  $('plateScaleApply').disabled = busy || !valid || !totals.size;
  $('plateScaleNext').disabled = $('plateScaleApply').disabled;
  $('plateScaleUndo').disabled = busy || rows.length <= 1;
  return $('plateScaleApply').disabled ? null : {totals, measurements, method:adding ? 'plate_scale_add' : 'plate_scale_remove'};
}

$('openPlateScale').addEventListener('click', () => {
  if (busy || !multi() || $('openPlateScale').disabled) return;
  plateScaleRevision = revision;
  $('plateScaleMode').value = 'add'; $('plateScaleBase').value = '';
  $('plateScaleSteps').replaceChildren(); appendPlateScaleStep();
  previewPlateScale(); plateScaleDialog.showModal(); $('plateScaleBase').focus();
});
plateScaleDialog.addEventListener('input', previewPlateScale);
plateScaleDialog.addEventListener('change', previewPlateScale);
$('plateScaleNext').addEventListener('click', () => {
  if (!previewPlateScale()) return;
  appendPlateScaleStep().focus(); previewPlateScale();
});
$('plateScaleUndo').addEventListener('click', () => {
  const steps = $('plateScaleSteps');
  if (busy || steps.children.length <= 1) return;
  steps.lastElementChild.remove(); previewPlateScale();
});
$('plateScaleCancel').addEventListener('click', () => plateScaleDialog.close());
$('plateScaleApply').addEventListener('click', () => {
  const preview = previewPlateScale();
  if (!preview) return;
  const {totals, measurements, method} = preview;
  for (const [item, weight] of totals) {
    item.grams = String(weight / 100); item.servingFood = item.className; item.portionMethod = 'plate_scale'; item.confirmed = false;
    rememberWeighedPhoto(item, {method, readings:measurements.get(item)});
  }
  plateScaleDialog.close(); changed(); renderItems(); drawRegions();
  message(`已填入 ${totals.size} 道菜的实称份量。请逐项核对后再合计热量。`);
});

const plateTotal = window.plateTotalGuide?.({
  launcher: $('openPlateTotal'),
  readOnly: () => busy || !info || !multi() || draft.length > 0 || Boolean(editingId) || items.some(notEaten),
  draft: () => ({version: revision, rows: items.map(item => ({
    id: item.id, className: item.className, name: portionFoodName(item.className),
    grams: item.grams, method: item.portionMethod,
  }))}),
  async reconcile(payload, signal) {
    const response = await fetch('/api/reconcile-plate-weight', {method: 'POST', signal,
      headers: {'Content-Type': 'application/json', 'X-Food-Token': info.token}, body: JSON.stringify(payload)});
    const data = await response.json();
    if (!response.ok) throw Error(data.error || '核对失败。');
    return data;
  },
  apply(rows) {
    const matches = rows.map(row => [row, items.find(item => item.id === row.id && item.className === row.class_name)]);
    if (busy || matches.some(([, item]) => !item)) return;
    for (const [row, item] of matches) {
      const alreadyWeighed = row.method === 'weighed' && Number(item.grams) === row.grams
        && ['scale_net', 'plate_scale', 'plate_measured'].includes(item.portionMethod);
      if (!alreadyWeighed) {
        item.portionMethod = row.method === 'weighed' ? 'plate_measured' : row.method;
        delete item.pieceWeight;
        delete item.recipeServings;
      }
      item.grams = String(row.grams);
      item.servingFood = item.className;
      item.confirmed = false;
    }
    appliedPlatePortions = new Map(matches.map(([row, item]) => [item.id, {
      className: item.className, grams: row.grams, portionMethod: item.portionMethod, dependsOnPlate: row.method !== 'weighed',
    }]));
    $('plateTotalNotice').hidden = true;
    changed(); renderItems(); drawRegions();
    message('已填入核对后的克数，请逐项确认菜品和份量。');
  },
});

function notEaten(item) { return item.status === 'excluded' && item.reason === 'not_eaten'; }

function leftoverReadings(item) {
  if (item?.portionMethod !== 'leftover_difference' || !item.leftoverWeights) return null;
  return window.plateLeftovers?.consumed(item.leftoverWeights) === Number(item.grams) ? item.leftoverWeights : null;
}

const plateLeftovers = window.plateLeftovers?.create({
  launcher: $('openPlateLeftovers'),
  readOnly: () => busy || !info || !multi() || draft.length > 0 || Boolean(editingId),
  draft: () => ({version: revision, rows: items.map(item => ({
    key: item, id: item.id, className: item.className, name: portionFoodName(item.className),
    grams: item.grams, method: item.portionMethod, readings: leftoverReadings(item),
    notEaten: notEaten(item), excluded: item.status === 'excluded',
    eligible: (item.status !== 'excluded' || notEaten(item)) && nutritionReady(item.className),
  }))}),
  onHold(count) {
    message(count ? `已暂存 ${count} 道菜的读数。餐后在本页再次打开“餐前减餐后”即可继续。` : '已清空本页暂存的读数。');
  },
  persist: saveLeftoverDraft,
  apply(updates) {
    for (const update of updates) {
      const item = items.find(row => row.id === update.id);
      item.grams = update.grams > 0 ? String(update.grams) : '';
      item.status = update.grams > 0 ? 'included' : 'excluded';
      item.reason = update.grams > 0 ? '' : 'not_eaten';
      if (notEaten(item)) selectedGroups.delete(item.id);
      item.servingFood = item.className;
      item.portionMethod = 'leftover_difference';
      item.leftoverWeights = update.readings;
      delete item.pieceWeight;
      item.confirmed = false;
    }
    changed(); renderItems(); drawRegions();
    const hasZero = updates.some(row => row.grams === 0);
    message(hasZero ? '零克菜品已标为未食用。确认已吃菜品后即可合计。'
      : '已填入实际食用克数，请确认更改过的菜品和份量。');
  },
});

function readLeftoverDraft() {
  try {
    const saved = JSON.parse(localStorage.getItem(LEFTOVER_DRAFT_KEY));
    if (saved?.version !== 1 || typeof saved.id !== 'string' || !Array.isArray(saved.rows)
        || saved.rows.length < 2 || saved.rows.length > MAX_ITEMS) return null;
    if (!saved.rows.every(row => row && typeof row.class_name === 'string'
        && typeof row.name === 'string' && row.name.length <= 160
        && ['included', 'excluded'].includes(row.status) && typeof row.reason === 'string' && row.reason.length <= 200
        && (row.grams === null || (Number.isFinite(row.grams) && row.grams > 0 && row.grams <= 5000))
        && (!row.readings || window.plateLeftovers?.validSavedReadings(row.readings)))) return null;
    return saved.rows.some(row => row.readings?.before != null || row.readings?.after != null) ? saved : null;
  } catch { return null; }
}
function refreshLeftoverDraft() {
  const existing = readLeftoverDraft();
  $('savedPlateLeftovers').hidden = !existing;
  $('resumePlateLeftovers').disabled = busy || !info;
  $('removePlateLeftovers').disabled = busy;
}
function changeLeftoverDraft(before, update, signal) {
  const changed = () => {
    signal?.throwIfAborted();
    if (readLeftoverDraft()?.id !== before?.id) throw Error('另一标签页刚更新了称量草稿，请重新操作。');
    update();
    refreshLeftoverDraft();
  };
  return navigator.locks ? navigator.locks.request(LEFTOVER_DRAFT_KEY, signal ? {signal} : {}, changed) : changed();
}
async function saveLeftoverDraft(pairs, signal) {
  const before = readLeftoverDraft(), version = revision;
  if (before && !window.confirm('替换上次保存的称量草稿？')) return false;
  const readings = new Map(pairs.map(({id, before, after}) => [id, {before, after}]));
  const rows = items.map(item => {
    const grams = Number(item.grams);
    return {class_name:item.className, name:foodName(item.className), status:item.status, reason:item.reason,
      grams:grams > 0 && grams <= 5000 && !photoWeightMethods.has(item.portionMethod) ? grams : null,
      readings:readings.get(item.id) || null,
      ...nutritionInput(item.className)};
  });
  const source = {version:1, id:crypto.randomUUID(), rows};
  await changeLeftoverDraft(before, () => {
    if (version !== revision || !multi()) throw Error('菜品列表已变更，请重新核对称量草稿。');
    try { localStorage.setItem(LEFTOVER_DRAFT_KEY, JSON.stringify(source)); }
    catch { throw Error('浏览器无法保存称量草稿，请检查本机存储空间。'); }
  }, signal);
  if (!signal.aborted) message('称量草稿已存到本机。重开网页后可从混盘继续填写。');
  return true;
}
$('resumePlateLeftovers').addEventListener('click', () => {
  const saved = readLeftoverDraft();
  if (!plateLeftovers || !info || busy || !saved) return;
  const rows = saved.rows.map(row => {
    const label = window.foodPackageLabels.isId(row.class_name) && window.foodPackageLabels.read(row.package_label);
    const recipe = savedRecipe(row);
    const custom = row.class_name.startsWith('open_food_') && !nutritionReady(row.class_name);
    const available = !row.class_name || label || recipe || custom || foodEntry(row.class_name);
    return {row, label, recipe, custom, available};
  });
  if (rows.some(({row, label, recipe, available}) => !available || ((row.readings?.before != null || row.readings?.after != null)
      && !(label || recipe || nutritionReady(row.class_name))))) {
    message('草稿的营养来源已变化，暂时无法恢复。', true); return;
  }
  const names = rows.filter(entry => entry.custom)
    .map(({row}) => ({id:row.class_name, name:row.name, nutrition_ready:false}));
  let restoredNames;
  try { restoredNames = mergedOpenCatalog(names, true); }
  catch { message('草稿中的菜名资料已损坏。', true); return; }
  if (!prepareNewMeal('继续称量会替换当前照片和菜品。要载入已保存的草稿吗？')) return;
  if (restoredNames.length) { openFoodCatalog = restoredNames; populateSingleClasses(); }
  const pairs = [];
  items = rows.map(({row, label, recipe}) => {
    const className = row.class_name;
    if (label) packageLabels.set(className, label);
    if (recipe) recipes.set(className, recipe);
    const item = makeItem(newItemId(), [], className);
    item.status = row.status; item.reason = row.reason;
    if (row.grams !== null && !notEaten(item)) { item.grams = String(row.grams); item.portionMethod = 'draft_portion'; }
    if (row.readings) pairs.push({id:item.id, ...row.readings});
    return item;
  });
  changed(); renderItems(); drawRegions();
  plateLeftovers.restore(pairs);
  message('已载入菜名、旧克数和称量读数。补齐读数后可计算本次实吃量。');
});
$('removePlateLeftovers').addEventListener('click', async () => {
  const saved = readLeftoverDraft();
  if (busy || !saved || !window.confirm('移除保存的称量草稿？')) return;
  try {
    await changeLeftoverDraft(saved, () => localStorage.removeItem(LEFTOVER_DRAFT_KEY));
    message('已移除保存的称量草稿。');
  } catch (error) { message(error.message, true); }
});

function foodOption(food) {
  return new Option(food.name + (food.nutrition_ready ? '' : '（营养值待补充）'), food.id);
}
function appendFood101References(select) {
  const verified = (info?.classes || []).filter(food => food.nutrition_ready);
  if (!verified.length) return;
  const group = document.createElement('optgroup');
  group.label = '有营养来源的 Food-101 菜品';
  group.append(...verified.map(foodOption));
  select.append(group);
}
function mergedOpenCatalog(incoming, replace = false) {
  if (!Array.isArray(incoming) || incoming.length > 256) throw Error('开放菜品目录无效或超过256项，当前记录已保留。');
  const entries = new Map((replace ? [] : openFoodCatalog).map(food => [food.id, food]));
  const seen = new Set();
  for (const food of incoming) {
    if (!food || typeof food.id !== 'string' || !/^open_food_[a-f0-9]{20}$/.test(food.id)
      || typeof food.name !== 'string' || !food.name.trim() || [...food.name].length > 80 || /\p{C}/u.test(food.name) || seen.has(food.id)
      || (food.nutrition_ready != null && food.nutrition_ready !== false)
      || (entries.has(food.id) && entries.get(food.id).name !== food.name)) throw Error('开放菜品目录存在无效或冲突条目，当前记录已保留。');
    seen.add(food.id); entries.set(food.id, {id: food.id, name: food.name, nutrition_ready: false});
  }
  if (entries.size > 256) throw Error('当前图片的开放菜品目录超过256项，请换图后重试。');
  return [...entries.values()];
}
function instanceMass(value) {
  if (!value || value.target_scope !== 'food_instance' || !['pretrained_instance_regression', 'fpb_context_fusion'].includes(value.mass_source)
    || typeof value.grams_estimate !== 'number' || !Number.isFinite(value.grams_estimate) || value.grams_estimate <= 0) return null;
  if (value.mass_source === 'fpb_context_fusion' && (!Number.isFinite(value.original_g) || !(value.original_g > 0)
      || value.context_share !== .75 || value.estimated_g !== value.grams_estimate || value.estimated_g > 5000)) return null;
  return {...value};
}
function fpbPreparationReference(item) {
  const regions = regionsOf(item);
  if (regions.length !== 1 || regions[0].origin !== 'automatic' || !regions[0].liveMassEstimate) return null;
  const mass = regions[0].massEstimate;
  if (mass?.mass_source !== 'fpb_context_fusion' || !mass.preparation_reference_id) return null;
  return ingredientMenu().find(food => food.id === mass.preparation_reference_id && food.nutrition_ready) || null;
}
function photoWeightFor(item) {
  const regions = regionsOf(item);
  if (regions.length !== 1 || regions[0].origin !== 'automatic') return null;
  const region = regions[0];
  const mass = instanceMass(region.massEstimate);
  if (!mass || !region.detectedClass || !item.className) return null;
  if (item.className === region.detectedClass) return mass;
  if (item.className === fpbPreparationReference(item)?.id) return mass;
  const names = nutritionReferenceNames(foodEntry(region.detectedClass)?.name);
  const base = usdaEntry(item.className)?.base_class_name || item.className;
  const courseFood = info?.classes?.find(food => food.id === base && food.nutrition_ready);
  const matchingReference = (courseFood && names.has(courseFood.name))
    || namedReferences(names).some(food => food.id === item.className && food.nutrition_ready);
  return matchingReference ? mass : null;
}
async function post(url, payload, operation) {
  if (!info) throw Error('服务尚未就绪');
  if (!currentOperation(operation)) throw new DOMException('Request canceled', 'AbortError');
  const response = await fetch(url, {method: 'POST', signal: operation.controller.signal,
    headers: {'Content-Type': 'application/json', 'X-Food-Token': info.token}, body: JSON.stringify(payload)});
  const data = await response.json();
  if (!response.ok) throw Error(data.error || '处理失败');
  if (!currentOperation(operation)) throw new DOMException('Request canceled', 'AbortError');
  return data;
}
async function encodedImage(selectedFile) {
  if (!selectedFile || selectedFile.size > 8_000_000) throw Error('请选择小于8MB的图片');
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result.split(',')[1]);
    reader.onerror = () => reject(Error('无法读取图片，请重新选择'));
    reader.readAsDataURL(selectedFile);
  });
}
function kcal(result) {
  return (result.kcal_low === result.kcal_high ? result.kcal_low.toFixed(1) : result.kcal_low.toFixed(1) + '–' + result.kcal_high.toFixed(1)) + ' 千卡';
}
const localDateKey = date => window.mealTiming.localMinute(date).slice(0, 10);
const recordingTime = window.mealTiming.create(userChange => {
  if (userChange) for (const saved of savedMealDrafts.values()) saved.justSaved = null;
  window.weighedHistory?.refresh(readMealLog());
  refreshMealSaveButtons();
});
const logTimeEditor = window.mealTiming.editor({
  changeLog:changeMealLog, report:mealLogStatus,
  onSaved(date) {
    mealLogDate = date;
    renderMealLog();
    mealLogStatus('进餐时间和餐别已保存，当前显示 ' + date + ' 的记录。');
  },
});
function refreshMealSave(mode, estimate, button, note) {
  const saved = savedMealDrafts.get(mode);
  const today = localDateKey(new Date());
  const duplicate = estimate && saved?.key === estimate.draftKey &&
    ((recordingTime.defaultTime() && saved.justSaved === estimate)
      || saved.occurrences.some(item => recordingTime.matchesOccurrence(item, today)));
  button.disabled = busy || savingMealModes.has(mode) || !estimate || duplicate;
  button.hidden = !estimate;
  const suffix = '当前份量已保存到饮食记录。';
  if (duplicate && !note.textContent.endsWith(suffix)) note.textContent += suffix;
  if (!duplicate && note.textContent.endsWith(suffix)) note.textContent = note.textContent.slice(0, -suffix.length);
}
function refreshMealSaveButtons() {
  refreshMealSave('multi', lastMealEstimate, $('saveMeal'), $('mealNote'));
  refreshMealSave('single', lastSingleEstimate, $('saveSingleMeal'), $('note'));
}
function mealLogKcal(low, high) {
  return (low === high ? low.toFixed(1) : low.toFixed(1) + '–' + high.toFixed(1)) + ' 千卡';
}
function recentMeals(entries) {
  if (entries.length <= 200) return entries;
  const newest = entries.map((entry, index) => ({index, time:Date.parse(entry.at)}))
    .sort((a, b) => b.time - a.time || b.index - a.index).slice(0, 200);
  const keep = new Set(newest.map(item => item.index));
  return entries.filter((entry, index) => keep.has(index));
}
function readMealLog() {
  try {
    const entries = JSON.parse(localStorage.getItem(MEAL_LOG_KEY) || '[]');
    if (!Array.isArray(entries)) return [];
    return recentMeals(entries.filter(entry => entry && typeof entry.id === 'string' && /^\d{4}-\d{2}-\d{2}$/.test(entry.date)
      && typeof entry.at === 'string' && Number.isFinite(Date.parse(entry.at))
      && Number.isFinite(entry.kcal_low) && Number.isFinite(entry.kcal_high)
      && 0 <= entry.kcal_low && entry.kcal_low <= entry.kcal_high
      && Array.isArray(entry.items)));
  } catch { return []; }
}
function writeMealLog(entries) {
  localStorage.setItem(MEAL_LOG_KEY, JSON.stringify(entries));
  window.weighedHistory?.refresh(readMealLog());
}
function changeMealLog(mutate) {
  const update = () => {
    const next = mutate(readMealLog());
    if (next) writeMealLog(next);
  };
  return navigator.locks ? navigator.locks.request(MEAL_LOG_KEY, update) : update();
}
function portionIdentity(portion) {
  const method = portion.portionMethod || '';
  const evidence = {
    history_portion: portion.weighedHistoryKey,
    leftover_difference: leftoverReadings(portion),
    piece_weight: portion.pieceWeight,
    recipe_servings: portion.recipeServings,
  };
  return [method, evidence[method] ?? null];
}
function mealLogEstimate(result, key, excludedCount = 0) {
  const estimates = result.items ?? [result];
  if (!estimates.length) return null;
  return {
    draftKey: key, kcal_low: result.kcal_low, kcal_high: result.kcal_high, grams: result.grams,
    partial: Boolean(result.is_partial), excluded_count: excludedCount,
    ...(result.not_eaten?.length ? {not_eaten: result.not_eaten.map(({id}) => {
      const index = items.findIndex(item => item.id === id);
      const item = items[index];
      return {class_name: item.className || null, name: item.className ? foodName(item.className) : `菜品 ${index + 1}`, grams: 0,
        ...(leftoverReadings(item) ? {portion_method:'leftover_difference', leftover_weights:{...item.leftoverWeights}} : {})};
    })} : {}),
    weighedHistoryKeys: estimates.flatMap(({id, class_name}) => {
      const portion = result.items ? items.find(item => item.id === id) : singlePortion;
      return portion?.portionMethod === 'history_portion' && portion.weighedHistoryKey
        ? [{id: class_name, key: portion.weighedHistoryKey}] : [];
    }),
    items: estimates.map(({id, class_name, name_zh, grams, kcal_low, kcal_high, package_label, recipe}) => {
      const portion = result.items ? items.find(item => item.id === id) : singlePortion;
      const method = portion?.portionMethod;
      const parts = recipePartsFor(portion, class_name, grams, recipe);
      return {class_name, name:name_zh, grams, kcal_low, kcal_high,
        ...(package_label ? {package_label} : {}),
        ...(recipe ? {recipe} : {}),
        ...(portionMethodLabels.has(method) ? {portion_method:method === 'recipe_servings' && !parts ? 'entered' : method} : {}),
        ...(parts ? {recipe_servings:{...parts}} : {}),
        ...(method === 'leftover_difference' && leftoverReadings(portion)
          ? {leftover_weights:{...portion.leftoverWeights}} : {}),
        ...(method === 'piece_weight' && window.pieceWeights?.grams(portion.pieceWeight) === grams
          ? {piece_weight:{...portion.pieceWeight}} : {})};
    }),
  };
}
function renderMealLog() {
  const today = localDateKey(new Date());
  const stored = readMealLog();
  const byId = new Map(stored.map(entry => [entry.id, entry]));
  for (const [mode, saved] of savedMealDrafts) {
    saved.occurrences = saved.occurrences.filter(item => byId.has(item.id));
    for (const item of saved.occurrences) {
      const entry = byId.get(item.id);
      item.minute = window.mealTiming.recordedMinute(entry); item.type = entry.meal_type || '';
    }
    if (!saved.occurrences.length) savedMealDrafts.delete(mode);
  }
  const dates = [...new Set([today, ...stored.map(entry => entry.date)])].sort().reverse();
  if (!dates.includes(mealLogDate) || mealLogDate === today) mealLogDate = '';
  const date = mealLogDate || today;
  const select = $('mealLogDate');
  select.replaceChildren(...dates.map(day => new Option(day === today ? '今天 · ' + day : day, day)));
  select.value = date;
  const entries = stored.filter(entry => entry.date === date);
  logTimeEditor.reconcile(entries);
  if (mealLogEdit) {
    const current = entries.find(entry => entry.id === mealLogEdit.entry.id);
    if (JSON.stringify(current) !== mealLogEdit.snapshot) {
      closeMealLogEdit();
      mealLogStatus(current ? '这餐记录已变更，请按最新份量重新修改。' : '这餐记录已移除或切换了日期。');
    }
  }
  const low = entries.reduce((cents, entry) => cents + Math.round(100 * entry.kcal_low), 0) / 100;
  const high = entries.reduce((cents, entry) => cents + Math.round(100 * entry.kcal_high), 0) / 100;
  const partial = entries.filter(entry => entry.partial).length;
  $('mealLogSummary').textContent = entries.length
    ? `已保存 ${entries.length} 餐。${partial ? '已估算部分合计' : '记录合计'} ${mealLogKcal(low, high)}。`
      + (partial ? `其中 ${partial} 餐仍有未估算的食物。` : '')
    : '这一天尚未保存记录。';
  $('clearMealLog').hidden = date !== today || !entries.length;
  $('exportMealLog').disabled = !stored.length;
  renderMealLogWeek(stored);
  const chronological = entries.slice().reverse().sort((a, b) => Date.parse(b.at) - Date.parse(a.at));
  $('mealLogList').replaceChildren(...chronological.map(entry => {
    const row = element('li', 'meal-log-entry');
    const time = window.mealTiming.recordedMinute(entry).slice(11);
    const heading = [time, window.mealTiming.typeLabel(entry.meal_type), (entry.partial ? '部分 ' : '') + mealLogKcal(entry.kcal_low, entry.kcal_high)];
    const head = element('strong', '', heading.filter(Boolean).join(' · '));
    const actions = element('div', 'actions meal-log-actions');
    const reuse = element('button', 'secondary meal-log-reuse', '复用到新一餐');
    reuse.type = 'button'; reuse.dataset.id = entry.id; reuse.disabled = busy || !info;
    const remove = element('button', 'secondary meal-log-delete', '删除');
    remove.type = 'button'; remove.dataset.id = entry.id;
    remove.setAttribute('aria-label', `删除 ${time} 的餐食记录`);
    const editable = entry.items.some(editableLogItem);
    if (editable) {
      const edit = element('button', 'secondary meal-log-edit', '修改份量');
      edit.type = 'button'; edit.dataset.id = entry.id; edit.disabled = busy;
      edit.setAttribute('aria-label', `修改 ${time} 的餐食份量`);
      actions.append(edit);
    }
    const retime = element('button', 'secondary meal-log-retime', '修改时间和餐别');
    retime.type = 'button'; retime.dataset.id = entry.id; retime.disabled = busy;
    retime.setAttribute('aria-label', '修改 ' + time + ' 的进餐时间和餐别');
    actions.append(retime, reuse);
    if (info && reusableMealItems(entry).some(item => item.grams !== null)) {
      const portions = element('button', 'secondary meal-log-reuse', '带入上次份量');
      portions.type = 'button'; portions.dataset.id = entry.id; portions.dataset.portions = 'true';
      portions.disabled = busy;
      actions.append(portions);
    }
    actions.append(remove);
    const foods = element('ul', 'muted meal-log-foods');
    for (const item of entry.items) {
      if (typeof item?.name !== 'string') continue;
      const weight = Number.isFinite(item.grams) ? ` · ${gramReading.format(item.grams)} 克` : '';
      const subtotal = entry.items.length > 1 && editableLogItem(item) ? ' · ' + mealLogKcal(item.kcal_low, item.kcal_high) : '';
      let origin = item.portion_method === 'piece_weight' && Number.isFinite(item.grams) && window.pieceWeights?.grams(item.piece_weight) === item.grams
        ? window.pieceWeights.describe(item.piece_weight) : portionMethodLabels.get(item.portion_method);
      if (item.portion_method === 'recipe_servings') {
        origin = Number.isFinite(item.grams) && window.recipeServings?.grams(item.recipe_servings, item.recipe) === item.grams
          ? '配方等份换算（' + window.recipeServings.describe(item.recipe_servings) + '）' : '';
      }
      const readings = item.portion_method === 'leftover_difference' && Number.isFinite(item.grams)
        && window.plateLeftovers?.consumed(item.leftover_weights) === item.grams
        ? '（' + window.plateLeftovers.description(item.leftover_weights) + '）' : '';
      const label = window.foodPackageLabels?.isId(item.class_name) && window.foodPackageLabels.read(item.package_label);
      const recipe = item.recipe && savedRecipe(item);
      const source = label ? ' · ' + window.foodPackageLabels.description(label, false) : recipe ? ' · ' + recipeSpec(recipe) : '';
      const line = element('li', '', item.name + weight + subtotal + (origin ? ' · ' + origin : '') + readings + source);
      if (recipe && recipe.ingredients.length > 2) {
        const details = element('details');
        details.append(element('summary', '', '查看全部配方用量'), element('p', 'muted', recipeSpec(recipe, true)));
        line.append(details);
      }
      foods.append(line);
    }
    for (const item of Array.isArray(entry.not_eaten) ? entry.not_eaten : []) {
      if (item?.grams !== 0 || typeof item.name !== 'string') continue;
      const readings = item.portion_method === 'leftover_difference' && window.plateLeftovers?.consumed(item.leftover_weights) === 0
        ? ' · 餐前与餐后净重差值（' + window.plateLeftovers.description(item.leftover_weights) + '）' : '';
      foods.append(element('li', '', item.name + ' · 未食用（0 克）' + readings));
    }
    const pending = entry.partial
      ? (entry.excluded_count > 0 ? `（另有 ${entry.excluded_count} 份未估算）` : '（有食物未估算）') : '';
    row.append(head, foods);
    if (pending) row.append(element('p', 'muted', pending));
    const needsRecheck = entry.items.filter(item => item?.portion_method === 'prior_plate_estimate').length;
    if (needsRecheck) row.append(element('p', 'muted', `有 ${needsRecheck} 项克数仍沿用修改前的整盘结果。`));
    row.append(actions);
    if (info && !editable) row.append(element('p', 'muted', '这餐缺少可复核的原始营养条目，保留已记录份量。'));
    return row;
  }));
  refreshMealSaveButtons();
}
function renderMealLogWeek(entries) {
  const summary = window.mealLogBackup.week(entries);
  const summaryNode = $('mealLogWeekSummary');
  const list = $('mealLogWeekList');
  if (!summary.meals) {
    summaryNode.textContent = '最近 7 天还没有保存记录。';
    list.replaceChildren();
    return;
  }
  summaryNode.textContent = `最近 7 天有 ${summary.recorded} 天记录、共 ${summary.meals} 餐，合计 `
    + `${mealLogKcal(summary.kcal_low, summary.kcal_high)}。`
    + (summary.partial ? `其中 ${summary.partial} 餐仍有未估算的食物。` : '');
  const peak = Math.max(...summary.days.map(day => day.kcal_high), 1);
  list.replaceChildren(...summary.days.map(day => {
    const row = element('li', day.meals ? '' : 'empty');
    const label = element('span', 'meal-log-week-day', `${day.label} 周${day.weekday}`);
    const bar = element('span', 'meal-log-week-bar');
    bar.setAttribute('aria-hidden', 'true');
    const fill = element('span');
    fill.style.width = `${Math.round(1000 * day.kcal_high / peak) / 10}%`;
    bar.append(fill);
    const detail = element('span', 'meal-log-week-kcal',
      day.meals ? `${day.meals} 餐 · ${mealLogKcal(day.kcal_low, day.kcal_high)}` : '无记录');
    row.append(label, bar, detail);
    return row;
  }));
}
function editableLogItem(item) {
  const id = item?.class_name;
  const sourceReady = recipeId(id) ? Boolean(savedRecipe(item))
    : window.foodPackageLabels?.isId(id) ? Boolean(window.foodPackageLabels.read(item.package_label)) : nutritionReady(id);
  return typeof item?.class_name === 'string' && sourceReady
    && Number.isFinite(item.grams) && item.grams > 0 && item.grams <= 5000
    && Number.isFinite(item.kcal_low) && Number.isFinite(item.kcal_high)
    && item.kcal_low >= 0 && item.kcal_low <= item.kcal_high;
}
function closeMealLogEdit() {
  logTimeEditor.close();
  mealLogEdit?.controller?.abort();
  mealLogEdit = null;
  $('mealLogEdit').hidden = true;
}
function startMealLogEdit(entry) {
  closeMealLogEdit();
  const options = entry.items.flatMap((item, index) => editableLogItem(item)
    ? [new Option(`${index + 1}. ${item.name} · ${gramReading.format(item.grams)} 克`, String(index))] : []);
  if (!options.length) return;
  mealLogEdit = {entry, snapshot: JSON.stringify(entry), controller: null};
  $('mealLogEditTitle').textContent = `修改 ${entry.date} ${new Date(entry.at).toLocaleTimeString('zh-CN', {hour: '2-digit', minute: '2-digit'})} 的份量`;
  $('mealLogEditItem').replaceChildren(...options);
  $('mealLogEditGrams').value = entry.items[Number(options[0].value)].grams;
  for (const id of ['mealLogEditItem', 'mealLogEditGrams', 'mealLogEditSave']) $(id).disabled = false;
  $('mealLogEdit').hidden = false;
  $('mealLogEditGrams').focus(); $('mealLogEditGrams').select();
  const unavailable = entry.items.length - options.length;
  mealLogStatus(unavailable ? `另有 ${unavailable} 项缺少可复核的营养来源，将保留原值。` : '');
}
async function saveMealLogEdit(event) {
  event.preventDefault();
  const edit = mealLogEdit;
  if (!edit || edit.controller) return;
  const entry = edit.entry, index = Number($('mealLogEditItem').value);
  const original = entry.items[index], grams = $('mealLogEditGrams').valueAsNumber;
  if (!editableLogItem(original) || !Number.isFinite(grams) || grams <= 0 || grams > 5000) {
    mealLogStatus('请输入大于 0 且不超过 5000 的克数。', true); return;
  }
  const controller = new AbortController();
  edit.controller = controller;
  const timeout = setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);
  for (const id of ['mealLogEditItem', 'mealLogEditGrams', 'mealLogEditSave']) $(id).disabled = true;
  mealLogStatus('正在按所选营养来源重算…');
  try {
    const knownItems = entry.items.flatMap((item, i) => editableLogItem(item)
      ? [{id: 'row-' + i, class_name: item.class_name, grams: i === index ? grams : item.grams, confirmed: true,
        ...nutritionInput(item.class_name, item)}] : []);
    const response = await fetch('/api/estimate-meal', {method: 'POST', signal: controller.signal,
      headers: {'Content-Type': 'application/json', 'X-Food-Token': info.token}, body: JSON.stringify({items: knownItems})});
    const result = await response.json();
    if (!response.ok) throw Error(result.error || '重新估算失败。');
    const nextItem = result.items.find(item => item.id === 'row-' + index);
    if (!nextItem || nextItem.class_name !== original.class_name || nextItem.grams !== grams) throw Error('服务返回的菜品与份量不匹配。');
    // With older mixed-source records, retain the stored contribution of every untouched item.
    const complete = result.items.length === entry.items.length && result.items.every((item, i) => i === index
      || (item.kcal_low === entry.items[i].kcal_low && item.kcal_high === entry.items[i].kcal_high));
    const replacement = {...original, grams, kcal_low: nextItem.kcal_low, kcal_high: nextItem.kcal_high};
    const weightChanged = original.grams !== grams;
    if (weightChanged) {
      replacement.portion_method = 'manual_edit';
      delete replacement.piece_weight;
      delete replacement.recipe_servings;
      delete replacement.leftover_weights;
      delete replacement.original_portion_method;
    }
    const updated = {...entry, items: entry.items.map((item, i) => {
      if (i === index) return replacement;
      if (!weightChanged || !plateDerivedMethods.has(item?.portion_method)) return item;
      return {...item, original_portion_method: item.portion_method, portion_method: 'prior_plate_estimate'};
    })};
    for (const bound of ['kcal_low', 'kcal_high']) {
      updated[bound] = complete ? result[bound]
        : (Math.round(100 * entry[bound]) - Math.round(100 * original[bound]) + Math.round(100 * nextItem[bound])) / 100;
    }
    if (complete) updated.grams = result.grams;
    else if (Number.isFinite(entry.grams)) updated.grams = Number((entry.grams - original.grams + grams).toFixed(10));
    if (![updated.kcal_low, updated.kcal_high].every(Number.isFinite) || updated.kcal_low < 0
        || updated.kcal_low > updated.kcal_high || updated.grams < 0) throw Error('原记录中的份量或合计无法复核。');
    await changeMealLog(entries => {
      if (mealLogEdit !== edit || !$('mealLog').open) return;
      controller.signal.throwIfAborted();
      const current = entries.find(item => item.id === entry.id);
      if (JSON.stringify(current) !== edit.snapshot) throw Error('这餐记录已变更或删除，请查看最新记录。');
      return entries.map(item => item.id === entry.id ? updated : item);
    });
    if (mealLogEdit !== edit || !$('mealLog').open) return;
    controller.signal.throwIfAborted();
    closeMealLogEdit();
    renderMealLog();
    mealLogStatus(updated.items.some(item => item?.portion_method === 'prior_plate_estimate')
      ? '份量已保存。请复核仍沿用修改前整盘结果的菜品。' : '份量已保存，已更新这餐和当天合计。');
  } catch (error) {
    if (mealLogEdit === edit) {
      renderMealLog();
      const reason = error.name === 'QuotaExceededError' || error.name === 'SecurityError'
        ? '浏览器无法写入本机存储，请检查存储空间及权限。' : error.message;
      mealLogStatus(controller.signal.aborted ? '重新估算超时，原记录已保留。' : '修改未保存。' + reason, true);
    }
  } finally {
    clearTimeout(timeout);
    if (mealLogEdit === edit) {
      edit.controller = null;
      for (const id of ['mealLogEditItem', 'mealLogEditGrams', 'mealLogEditSave']) $(id).disabled = false;
    }
  }
}
function reusableMealItems(entry) {
  const available = [...catalog(), ...searchableMenu()].filter(food => food.nutrition_ready);
  return entry.items.slice(0, MAX_ITEMS).flatMap(item => {
    if (!item || typeof item.name !== 'string') return [];
    let className = item.class_name, label = null, recipe = null;
    if (window.foodPackageLabels?.isId(item.class_name)) {
      label = window.foodPackageLabels.read(item.package_label);
      if (!label) return [];
    } else if (recipeId(className)) {
      recipe = savedRecipe(item);
      if (!recipe) return [];
    } else if (typeof className === 'string') {
      if (!nutritionReady(className)) return [];
    } else {
      const matches = available.filter(food => food.name === item.name);
      if (matches.length !== 1) return [];
      className = matches[0].id;
    }
    const grams = Number.isFinite(item.grams) && item.grams > 0 && item.grams <= 5000 ? item.grams : null;
    const previousMethod = photoHistoryMethods.get(item.portion_method)
      ?? (photoWeightMethods.has(item.portion_method) ? item.portion_method : 'history_portion');
    return [{className, label, recipe, grams, previousMethod}];
  });
}
function prepareNewMeal(question) {
  const hasSingleDraft = Boolean($('food').value || $('grams').value);
  const currentMode = multi() ? 'multi' : 'single';
  const hasCurrentDraft = multi() ? items.length > 0 : hasSingleDraft;
  const hasOtherDraft = multi() ? hasSingleDraft : items.length > 0;
  const hasUnsavedDraft = hasCurrentDraft && savedMealDrafts.get(currentMode)?.revision !== revision;
  if ((file || hasOtherDraft || hasUnsavedDraft) && !window.confirm(question)) return false;
  const photo = $('photo');
  photo.value = '';
  photo.dispatchEvent(new Event('change'));
  if (!multi()) {
    $('mode').value = 'multi';
    $('mode').dispatchEvent(new Event('change'));
  }
  return true;
}
function reuseMeal(entry, withPortions) {
  const reusable = reusableMealItems(entry);
  if (!reusable.length) return mealLogStatus('这餐没有可对应到当前营养来源的菜品。', true);
  if (!prepareNewMeal('复用会替换当前照片和待核对菜品。要开始新一餐吗？')) return;
  for (const {className, label, recipe} of reusable) {
    if (label) packageLabels.set(className, label);
    if (recipe) recipes.set(className, recipe);
  }
  items = reusable.map(({className, grams, previousMethod}) => {
    const item = makeItem(newItemId(), [], className);
    if (withPortions && grams !== null) {
      item.grams = String(grams); item.servingFood = className;
      item.portionMethod = previousMethod;
    }
    return item;
  });
  changed(); renderItems(); drawRegions();
  $('mealItems').firstElementChild?.querySelector('.item-grams')?.focus();
  const skipped = entry.items.length - reusable.length;
  const detail = skipped ? `有 ${skipped} 份未匹配当前营养来源，未带入新一餐。` : '';
  const pending = entry.partial ? '原记录中未估算的食物如仍需要记录，请手动添加。' : '';
  const instruction = withPortions ? '已填克数来自上次记录，请按本次食用量逐项核对并确认。' : '请重新填写实际份量并逐项确认。';
  message(`已带入 ${reusable.length} 份菜名。` + instruction + detail + pending);
}
function mealLogStatus(text, bad = false) {
  $('mealLogStatus').textContent = text;
  $('mealLogStatus').className = bad ? 'error' : 'muted';
}
function nutritionNote(result) {
  if (result.package_label) {
    return `标签换算为 ${gramReading.format(result.kcal_per_100g_low)} 千卡/100 克。` + result.note;
  }
  const energy = referenceEnergy(result);
  if (result.recipe) {
    const batch = kcal({kcal_low:result.recipe_batch_kcal_low, kcal_high:result.recipe_batch_kcal_high});
    const density = kcal({kcal_low:result.kcal_per_100g_low, kcal_high:result.kcal_per_100g_high});
    return `整锅成品 ${gramReading.format(result.recipe.yield_grams)} 克，${batch}。`
      + `每 100 克 ${density}。` + result.note;
  }
  return (energy ? `参考热量密度 ${energy}。` : '')
    + (result.note || '基于公开营养参考值，配方不同会有差异。');
}
function showSingleEnergy(result) {
  const span = result.kcal_reference_range;
  $('result').textContent = result.estimated_kcal.toFixed(1) + ' 千卡';
  $('singleRange').hidden = !span;
  $('singleEnergyRange').textContent = span ? span.low.toFixed(1) + '–' + span.high.toFixed(1) + ' 千卡' : '';
  const basisNotes = {
    listed_reference_foods: '各参考配方均按本次克数换算，估计值取范围中点。',
    observed_sample_range: '按本次克数换算来源公布的样本上下限，估计值取范围中点。',
    user_recipe_reference: '按各食材的参考热量和成品重量换算，估计值取范围中点。',
    same_dish_recipes: '估计值采用所选营养条目，范围列出同一道菜的不同配方在相同克数下的热量。',
  };
  $('singleRangeNote').textContent = span ? basisNotes[span.basis]
    : '现有营养记录只给出一个热量值，暂无可比较的参考范围。';
  $('singleEnergySummary').hidden = false;
}
function addSources(container, result) {
  container.replaceChildren();
  if (result.package_label) {
    container.append(element('p', 'muted package-label-source', window.foodPackageLabels.description(result.package_label)));
  }
  const cited = new Set();
  const append = (url, label) => {
    if (typeof url !== 'string' || !/^https?:\/\//.test(url)) return;
    const link = document.createElement('a');
    link.href = url; link.target = '_blank'; link.rel = 'noopener noreferrer';
    link.textContent = label;
    container.append(link, document.createElement('br'));
    cited.add(url);
  };
  const references = result.references || [];
  for (const reference of references) append(reference.url, reference.description);
  if (result.kcal_reference_range?.basis === 'same_dish_recipes') {
    for (const reference of result.kcal_reference_range.references) {
      const alreadyListed = references.some(ref => ref.url === reference.url && ref.description === reference.description);
      if (!alreadyListed) append(reference.url, '范围参考 · ' + reference.description);
    }
  }
  for (const ingredient of result.recipe_ingredients || []) {
    container.append(element('p', 'muted recipe-source', `${ingredient.name_zh} · ${gramReading.format(ingredient.grams)} 克 · ${kcal(ingredient)}`));
    if (ingredient.package_label) {
      container.append(element('p', 'muted package-label-source', window.foodPackageLabels.description(ingredient.package_label, false)));
    }
    for (const reference of ingredient.references || []) append(reference.url, reference.description);
  }
  for (const url of result.sources || []) {
    if (!cited.has(url)) append(url, references.length ? '补充出处' : '营养数据来源');
  }
}
function predictionsInto(container, predictions, choose) {
  container.replaceChildren();
  for (const item of predictions || []) {
    const li = document.createElement('li');
    const modelName = {unified:unifiedLabel(), chinese:chineseModelLabel(), food101:'课程十类'}[item.model_profile];
    const value = typeof item.probability === 'number' && Number.isFinite(item.probability)
      ? (item.probability * 100).toFixed(1) + '%' : '';
    const label = (item.name_zh || foodName(item.class_name))
      + (modelName ? ' · ' + modelName : value ? ' ' + value : '');
    if (choose) {
      const button = element('button', 'secondary choose-prediction', label);
      button.type = 'button'; button.dataset.food = item.class_name;
      button.setAttribute('aria-label', '选择' + label);
      button.addEventListener('click', () => { if (!busy) choose(item.class_name); });
      li.append(button);
    } else li.textContent = label;
    container.append(li);
  }
}
function showSinglePredictions(result) {
  const target = $('predictions');
  const choose = id => choosePrediction($('food'), id);
  const automatic = result.profile === 'auto' || result.profile === 'unified';
  target.classList.toggle('prediction-groups', automatic);
  if (!automatic) { predictionsInto(target, result.predictions, choose); return; }
  target.replaceChildren();
  const preferred = result.routing?.preferred_profile;
  const branchNames = {unified: unifiedLabel(), chinese: chineseModelLabel(), food101: '课程十类模型'};
  const order = preferred === 'food101' ? ['unified', 'food101', 'chinese'] : ['unified', 'chinese', 'food101'];
  for (const branch of order) {
    const candidates = result.predictions.filter(food => (food.model_profile || result.profile) === branch);
    if (!candidates.length) continue;
    const group = element('li', 'model-candidates');
    group.dataset.model = branch;
    const list = element('ul', 'candidate-list');
    predictionsInto(list, candidates.map(({model_profile, probability, ...food}) => branch === 'unified' ? {...food, probability} : food), choose);
    const singleBranch = candidates.length === result.predictions.length;
    if (!singleBranch && result.routing?.status === 'selected' && preferred !== branch) {
      const detail = document.createElement('details');
      detail.append(element('summary', '', '其他模型候选 · ' + branchNames[branch]), list);
      group.append(detail);
    } else {
      const fallback = singleBranch && branch !== 'unified' ? '（当前可用分支）' : '';
      group.append(element('h4', '', branchNames[branch] + '候选' + fallback), list);
    }
    target.append(group);
  }
}
function choosePrediction(select, id) {
  if (!select) return;
  if (![...select.options].some(option => option.value === id)) {
    const archived = legacyChineseEntry(id);
    if (!archived) return;
    select.add(foodOption(archived));
  }
  select.value = id;
  select.dispatchEvent(new Event('change', {bubbles: true}));
  select.focus();
}
function svgElement(name, attributes) {
  const node = document.createElementNS(SVG, name);
  for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
  return node;
}
function cross(a, b, c) {
  return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
}
function onSegment(a, b, point) {
  return Math.abs(cross(a, b, point)) <= 1e-12
    && point[0] >= Math.min(a[0], b[0]) - 1e-12 && point[0] <= Math.max(a[0], b[0]) + 1e-12
    && point[1] >= Math.min(a[1], b[1]) - 1e-12 && point[1] <= Math.max(a[1], b[1]) + 1e-12;
}
function intersects(a, b, c, d) {
  return (cross(a, b, c) * cross(a, b, d) < 0 && cross(c, d, a) * cross(c, d, b) < 0)
    || onSegment(a, b, c) || onSegment(a, b, d) || onSegment(c, d, a) || onSegment(c, d, b);
}
function polygonBounds(points) {
  return [Math.min(...points.map(p => p[0])), Math.min(...points.map(p => p[1])),
    Math.max(...points.map(p => p[0])), Math.max(...points.map(p => p[1]))];
}
function regionError(points) {
  for (let i = 0; i < points.length; i++) {
    const a = points[(i + points.length - 1) % points.length], b = points[i], c = points[(i + 1) % points.length];
    if (onSegment(a, b, c) || onSegment(b, c, a)) return '边界不能折返或重叠，请撤销一点或重新圈选。';
    for (let j = i + 1; j < points.length; j++) {
      if (j === i + 1 || (i === 0 && j === points.length - 1)) continue;
      if (intersects(b, c, points[j], points[(j + 1) % points.length])) return '边界不能交叉，请沿同一种食物的可见边缘依次圈选。';
    }
  }
  const area = Math.abs(points.reduce((sum, p, i) => {
    const q = points[(i + 1) % points.length]; return sum + p[0] * q[1] - p[1] * q[0];
  }, 0)) / 2;
  const [left, top, right, bottom] = polygonBounds(points);
  const {naturalWidth: width, naturalHeight: height} = $('preview');
  if (area * width * height < 64 || (right - left) * width < 4 || (bottom - top) * height < 4) {
    return '圈选范围太小，请圈出更完整的可见食物部分。';
  }
  return '';
}
function containsPoint(points, point) {
  let inside = false;
  for (let i = 0, j = points.length - 1; i < points.length; j = i++) {
    const a = points[i], b = points[j];
    if (onSegment(a, b, point)) return true;
    if ((a[1] > point[1]) !== (b[1] > point[1])
      && point[0] < (b[0] - a[0]) * (point[1] - a[1]) / (b[1] - a[1]) + a[0]) inside = !inside;
  }
  return inside;
}
function polygonsOverlap(first, second) {
  const a = polygonBounds(first), b = polygonBounds(second);
  if (Math.min(a[2], b[2]) <= Math.max(a[0], b[0]) || Math.min(a[3], b[3]) <= Math.max(a[1], b[1])) return false;
  return first.some((point, i) => second.some((other, j) =>
    intersects(point, first[(i + 1) % first.length], other, second[(j + 1) % second.length])))
    || containsPoint(first, second[0]) || containsPoint(second, first[0]);
}
function showRegionWarnings(serverWarnings) {
  if (serverWarnings !== undefined) serverRegionWarnings = serverWarnings;
  const pairs = [];
  items.forEach((item, i) => items.slice(i + 1).forEach((other, offset) => {
    if (regionsOf(item).some(first => regionsOf(other).some(second => polygonsOverlap(first.polygon, second.polygon)))) {
      pairs.push([i + 1, i + offset + 2]);
    }
  }));
  const warnings = pairs.length
    ? ['区域可能重叠（' + pairs.map(pair => pair.map(index => '菜品 ' + index).join(' / ')).join('、') + '）。请检查是否属于同一份食物；同一份可勾选后合并，克数只计一次。'] : [];
  warnings.push(...serverRegionWarnings.filter(warning => !warning.includes('重叠')).map(warning => warning.replace(/[A-Za-z0-9_-]+/g, id => {
    const index = items.findIndex(item => item.id === id || regionsOf(item).some(region => region.id === id));
    return index < 0 ? id : '菜品 ' + (index + 1);
  })));
  $('regionWarnings').textContent = [...new Set(warnings)].join('\n');
  $('regionWarnings').hidden = !warnings.length;
}
function drawRegions() {
  const canvas = $('regionCanvas');
  const pins = $('regionPins');
  canvas.replaceChildren();
  pins.replaceChildren();
  pins.hidden = !multi() || !imageReady || draft.length > 0 || Boolean(editingId);
  items.forEach((item, index) => regionsOf(item).forEach((region, regionIndex) => {
    if (region.id === editingId) return;
    const color = colors[index % colors.length];
    canvas.append(svgElement('polygon', {points: region.polygon.map(p => p.map(v => v * 1000).join(',')).join(' '), fill: color,
      'fill-opacity': '.16', stroke: color, 'stroke-width': '3', 'vector-effect': 'non-scaling-stroke', 'data-region-id': region.id}));
    const [x, y] = region.polygon[0];
    const number = regionsOf(item).length > 1 ? `${index + 1}.${regionIndex + 1}` : String(index + 1);
    if (!pins.hidden) {
      const pin = element('button', 'region-pin', number);
      pin.type = 'button'; pin.style.left = `clamp(0px, ${x * 100}%, calc(100% - 34px))`;
      pin.style.top = `clamp(0px, ${y * 100}%, calc(100% - 34px))`;
      pin.style.borderColor = color;
      pin.setAttribute('aria-label', `核对区域 ${number}，${foodName(item.className)}`);
      pin.setAttribute('aria-controls', item.id + '-food');
      pin.addEventListener('click', () => {
        if (busy) return;
        const control = document.getElementById(item.id + '-food');
        control?.closest('.meal-item')?.scrollIntoView({block: 'start'});
        control?.focus({preventScroll: true});
      });
      pins.append(pin);
    }
  }));
  if (draft.length) {
    canvas.append(svgElement('polyline', {points: draft.map(p => p.map(v => v * 1000).join(',')).join(' '), fill: 'none',
      stroke: '#25372d', 'stroke-width': '2', 'stroke-dasharray': '7 4', 'vector-effect': 'non-scaling-stroke'}));
    for (const point of draft) canvas.append(svgElement('circle', {cx: point[0] * 1000, cy: point[1] * 1000, r: '7', fill: '#25372d', stroke: '#fff', 'stroke-width': '3'}));
  }
  if (keyboardFocus) {
    const [x, y] = keyboardCursor.map(v => v * 1000);
    canvas.append(svgElement('path', {d: `M ${x - 18} ${y} H ${x + 18} M ${x} ${y - 18} V ${y + 18}`, stroke: '#222', 'stroke-width': '2', 'vector-effect': 'non-scaling-stroke'}));
  }
  if (draft.length || editingId) $('regionTools').open = true;
  $('draftStatus').textContent = draft.length ? `已选 ${draft.length} / ${MAX_POINTS} 个点${editingId ? '（重新圈选）' : ''}，完成后可在菜品清单中核对。`
    : editingId ? '正在重新圈选，请沿可见部分添加点。' : imageReady && allRegions().length ? '点照片上的编号核对对应菜品。要补圈，请沿食物边缘依次点选。'
    : imageReady ? '依次点击图片，圈出一种食物的可见部分。' : '上传图片后即可圈选，也可手动添加菜品。';
  showRegionWarnings(); refreshControls();
}
function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text) node.textContent = text;
  return node;
}
function newItemId() {
  let id;
  do { id = 'region' + nextItem++; } while (items.some(item => item.id === id) || findRegion(id));
  return id;
}
function makeItem(id, regions = [], className = '') {
  return {id, regions, className, grams: '', confirmed: false, classReviewed: false, status: 'included', reason: ''};
}
function refreshReview(row, item) {
  const reasons = reviewReasons(item);
  const warning = row.querySelector('.item-review');
  warning.hidden = !reasons.length;
  warning.textContent = reasons.length ? (item.classReviewed ? '已主动选择实际菜品；原识别分歧：' : '需复核，请主动选择实际菜品：') + reasons.join('；') : '';
  const needsReview = reasons.length > 0 && !item.classReviewed && item.status !== 'excluded';
  row.classList.toggle('needs-review', needsReview);
  row.querySelector('.item-evidence > summary').textContent = needsReview ? '菜名待核对 · 查看识别详情' : '查看识别详情';
}
function displayRegionCandidates(view, region) {
  predictionsInto(view.querySelector('.item-predictions'), region.predictions,
    id => choosePrediction(view.closest('.meal-item')?.querySelector('.item-food'), id));
  const note = view.querySelector('.item-prediction-note');
  note.hidden = !region.predictions?.length && !region.rechecked;
  if (!region.predictions?.length) note.textContent = region.uncertainNames?.length
    ? '没有主要候选，可展开备选菜名并对照圈选位置。' : '圈内没有匹配的候选，可调整边界或手动填名。';
  else if (region.predictions.some(p => Number.isFinite(p.probability))) note.textContent = '局部分类候选；分数不是正确概率，不与定位分数混合。';
  else note.textContent = '本区域识别到的食物名称，请核对实际菜品。';
  const details = view.querySelector('.region-position-review');
  details.replaceChildren();
  details.hidden = !region.uncertainNames?.length;
  if (!details.hidden) {
    details.append(element('summary', '', '位置待核对的备选菜名'),
      element('p', 'muted', '这些预测框只有一部分落在圈内。选择名称可带入填名栏，核对后再保存。'));
    for (const name of region.uncertainNames) {
      const button = element('button', 'secondary', name);
      button.addEventListener('click', () => {
        if (busy) return;
        const editor = view.closest('.meal-item').querySelector('.name-editor');
        editor.closest('.item-options').open = true;
        editor.open = true;
        const field = editor.querySelector('.custom-name');
        field.value = name; field.focus();
      });
      details.append(button);
    }
  }
}

function renderItems() {
  $('mealItems').replaceChildren();
  $('mealEmpty').hidden = items.length > 0;
  $('mealItemCount').textContent = items.length + ' 道菜';
  $('mealScaleTools').hidden = $('mealCheckout').hidden = !items.length;
  selectedGroups = new Set([...selectedGroups].filter(id => items.some(item => item.id === id)));
  items.forEach((item, index) => {
    if (!servingMatchesFood(item, item.className)) {
      item.grams = ''; item.servingFood = ''; item.portionMethod = ''; item.confirmed = false;
      delete item.weighedHistoryKey; delete item.leftoverWeights; delete item.pieceWeight; delete item.recipeServings;
      plateLeftovers?.forget(item);
    }
    const row = element('article', 'meal-item');
    row.dataset.id = item.id; row.style.borderLeftColor = colors[index % colors.length];
    const heading = element('div', 'item-heading');
    const subtitle = regionsOf(item).length > 1 ? `${regionsOf(item).length} 个区域合为一份`
      : regionsOf(item)[0]?.origin === 'automatic' ? '自动找到' : regionsOf(item).length ? '已圈选' : '手动添加';
    const dishTitle = element('span');
    const dishHeading = element('h3');
    dishHeading.append(dishTitle, document.createTextNode(' '), element('span', 'muted item-origin', subtitle));
    heading.append(dishHeading);
    const remove = element('button', 'secondary item-remove', '移除');
    remove.setAttribute('aria-label', `移除菜品 ${index + 1}`);
    remove.addEventListener('click', () => {
      if (busy) return;
      if (regionsOf(item).some(region => region.id === editingId)) { editingId = null; draft = []; }
      items = items.filter(other => other.id !== item.id); selectedGroups.delete(item.id);
      serverRegionWarnings = []; changed(); renderItems(); drawRegions();
      const nextRow = $('mealItems').children[Math.min(index, items.length - 1)];
      (nextRow?.querySelector('.item-food') || $('addManualItem')).focus();
    });
    heading.append(remove); row.append(heading);
    const massText = element('p', 'item-mass-estimate'), massNote = element('p', 'item-mass-note');
    row.append(massText);
    const evidence = element('details', 'item-evidence');
    evidence.hidden = !regionsOf(item).length;
    evidence.append(element('summary', '', '查看识别详情'), massNote);
    const mergeLabel = element('label', 'item-confirm-label'); mergeLabel.hidden = true;
    const mergeChoice = element('input', 'item-merge-select'); mergeChoice.type = 'checkbox'; mergeChoice.checked = selectedGroups.has(item.id);
    mergeLabel.append(mergeChoice, element('span', '', '勾选以合并同一道菜的区域'));
    mergeChoice.addEventListener('change', () => { mergeChoice.checked ? selectedGroups.add(item.id) : selectedGroups.delete(item.id); refreshControls(); });
    const warning = element('p', 'warning item-review'); warning.setAttribute('role', 'status'); evidence.append(warning);
    regionsOf(item).forEach((region, regionIndex) => {
      const regionView = element('div', 'region-detail'); regionView.dataset.regionId = region.id;
      if (regionsOf(item).length > 1) regionView.append(element('strong', '', `区域 ${index + 1}.${regionIndex + 1}`));
      if (region.origin === 'automatic') regionView.append(element('p', 'item-detection-note', '自动定位：' + (region.detectedName || foodName(region.detectedClass)) + '。请核对边框是否只包含这一份食物。'));
      regionView.append(element('ol', 'item-predictions'), element('p', 'item-prediction-note'), element('details', 'region-position-review'));
      displayRegionCandidates(regionView, region);
      if (profile() === 'open_food') {
        const recheck = element('button', 'secondary item-recheck', '只复核此区域');
        recheck.addEventListener('click', () => reviewOpenRegions([region]));
        regionView.append(recheck);
      }
      const redraw = element('button', 'secondary item-redraw', regionsOf(item).length > 1 ? `重圈区域 ${regionIndex + 1}` : '重新圈选');
      redraw.addEventListener('click', () => {
        if (busy) return;
        editingId = region.id; draft = []; changed(); drawRegions(); $('draftError').textContent = '';
        message(`请重新圈选菜品 ${index + 1} 的区域 ${regionIndex + 1}；取消可保留原区域。`); $('regionCanvas').focus();
      });
      regionView.append(redraw); evidence.append(regionView);
      const audit = element('details', 'region-audit'); audit.append(element('summary', '', '标注审核（独立于热量确认）'));
      const occlusionLabel = element('label', '', '这个可见区域的遮挡程度'); occlusionLabel.htmlFor = region.id + '-occlusion';
      const occlusion = element('select', 'region-occlusion'); occlusion.id = occlusionLabel.htmlFor;
      for (const [value, text] of [['unknown', '尚未判断'], ['none', '未遮挡'], ['partial', '部分遮挡'], ['heavy', '严重遮挡']]) occlusion.add(new Option(text, value));
      occlusion.value = region.occlusion || 'unknown';
      occlusion.addEventListener('change', () => { region.occlusion = occlusion.value; region.reviewed = false; reviewed.checked = false; changed(); });
      const ignoreLabel = element('label', 'item-confirm-label');
      const ignore = element('input', 'region-ignore'); ignore.type = 'checkbox'; ignore.checked = Boolean(region.ignore);
      ignoreLabel.append(ignore, element('span', '', '将此区域标记为不参与检测评价（须说明原因）'));
      const ignoreReason = element('input', 'region-ignore-reason'); ignoreReason.type = 'text'; ignoreReason.maxLength = 500;
      ignoreReason.placeholder = '例如：类别不支持、无法辨认；不能把未标目标当背景'; ignoreReason.value = region.ignoreReason || ''; ignoreReason.hidden = !region.ignore;
      ignoreReason.setAttribute('aria-label', '忽略区域原因');
      ignore.addEventListener('change', () => { region.ignore = ignore.checked; ignoreReason.hidden = !region.ignore; region.reviewed = false; reviewed.checked = false; changed(); });
      ignoreReason.addEventListener('input', () => { region.ignoreReason = ignoreReason.value; region.reviewed = false; reviewed.checked = false; changed(); });
      const reviewedLabel = element('label', 'item-confirm-label');
      const reviewed = element('input', 'region-reviewed'); reviewed.type = 'checkbox'; reviewed.checked = Boolean(region.reviewed);
      reviewedLabel.append(reviewed, element('span', '', '已核对这个区域的边界、实际类别/忽略原因和遮挡程度'));
      reviewed.addEventListener('change', () => {
        if (reviewed.checked && ((!item.className && !region.ignore) || (region.ignore && !region.ignoreReason?.trim()))) {
          reviewed.checked = false; return message('请先选择实际菜品，或明确标记忽略并填写原因，再核对区域。', true);
        }
        region.reviewed = reviewed.checked; changed();
      });
      audit.append(occlusionLabel, occlusion, ignoreLabel, ignoreReason, reviewedLabel); regionView.append(audit);
    });
    const label = element('label', '', '菜名'); label.htmlFor = item.id + '-food';
    const select = element('select', 'item-food'); select.id = label.htmlFor;
    select.add(new Option('请选择实际菜品', ''));
    if (profile() === 'open_food') {
      for (const food of openFoodCatalog) select.add(foodOption(food));
      appendFood101References(select);
    } else {
      for (const food of catalog()) select.add(foodOption(food));
    }
    const historical = legacyChineseEntry(item.className);
    if (historical && ![...select.options].some(option => option.value === item.className)) select.add(foodOption(historical));
    const selectedMenu = menuEntry(item.className);
    if (selectedMenu) select.add(foodOption(selectedMenu));
    const selectedUsda = usdaEntry(item.className);
    if (selectedUsda) select.add(activeUsdaOption(selectedUsda));
    appendPackageOption(select, item.className);
    appendRecipeOption(select, item.className);
    select.add(new Option('不支持 / 无法确认，暂不估算', '__excluded__'));
    select.value = item.status === 'excluded' && !item.className ? '__excluded__' : item.className;
    const deferLabel = element('label', 'item-confirm-label item-defer-label');
    const defer = element('input', 'item-defer'); defer.type = 'checkbox';
    deferLabel.append(defer, element('span', '', '本次暂不计入热量'));
    const reasonLabel = element('label', 'item-reason-label', '暂不估算的原因'); reasonLabel.htmlFor = item.id + '-reason';
    const reason = element('select', 'item-exclusion-reason'); reason.id = reasonLabel.htmlFor;
    for (const [value, text] of [['', '请选择原因'], ['pending_weighing', '待称重或核对份量'], ['not_eaten', '实际未食用（0 克）'],
      ['unsupported', '不在当前支持类别中'], ['uncertain', '遮挡或模糊，无法确认类别'], ['other', '其他原因，暂不估算']]) reason.add(new Option(text, value));
    if (item.reason && ![...reason.options].some(option => option.value === item.reason)) reason.add(new Option(item.reason, item.reason));
    const gramsLabel = element('label', 'item-grams-label'); gramsLabel.htmlFor = item.id + '-grams';
    const grams = element('input', 'item-grams'); grams.id = gramsLabel.htmlFor; grams.type = 'number'; grams.min = '0'; grams.max = '5000'; grams.step = 'any'; grams.value = item.grams;
    grams.inputMode = 'decimal';
    trackServingSource(select, grams, item);
    const usePhotoWeight = element('button', 'secondary item-use-photo-weight', '填入照片估计克数');
    usePhotoWeight.type = 'button';
    const compareWeight = element('button', 'secondary item-fused-weight', '对照融合估重');
    compareWeight.type = 'button';
    const comparison = element('p', 'muted item-fused-comparison');
    comparison.setAttribute('role', 'status');
    const weightStatus = element('p', 'muted item-photo-weight-status');
    weightStatus.id = `${grams.id}-photo-source`;
    weightStatus.setAttribute('role', 'status');
    const updateWeightStatus = () => {
      const method = item.portionMethod;
      weightStatus.hidden = !photoWeightMethods.has(method) || grams.hidden;
      weightStatus.textContent = weightStatus.hidden ? ''
        : `${portionMethodLabels.get(method)} · 请对照本次可食份量核对后再确认。`;
      if (!weightStatus.hidden) grams.setAttribute('aria-describedby', weightStatus.id);
      else if (grams.getAttribute('aria-describedby') === weightStatus.id) grams.removeAttribute('aria-describedby');
    };
    const refreshMass = () => {
      const mass = profile() === 'open_food' ? photoWeightFor(item) : null;
      const live = Boolean(mass && regionsOf(item)[0].liveMassEstimate);
      const weight = mass ? referenceGrams(1, mass.grams_estimate, 1) : 0;
      massText.hidden = massNote.hidden = profile() !== 'open_food' || !regionsOf(item).length;
      usePhotoWeight.hidden = !live || !item.classReviewed || !nutritionReady(item.className) || item.status !== 'included'
        || !weight;
      const region = regionsOf(item)[0];
      compareWeight.hidden = usePhotoWeight.hidden || !region?.fusedMatchKey;
      const fused = region?.fusedEstimate?.class_name === item.className ? region.fusedEstimate : null;
      compareWeight.textContent = fused ? `填入融合估重 ${gramReading.format(referenceGrams(1, fused.estimated_g, 1))} 克` : '对照融合估重';
      comparison.hidden = compareWeight.hidden || !fused;
      comparison.textContent = comparison.hidden ? ''
        : `原版约 ${fused.original_g.toFixed(1)} 克，融合约 ${fused.estimated_g.toFixed(1)} 克。融合值取原版的 25% 和整盘与菜框模型（${fused.context_g.toFixed(1)} 克）的 75%。验证照片以中亚菜品为主。`;
      massText.textContent = mass ? `参考份量约 ${gramReading.format(weight || mass.grams_estimate)} 克${live ? '' : '（导入记录）'}` : '参考克数暂未匹配';
      const methodNote = mass?.mass_source === 'fpb_context_fusion' ? `融合估重约 ${gramReading.format(weight)} 克，FPB 原版 ${gramReading.format(mass.original_g)} 克。` : '';
      massNote.textContent = mass ? [methodNote, mass.note,
        !live ? '此提示随标注导入。重新自动识别后可使用本次照片估计。'
          : !nutritionReady(item.className) ? '请选择同名且有营养来源的条目，再核对是否采用估计克数。' : '',
      ].filter(Boolean).join(' ') : regionsOf(item).length > 1 ? '这一份包含多个区域，模型重量不能直接相加。'
        : '可手动录入克数，或在选定营养条目后使用可用的实称份量参考。';
      updateWeightStatus();
    };
    row.addEventListener('photoweightchange', refreshMass);
    const applyPhotoWeight = (estimate, method) => {
      const weight = referenceGrams(1, estimate, 1);
      if (!weight) return;
      grams.value = String(weight);
      grams.dispatchEvent(new CustomEvent('input', {bubbles:true, detail:{servingFood:item.className, portionMethod:method}}));
      grams.focus();
    };
    usePhotoWeight.addEventListener('click', () => {
      if (busy || usePhotoWeight.disabled || usePhotoWeight.hidden || !row.isConnected) return;
      const mass = photoWeightFor(item);
      if (mass) applyPhotoWeight(mass.grams_estimate, mass.mass_source === 'fpb_context_fusion' ? 'fused_photo_model' : 'photo_model');
    });
    compareWeight.addEventListener('click', async () => {
      if (busy || compareWeight.disabled || compareWeight.hidden || !row.isConnected || !photoWeightFor(item)) return;
      const region = regionsOf(item)[0], key = region.fusedMatchKey, selected = item.className;
      if (!key) return;
      if (region.fusedEstimate?.class_name === selected) {
        applyPhotoWeight(region.fusedEstimate.estimated_g, 'fused_photo_model');
        return;
      }
      const operation = beginOperation('正在比较本机的两种逐菜估重…');
      try {
        const result = await post('/api/compare-fused-portion', {image:await encodedImage(file), match_key:key,
          region_id:region.id, class_name:selected}, operation);
        if (!currentOperation(operation) || !row.isConnected) return;
        if (result.region_id !== region.id || result.class_name !== selected || result.mass_source !== 'fpb_context_fusion'
            || result.original_g !== photoWeightFor(item)?.grams_estimate || result.context_share !== .75
            || !Number.isFinite(result.context_g) || result.context_g <= 0
            || !Number.isFinite(result.estimated_g) || !referenceGrams(1, result.estimated_g, 1))
          throw Error('融合估重无效，请填写实际克数。');
        region.fusedEstimate = result;
        refreshMass();
        message('已算出融合估重。可选择填入参考克数，再确认实际食用份量。');
      } catch (error) { if (currentOperation(operation)) message(error.message, true); }
      finally { finishOperation(operation); }
    });
    const scale = scaleReading(select, grams);
    const pieces = window.pieceWeights?.guide(select, grams, item, () => busy, readMealLog) || document.createDocumentFragment();
    const personal = element('div');
    const confirmLabel = element('label', 'item-confirm-label item-nutrition-confirm');
    const confirm = element('input', 'item-confirmed'); confirm.type = 'checkbox'; confirm.checked = item.confirmed;
    confirmLabel.append(confirm, element('span', '', '菜名和食用量已核对，计入本餐'));
    const pendingNutrition = element('p', 'muted item-nutrition-pending', '选定营养条目后，这道菜才能计入热量。');
    const showStatus = () => {
      dishTitle.textContent = item.className ? `${index + 1}. ${foodName(item.className)}` : `菜品 ${index + 1}`;
      const excluded = item.status === 'excluded';
      const deferred = excluded && Boolean(item.className);
      const unavailable = Boolean(item.className) && !nutritionReady(item.className);
      const optionalWeight = profile() === 'open_food' && unavailable;
      deferLabel.hidden = !item.className || (unavailable && !deferred);
      defer.checked = deferred;
      deferLabel.lastElementChild.textContent = notEaten(item) ? '未食用（0 克），取消勾选可恢复计入' : '本次暂不计入热量';
      gramsLabel.textContent = deferred ? '食用量（克，暂不计入）'
        : optionalWeight ? '实称重量（克，可选）' : '食用量（克）';
      grams.placeholder = optionalWeight ? '可填写秤上的克数' : '填写实际吃下的克数';
      pendingNutrition.hidden = excluded || !unavailable;
      reasonLabel.hidden = reason.hidden = !excluded; reason.value = item.reason;
      gramsLabel.hidden = grams.hidden = notEaten(item) || (excluded && !deferred) || (unavailable && !item.className.startsWith('open_food_'));
      scale.hidden = grams.hidden;
      pieces.hidden = grams.hidden;
      syncPersonalPortion(personal, select, grams, item);
      usdaServingRefresh.get(select)?.();
      confirmLabel.hidden = excluded || unavailable;
      refreshMass(); refreshReview(row, item); refreshControls();
    };
    const clearSkippedWeight = () => {
      item.grams = ''; grams.value = ''; item.servingFood = ''; item.portionMethod = '';
      delete item.leftoverWeights; delete item.pieceWeight; delete item.recipeServings;
      item.confirmed = false; confirm.checked = false;
    };
    select.addEventListener('change', () => {
      const unknown = select.value === '__excluded__';
      const wasSkipped = notEaten(item);
      if (wasSkipped) clearSkippedWeight();
      const deferred = item.status === 'excluded' && !wasSkipped && Boolean(item.className && select.value) && !unknown;
      item.status = unknown || deferred ? 'excluded' : 'included';
      item.className = unknown ? '' : select.value;
      if (!deferred) item.reason = '';
      item.classReviewed = Boolean(item.className); item.confirmed = false; confirm.checked = false;
      for (const region of regionsOf(item)) region.reviewed = false;
      for (const checkbox of row.querySelectorAll('.region-reviewed')) checkbox.checked = false;
      if (unknown) { item.grams = ''; grams.value = ''; selectedGroups.delete(item.id); mergeChoice.checked = false; }
      scale.dispatchEvent(new Event('scaleclear'));
      changed(); if (wasSkipped) renderItems(); else showStatus();
    });
    defer.addEventListener('change', () => {
      const wasSkipped = notEaten(item);
      if (wasSkipped) clearSkippedWeight();
      item.status = defer.checked ? 'excluded' : 'included';
      item.reason = defer.checked ? 'pending_weighing' : '';
      item.confirmed = false; confirm.checked = false;
      if (defer.checked) { selectedGroups.delete(item.id); mergeChoice.checked = false; }
      changed(); if (wasSkipped) renderItems(); else showStatus();
    });
    reason.addEventListener('change', () => {
      const wasSkipped = notEaten(item);
      item.reason = reason.value;
      if (wasSkipped || notEaten(item)) clearSkippedWeight();
      changed(); renderItems();
    });
    grams.addEventListener('input', () => {
      const restore = notEaten(item) && grams.valueAsNumber > 0;
      if (restore) { item.status = 'included'; item.reason = ''; }
      item.grams = grams.value; item.confirmed = false; confirm.checked = false;
      changed(); if (restore) showStatus(); else updateWeightStatus();
    });
    confirm.addEventListener('change', () => {
      if (!item.classReviewed && reviewReasons(item).length) { confirm.checked = false; return message('请先主动选择实际菜品，完成识别分歧复核。', true); }
      item.confirmed = confirm.checked; changed();
    });
    row.append(label, select, gramsLabel, grams, usePhotoWeight, weightStatus, pendingNutrition,
      confirmLabel, deferLabel, reasonLabel, reason);
    row.append(usdaServingChoices(select, grams));
    if ((profile() !== 'food101' || selectedMenu) && chineseMenu().length) {
      row.append(menuSearch(select, grams, () => regionsOf(item).flatMap(region => region.predictions || []), item));
    }
    const extras = element('div', 'item-extras');
    extras.append(packagePanel(select, grams), recipePanel(select, grams), scale, pieces, personal);
    const options = element('details', 'item-options');
    options.append(element('summary', '', '更多记录方式'), extras);
    if (profile() === 'open_food') {
      const editor = element('details', 'name-editor');
      const field = element('input', 'custom-name');
      field.type = 'text'; field.id = item.id + '-custom-name';
      const caption = element('label', '', '实际菜名');
      caption.htmlFor = field.id;
      const save = element('button', 'secondary save-name', '采用这个菜名');
      const feedback = element('p', 'muted');
      feedback.setAttribute('role', 'status');
      save.addEventListener('click', async () => {
        if (busy) return;
        const name = field.value.normalize('NFKC').trim();
        if (!name || [...name].length > 80 || /\p{C}/u.test(name)) {
          feedback.textContent = '请输入 1 至 80 个可见字符。'; return;
        }
        const before = revision;
        const bytes = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(name));
        if (busy || before !== revision || !row.isConnected || field.value.normalize('NFKC').trim() !== name) return;
        const id = 'open_food_' + Array.from(new Uint8Array(bytes).slice(0, 10), n => n.toString(16).padStart(2, '0')).join('');
        try { openFoodCatalog = mergedOpenCatalog([{id, name, nutrition_ready: false}]); }
        catch (error) { feedback.textContent = error.message; return; }
        if (![...select.options].some(option => option.value === id)) select.add(foodOption({id, name}));
        select.value = id;
        select.dispatchEvent(new Event('change'));
        populateSingleClasses(); renderItems(); drawRegions();
        document.getElementById(item.id + '-food')?.focus();
        message('已记录人工核对的菜名。自填名称尚无营养来源。');
      });
      editor.append(element('summary', '', '没有合适的选项？填写菜名'), caption, field, save, feedback);
      extras.prepend(editor);
    }
    massNote.after(compareWeight, comparison);
    evidence.append(mergeLabel);
    row.append(namedPortionReference(item, select, grams), evidence, options);
    const readings = leftoverReadings(item);
    if (readings) {
      const caption = window.plateLeftovers.description(readings) + (notEaten(item) ? ' · 未食用（0 克）' : '');
      const note = element('p', 'muted leftover-portion-note', caption);
      grams.after(note);
      grams.addEventListener('input', () => note.remove(), {once:true});
    }
    if (item.portionMethod === 'history_portion') {
      const hint = element('p', 'muted history-portion-hint', '上次记录的份量，请核对本次食用量。');
      hint.id = grams.id + '-history';
      grams.setAttribute('aria-describedby', hint.id);
      grams.after(hint);
      grams.addEventListener('input', () => {
        hint.remove();
        if (grams.getAttribute('aria-describedby') === hint.id) grams.removeAttribute('aria-describedby');
      }, {once:true});
    }
    if (regionsOf(item).length > 1) {
      const split = element('button', 'secondary item-split', '拆为分别称重的多份');
      split.addEventListener('click', () => {
        if (busy) return;
        if (items.length - 1 + regionsOf(item).length > MAX_ITEMS) return message('拆分后超过12份，请先移除多余项。', true);
        const replacement = regionsOf(item).map(region => makeItem(newItemId(), [region], !item.className.startsWith('open_food_') && reviewReasons({regions: [region]}).length ? '' : item.className));
        items.splice(items.indexOf(item), 1, ...replacement); selectedGroups.clear(); changed(); renderItems(); drawRegions();
        message('已拆为独立份量。原克数未分配，请分别重新填写并确认。');
      });
      row.append(split);
    }
    row.append(element('p', 'item-subtotal'), element('p', 'item-note muted'), element('div', 'item-sources'));
    $('mealItems').append(row); showStatus();
  });
  refreshPlateCandidateButtons();
  refreshControls();
}
$('mergeItems').addEventListener('click', () => {
  if (busy || draft.length || editingId) return;
  const chosen = items.filter(item => selectedGroups.has(item.id));
  if (chosen.length < 2) return;
  if (chosen.some(item => item.status === 'excluded' || !regionsOf(item).length || !item.className)) return message('请先为要合并的区域选择同一种实际菜品。', true);
  if (new Set(chosen.map(item => item.className)).size !== 1) return message('只能合并已核对为同一种菜品、属于同一份量的区域。', true);
  const regions = chosen.flatMap(regionsOf), className = chosen[0].className;
  const merged = makeItem(newItemId(), regions, className);
  if (!className.startsWith('open_food_') && reviewReasons(merged).length) merged.className = '';
  const insertion = items.indexOf(chosen[0]);
  items = items.filter(item => !selectedGroups.has(item.id)); items.splice(insertion, 0, merged);
  selectedGroups.clear(); changed(); renderItems(); drawRegions();
  message(`已把 ${regions.length} 个区域归为同一份。原克数未相加，请重新填写这一份总克数并核对。`);
});
function addPoint(point) {
  if (busy || !multi() || !imageReady) return;
  if ((items.length >= MAX_ITEMS || allRegions().length >= MAX_ITEMS) && !editingId) return message('最多保留12个区域和12份菜品，请先移除多余区域。', true);
  if (draft.length >= MAX_POINTS) return message('每个区域最多 32 个点，请完成圈选或撤销一点。', true);
  const previous = draft[draft.length - 1];
  if (previous && Math.hypot(previous[0] - point[0], previous[1] - point[1]) < .002) return;
  if (draft.length >= 3 && Math.hypot(draft[0][0] - point[0], draft[0][1] - point[1]) < .012) {
    $('finishRegion').click();
    return;
  }
  if (draft.some(existing => Math.hypot(existing[0] - point[0], existing[1] - point[1]) < .002)) return;
  draft.push(point); $('draftError').textContent = ''; changed(); drawRegions();
}
$('regionCanvas').addEventListener('pointerdown', event => {
  if (event.button !== 0) return;
  event.preventDefault();
  keyboardFocus = false;
  const rect = event.currentTarget.getBoundingClientRect();
  addPoint([Math.min(1, Math.max(0, (event.clientX - rect.left) / rect.width)), Math.min(1, Math.max(0, (event.clientY - rect.top) / rect.height))]);
});
$('regionCanvas').addEventListener('focus', () => { keyboardFocus = true; drawRegions(); });
$('regionCanvas').addEventListener('blur', () => { keyboardFocus = false; drawRegions(); });
$('regionCanvas').addEventListener('keydown', event => {
  if (busy || !imageReady) return;
  const direction = {ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1]}[event.key];
  if (direction) {
    event.preventDefault(); keyboardFocus = true;
    keyboardCursor = keyboardCursor.map((v, i) => Math.min(1, Math.max(0, v + direction[i] * (event.shiftKey ? .1 : .02))));
    drawRegions();
  } else if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); addPoint([...keyboardCursor]); }
  else if (event.key === 'Escape') { event.preventDefault(); $('clearDraft').click(); }
  else if (event.key === 'Backspace') { event.preventDefault(); $('undoPoint').click(); }
});
$('finishRegion').addEventListener('click', () => {
  if (busy || draft.length < 3) return;
  const error = regionError(draft);
  $('draftError').textContent = error;
  if (error) return message(error, true);
  if (editingId) {
    const item = ownerOf(editingId), region = findRegion(editingId);
    region.polygon = draft.map(p => [...p]); region.predictions = []; region.origin = 'manual'; region.detectedClass = ''; region.massEstimate = null; region.rechecked = false; region.uncertainNames = [];
    region.reviewed = false; region.occlusion = 'unknown';
    item.confirmed = false; item.classReviewed = false; item.className = '';
  } else {
    if (items.length >= MAX_ITEMS || allRegions().length >= MAX_ITEMS) return;
    const id = newItemId();
    items.push(makeItem(id, [{id, polygon: draft.map(p => [...p]), origin: 'manual', detectedClass: '', predictions: [], reviewed: false, occlusion: 'unknown'}]));
  }
  serverRegionWarnings = [];
  draft = []; editingId = null; changed(); renderItems(); drawRegions();
  message('已添加圈选。可以继续圈出另一种食物，或分别识别已圈食物。');
});
$('undoPoint').addEventListener('click', () => { if (!busy) { draft.pop(); $('draftError').textContent = ''; changed(); drawRegions(); } });
$('clearDraft').addEventListener('click', () => { if (!busy) { draft = []; editingId = null; $('draftError').textContent = ''; changed(); drawRegions(); } });
$('addManualItem').addEventListener('click', () => {
  if (busy || items.length >= MAX_ITEMS) return;
  items.push(makeItem(newItemId()));
  changed(); renderItems(); drawRegions();
  $('mealItems').lastElementChild.querySelector('.item-food').focus();
  message('请填写实际菜品和这一项的克数，再勾选确认。');
});
$('recognitionProfile').addEventListener('change', () => {
  updateModeDescription(); window.foodExamples.update();
  if (activeOperation) cancelOperation('已切换菜品范围，旧请求已取消。');
  clearChinesePlate();
  $('grams').value = '';
  singleScale.dispatchEvent(new Event('scaleclear'));
  singlePieceGuide.dispatchEvent(new Event('piececlear'));
  cancelComponentEstimate(); clearComponentMass();
  pendingMass = multi() && profile() === 'chinese' && Boolean(file) && imageReady;
  pendingComponents = multi() && profile() === 'food101' && Boolean(file) && imageReady;
  openFoodCatalog = [];
  if (menuEntry($('food').value) || usdaEntry($('food').value)) $('food').value = '';
  items = []; draft = []; editingId = null; selectedGroups.clear(); lastDetectionMetadata = null; serverRegionWarnings = [];
  changed(); populateSingleClasses(); renderItems(); drawRegions();
  $('predictions').replaceChildren(); renderImagePredictions(); refreshModelStatus();
  pendingDetection = imageReady; maybeDetectFoods();
  maybeEstimateMass(); maybeEstimateComponents();
});
$('mode').addEventListener('change', () => {
  updateModeDescription();
  changed(); draft = []; editingId = null;
  $('regionTools').open = false;
  renderRegionalLookup();
  $('draftError').textContent = '';
  for (const id of ['singlePrediction', 'singleForm']) $(id).hidden = multi();
  for (const id of ['multiControls', 'multiForm']) $(id).hidden = !multi();
  $('regionCanvas').toggleAttribute('hidden', !multi());
  message(''); drawRegions();
  if (!multi()) { pendingMass = false; pendingComponents = false; }
  pendingDetection = imageReady && (multi() ? !items.length : !$('predictions').children.length && !$('food').value);
  maybeDetectFoods();
});
function setPickerPhoto(photo) {
  if (!photo) { $('photo').value = ''; return; }
  const transfer = new DataTransfer();
  transfer.items.add(photo);
  $('photo').files = transfer.files;
}
function showLoadedPhoto() {
  if (oversizedPhoto) return;
  $('uploadStatus').className = 'muted';
  $('uploadStatus').textContent = file && imageReady
    ? `已载入 ${file.name} · ${$('preview').naturalWidth} × ${$('preview').naturalHeight}`
    : '尚未选择图片。';
}
function selectGeneratedPhoto(photo) {
  setPickerPhoto(photo);
  $('photo').dispatchEvent(new Event('change'));
}
function clearOversizedPhoto() {
  oversizedPhoto = null;
  $('oversizedPhotoAction').hidden = true;
  $('oversizedPhotoStatus').textContent = '';
}
function hasPhotoDraft() {
  return Boolean(file || items.length || draft.length || $('food').value || $('grams').value);
}
$('cancelOversizedPhoto').addEventListener('click', () => {
  clearOversizedPhoto();
  showLoadedPhoto();
  $('photo').focus();
});
$('resizeOversizedPhoto').addEventListener('click', async () => {
  const pending = oversizedPhoto;
  if (!pending || pending.resizing || busy) return;
  pending.resizing = true;
  $('resizeOversizedPhoto').disabled = true;
  $('oversizedPhotoStatus').textContent = '正在本机缩小照片…';
  const sourceURL = URL.createObjectURL(pending.file);
  const canvas = document.createElement('canvas');
  try {
    const image = new Image();
    image.src = sourceURL;
    await image.decode();
    if (pending !== oversizedPhoto) return;
    const scale = RESIZED_PHOTO_EDGE / Math.max(image.naturalWidth, image.naturalHeight);
    canvas.width = Math.max(1, Math.round(image.naturalWidth * scale));
    canvas.height = Math.max(1, Math.round(image.naturalHeight * scale));
    const context = canvas.getContext('2d');
    context.imageSmoothingQuality = 'high';
    context.fillStyle = '#fff';
    context.fillRect(0, 0, canvas.width, canvas.height);
    context.drawImage(image, 0, 0, canvas.width, canvas.height);
    const blob = await new Promise(resolve => canvas.toBlob(resolve, 'image/jpeg', 0.90));
    if (pending !== oversizedPhoto) return;
    if (blob?.type !== 'image/jpeg' || !blob.size || blob.size > MAX_PHOTO_BYTES) throw Error('缩小失败');
    const name = pending.file.name.replace(/\.[^.]+$/, '').slice(0, 230) || '餐盘照片';
    const resized = new File([blob], `${name}-resized.jpg`, {type: blob.type});
    setPickerPhoto(resized);
    await loadPhoto(resized, true);
  } catch {
    if (pending === oversizedPhoto) {
      pending.resizing = false;
      $('resizeOversizedPhoto').disabled = busy;
      $('oversizedPhotoStatus').textContent = '未能缩小这张照片。可取消后选择较小的图片。';
    }
  } finally {
    canvas.width = canvas.height = 0;
    URL.revokeObjectURL(sourceURL);
  }
});

const dropZone = $('photoDropZone');
let dragDepth = 0;
function canDropPhoto() {
  return !$('photo').disabled && !$('cameraDialog').open;
}
dropZone.addEventListener('dragenter', event => {
  if (!event.dataTransfer.types.includes('Files')) return;
  event.preventDefault();
  dragDepth++;
  dropZone.classList.toggle('drop-active', canDropPhoto());
});
dropZone.addEventListener('dragover', event => {
  if (!event.dataTransfer.types.includes('Files')) return;
  event.preventDefault();
  event.dataTransfer.dropEffect = canDropPhoto() ? 'copy' : 'none';
});
dropZone.addEventListener('dragleave', () => {
  dragDepth = Math.max(0, dragDepth - 1);
  if (!dragDepth) dropZone.classList.remove('drop-active');
});
dropZone.addEventListener('drop', event => {
  if (!event.dataTransfer.types.includes('Files')) return;
  event.preventDefault();
  dragDepth = 0;
  dropZone.classList.remove('drop-active');
  if (!canDropPhoto()) return;
  if (event.dataTransfer.files.length !== 1) {
    uploadError('请一次拖入一张餐盘照片。');
    return;
  }
  selectGeneratedPhoto(event.dataTransfer.files[0]);
});

const cameraDialog = $('cameraDialog'), cameraVideo = $('cameraVideo'), cameraStill = $('cameraStill');
let cameraRequest = 0;
function releaseCamera() {
  for (const track of cameraVideo.srcObject?.getTracks() || []) track.stop();
  cameraVideo.srcObject = null;
}
function closeCamera() {
  cameraRequest++;
  releaseCamera();
  cameraStill.width = cameraStill.height = 0;
  if (cameraDialog.open) cameraDialog.close();
}
function cameraFailed(error) {
  releaseCamera();
  cameraVideo.hidden = cameraStill.hidden = true;
  $('takePhoto').hidden = $('usePhoto').hidden = $('retakePhoto').hidden = true;
  $('cameraChooseFile').hidden = false;
  const reason = error?.name === 'NotAllowedError' ? '相机权限未开启。可在浏览器的网站设置中允许使用相机。'
    : error?.name === 'NotFoundError' ? '未找到可用的摄像头。'
    : error?.name === 'NotReadableError' ? '摄像头可能正在被其他应用使用。'
    : '当前无法打开摄像头。';
  $('cameraStatus').textContent = reason + ' 也可以直接选择餐盘照片。';
}
async function startCamera() {
  const request = ++cameraRequest;
  releaseCamera();
  cameraStill.width = cameraStill.height = 0;
  cameraVideo.hidden = cameraStill.hidden = true;
  $('usePhoto').hidden = $('retakePhoto').hidden = $('cameraChooseFile').hidden = true;
  $('takePhoto').hidden = false; $('takePhoto').disabled = true;
  $('cameraStatus').textContent = '正在请求摄像头，请在浏览器中允许拍照。';
  try {
    if (!navigator.mediaDevices?.getUserMedia) throw Error('camera unavailable');
    const stream = await navigator.mediaDevices.getUserMedia({
      video: {facingMode: {ideal: 'environment'}, width: {ideal: 1600}, height: {ideal: 1200}}, audio: false
    });
    if (!cameraDialog.open || request !== cameraRequest) {
      for (const track of stream.getTracks()) track.stop();
      return;
    }
    cameraVideo.hidden = false;
    cameraVideo.srcObject = stream;
    stream.getVideoTracks()[0]?.addEventListener('ended', () => {
      if (cameraDialog.open && cameraVideo.srcObject === stream) cameraFailed();
    }, {once: true});
    await cameraVideo.play();
    if (!cameraDialog.open || request !== cameraRequest || cameraVideo.srcObject !== stream) return;
    $('takePhoto').disabled = false;
    $('cameraStatus').textContent = '让餐盘完整入镜，再按拍照。估整餐重量时，请从正上方拍摄一个餐盘。';
    $('takePhoto').focus();
  } catch (error) {
    if (cameraDialog.open && request === cameraRequest) cameraFailed(error);
  }
}
$('openCamera').addEventListener('click', () => {
  photoChoice++;
  clearOversizedPhoto();
  setPickerPhoto(file);
  showLoadedPhoto();
  cameraDialog.showModal();
  startCamera();
});
$('cancelCamera').addEventListener('click', closeCamera);
cameraDialog.addEventListener('cancel', event => { event.preventDefault(); closeCamera(); });
cameraDialog.addEventListener('close', () => { if (!cameraDialog.open && cameraVideo.srcObject) closeCamera(); });
window.addEventListener('pagehide', closeCamera);
document.addEventListener('visibilitychange', () => { if (document.hidden && cameraDialog.open) closeCamera(); });
$('cameraChooseFile').addEventListener('click', () => { closeCamera(); $('photo').click(); });
$('retakePhoto').addEventListener('click', startCamera);
$('takePhoto').addEventListener('click', () => {
  const width = cameraVideo.videoWidth, height = cameraVideo.videoHeight;
  if (!width || !height || !cameraVideo.srcObject) return;
  const scale = Math.min(1, 1920 / Math.max(width, height));
  cameraStill.width = Math.round(width * scale); cameraStill.height = Math.round(height * scale);
  cameraStill.getContext('2d').drawImage(cameraVideo, 0, 0, cameraStill.width, cameraStill.height);
  releaseCamera();
  cameraVideo.hidden = $('takePhoto').hidden = true;
  cameraStill.hidden = $('retakePhoto').hidden = $('usePhoto').hidden = false;
  $('usePhoto').disabled = false;
  const replacesDraft = Boolean(file || items.length || draft.length || $('food').value || $('grams').value);
  $('usePhoto').textContent = replacesDraft ? '使用照片并替换当前餐盘' : '使用照片';
  $('cameraStatus').textContent = replacesDraft ? '核对照片后可替换当前餐盘及已填份量。' : '核对照片后即可开始识别。';
  $('usePhoto').focus();
});
$('usePhoto').addEventListener('click', () => {
  const request = cameraRequest;
  $('usePhoto').disabled = true;
  cameraStill.toBlob(blob => {
    if (!cameraDialog.open || request !== cameraRequest) return;
    if (!blob) {
      $('cameraStatus').textContent = '未能保存这次拍摄，请重拍。';
      $('retakePhoto').focus(); return;
    }
    const photo = new File([blob], '餐盘拍照.jpg', {type: 'image/jpeg'});
    closeCamera();
    selectGeneratedPhoto(photo);
  }, 'image/jpeg', 0.90);
});
$('useExample').addEventListener('click', () => window.foodExamples.load());
$('photo').addEventListener('click', () => {
  if (!oversizedPhoto?.resizing) return;
  clearOversizedPhoto();
  showLoadedPhoto();
});
$('photo').addEventListener('change', async event => {
  const selected = event.target.files[0] || null;
  // A native picker can return an empty change on cancel. The in-app
  // meal-reuse action explicitly dispatches an empty change to clear its photo.
  if (!selected && event.isTrusted) { setPickerPhoto(file); showLoadedPhoto(); return; }
  await loadPhoto(selected);
});
async function loadPhoto(selected, resized = false) {
  const choice = ++photoChoice;
  clearOversizedPhoto();
  if (cameraDialog.open) closeCamera();
  let nextURL = null;
  if (selected) {
    $('uploadStatus').className = 'muted';
    $('uploadStatus').textContent = `正在读取 ${selected.name}（${(selected.size / 1000000).toFixed(2)} MB）…`;
    try {
      if (selected.size > MAX_PHOTO_BYTES) throw Error('请选择不超过 8 MB 的图片。');
      const candidate = new Image();
      nextURL = URL.createObjectURL(selected);
      candidate.src = nextURL;
      try { await candidate.decode(); }
      catch { throw Error('无法读取此图片，请选择 JPEG、PNG 或其他浏览器支持的图片。'); }
      if (candidate.naturalWidth * candidate.naturalHeight > MAX_PHOTO_PIXELS) {
        if (choice !== photoChoice) { URL.revokeObjectURL(nextURL); return; }
        if (resized) throw Error('缩小图仍超过 2000 万像素，请选择较小的图片。');
        URL.revokeObjectURL(nextURL);
        setPickerPhoto(file);
        oversizedPhoto = {file:selected, resizing:false};
        $('uploadStatus').textContent = `${selected.name} · ${candidate.naturalWidth} × ${candidate.naturalHeight}，超过 2000 万像素。`;
        $('oversizedPhotoStatus').textContent = hasPhotoDraft()
          ? '可在本机缩小照片。继续会替换当前餐盘。' : '可在本机缩小照片后进行识别。';
        $('oversizedPhotoAction').hidden = false;
        $('resizeOversizedPhoto').disabled = busy;
        return;
      }
    } catch (error) {
      if (nextURL) URL.revokeObjectURL(nextURL);
      if (choice !== photoChoice) return;
      setPickerPhoto(file);
      uploadError(error.message + (hasPhotoDraft() ? ' 当前餐盘已保留。' : ''));
      return;
    }
    if (choice !== photoChoice) { URL.revokeObjectURL(nextURL); return; }
  }
  if (activeOperation) cancelOperation('已更换图片，旧请求已取消。');
  uploadGeneration++;
  mixedPlate.reset();
  clearChinesePlate();
  $('grams').value = '';
  singleScale.dispatchEvent(new Event('scaleclear'));
  singlePieceGuide.dispatchEvent(new Event('piececlear'));
  cancelComponentEstimate();
  file = selected;
  pendingComponents = multi() && profile() === 'food101' && Boolean(file);
  openFoodCatalog = [];
  $('food').value = '';
  populateSingleClasses();
  clearComponentMass();
  refreshComponentMassStatus();
  $('massResult').textContent = ''; $('massNote').textContent = '总重只针对整张照片，不会分配给每道菜。';
  $('massStatus').textContent = info?.mass_model?.message || '';
  pendingMass = multi() && profile() !== 'open_food' && Boolean(file);
  imageReady = false;
  $('regionTools').open = false;
  if (previewURL) URL.revokeObjectURL(previewURL);
  previewURL = null;
  const resizedDownload = $('downloadResizedPhoto');
  resizedDownload.hidden = true;
  resizedDownload.removeAttribute('href');
  items = []; draft = []; editingId = null; nextItem = 1;
  selectedGroups.clear(); lastDetectionMetadata = null; resetAnnotationForm();
  serverRegionWarnings = [];
  $('draftError').textContent = '';
  changed(); renderItems(); drawRegions();
  pendingDetection = !!file;
  $('detectionProgress').textContent = '';
  $('predictions').replaceChildren();
  renderImagePredictions();
  $('predictionNote').textContent = profile() === 'open_food'
    ? '识别后列出整图发现的食物名称，可能有多种食物；不表示Top-3分类备选。'
    : '识别完成后会显示三个候选，请再核对菜品。候选不代表照片中有三种食物。';
  showRegionWarnings();
  $('imageStage').hidden = true; $('placeholder').hidden = false;
  if (!file) { $('preview').removeAttribute('src'); showLoadedPhoto(); refreshControls(); return; }
  const thisURL = nextURL; previewURL = thisURL;
  $('preview').onload = () => {
    if (thisURL !== previewURL) return;
    imageReady = true; $('imageStage').hidden = false; $('placeholder').hidden = true;
    showLoadedPhoto();
    if (resized) {
      resizedDownload.href = thisURL;
      resizedDownload.download = selected.name;
      resizedDownload.hidden = false;
    }
    message(multi() ? '新图片已载入，正在准备自动识别；原菜品列表已清空。' : '图片已载入，可以识别菜品。');
    drawRegions();
    refreshControls(); maybeDetectFoods(); maybeEstimateMass(); maybeEstimateComponents(); mixedPlate.maybeRun();
  };
  $('preview').onerror = () => { if (thisURL === previewURL) { imageReady = false; uploadError('无法读取此图片，请选择 JPEG、PNG 或其他浏览器支持的图片。'); refreshControls(); } };
  $('preview').src = thisURL;
  refreshControls();
}
function maybeDetectFoods() {
  if (mixedMode || !pendingDetection || busy || !imageReady || !file) return;
  if (!multi()) {
    if (recognizerReady()) recognizeSingle();
    return;
  }
  if (items.length || draft.length || editingId) return;
  if (!detectorReady()) {
    $('detectionProgress').textContent = profile() === 'auto' ? '区域检测需要指定识别范围，或切换到中餐混盘估重。' : '自动识别尚未就绪，可以先圈选可见食物或手动添加。';
    return;
  }
  detectFoods();
}
async function detectFoods() {
  if (busy || !multi() || !file || !imageReady || !detectorReady() || draft.length || editingId) return;
  changed(); const selectedFile = file;
  detecting = true; const operation = beginOperation('正在自动识别多种食物…');
  $('detectionProgress').textContent = '正在本机查找食物并核对局部图像，首次加载可能较慢。可随时取消等待。';
  try {
    const result = await post('/api/detect', {image: await encodedImage(selectedFile), profile: profile(),
      ...(fpbPortions() ? {method:'fpb_portions'} : {})}, operation);
    if (!currentOperation(operation)) return;
    if (fpbPortions() && result.detector?.method !== 'fpb_portions') throw Error('服务未返回所选 FPB 模型的结果。请重新启动当前版本。');
    if (!Array.isArray(result.regions) || result.regions.length > MAX_ITEMS) throw Error('自动识别返回的区域无效，请重试或手动圈选。');
    const nextCatalog = result.profile === 'open_food' ? mergedOpenCatalog(result.catalog) : openFoodCatalog;
    const availableCatalog = result.profile === 'open_food' ? nextCatalog : catalog();
    const ids = new Set();
    const replacement = result.regions.map(region => {
      if (typeof region.id !== 'string' || !/^[A-Za-z0-9_-]{1,64}$/.test(region.id) || ids.has(region.id)
        || !Array.isArray(region.polygon) || region.polygon.length < 3 || region.polygon.length > MAX_POINTS
        || region.polygon.some(point => !Array.isArray(point) || point.length !== 2
          || point.some(value => typeof value !== 'number' || !Number.isFinite(value) || value < 0 || value > 1))
        || regionError(region.polygon)) throw Error('自动识别返回的区域无效，请重试或手动圈选。');
      ids.add(region.id);
      const suggestion = region.suggested_class || region.detected_class;
      const {fused_match_key, ...original} = region;
      const record = {id: region.id, polygon: region.polygon.map(point => [...point]), origin: 'automatic',
        detectedClass: region.detected_class || '', predictions: region.predictions || [],
        needsReview: Boolean(region.needs_review), reviewReason: region.review_reason || '', detectedName: region.detected_name || '',
        massEstimate: instanceMass(region.mass_estimate), liveMassEstimate: true,
        fusedMatchKey: fused_match_key, original: structuredClone(original), reviewed: false, occlusion: 'unknown'};
      const item = makeItem(region.id, [record], availableCatalog.some(food => food.id === suggestion) ? suggestion : '');
      if (result.profile !== 'open_food' && (record.needsReview || reviewReasons(item).length)) item.className = '';
      return item;
    });
    openFoodCatalog = nextCatalog; populateSingleClasses();
    items = replacement; draft = []; editingId = null; selectedGroups.clear(); lastDetectionMetadata = result.detector || null;
    serverRegionWarnings = result.warnings || [];
    if (result.selection?.truncated) serverRegionWarnings.push(`候选区域共有 ${result.selection.candidate_count} 个，本次只显示 ${result.selection.returned_count} 个。请检查是否还有食物未列出，可移除误检后补圈或手动添加。`);
    renderItems(); drawRegions();
    renderImagePredictions(result.image_predictions || []);
    $('detectionProgress').textContent = items.length
      ? `自动找到 ${items.length} 个区域。点照片上的编号，核对菜名和份量。`
      : '暂时没认出菜品。可以在照片上补圈，也可以手动添加菜名。';
    message(result.note || $('detectionProgress').textContent);
  } catch (error) {
    if (currentOperation(operation)) {
      $('detectionProgress').textContent = '自动识别未完成。当前列表和份量已保留，可重试、圈选或手动添加。';
      message(error.message, true);
    }
  } finally { finishOperation(operation); }
}
$('openDetector').addEventListener('change', () => {
  $('redetectConfirm').hidden = true;
  refreshModelStatus(); refreshControls();
  if (imageReady) $('detectionProgress').textContent = '已切换模型，点击自动识别以使用所选模型。';
});
$('detectFoods').addEventListener('click', () => {
  if (busy) return;
  if (items.length) {
    $('redetectConfirm').hidden = false;
    $('confirmRedetect').focus();
  } else detectFoods();
});
$('confirmRedetect').addEventListener('click', detectFoods);
$('cancelRedetect').addEventListener('click', () => {
  $('redetectConfirm').hidden = true;
  $('detectFoods').focus();
});
$('recognize').addEventListener('click', recognizeSingle);
async function recognizeSingle() {
  if (!file || busy || !imageReady || !recognizerReady()) return;
  changed(); const selectedFile = file;
  $('predictions').replaceChildren(); $('predictionNote').textContent = '正在读取所选图片…';
  const operation = beginOperation('正在识别…');
  try {
    const result = await post('/api/predict', {image: await encodedImage(selectedFile), profile: profile()}, operation);
    if (!currentOperation(operation)) return;
    if (result.profile === 'open_food') { openFoodCatalog = mergedOpenCatalog(result.catalog); populateSingleClasses(); }
    $('food').value = '';
    $('food').dispatchEvent(new Event('change', {bubbles: true}));
    showSinglePredictions(result);
    renderImagePredictions(['auto','unified','chinese','open_food'].includes(result.profile) ? result.predictions : []);
    $('predictionNote').textContent = result.profile === 'auto' ? result.note : result.note + (result.profile === 'open_food' ? ' 列出发现的食物名称，可能有多种食物。' : ' 三个候选均针对同一种菜品，请核对。');
    message('点选照片中的实际菜品，或手动查找后填写份量。');
  } catch (error) { if (currentOperation(operation)) message(error.message, true); }
  finally { finishOperation(operation); }
}
function openRegionSuggestions(data, names) {
  const predictions = data.predictions;
  const uncertainNames = data.uncertain_names === undefined ? [] : data.uncertain_names;
  if (!Array.isArray(predictions) || !Array.isArray(uncertainNames) || predictions.length + uncertainNames.length > MAX_ITEMS
    || predictions.some(p => !p || !names.has(p.class_name) || names.get(p.class_name) !== p.name_zh)
    || uncertainNames.some(name => typeof name !== 'string' || !name.trim() || [...name].length > 80 || /\p{C}/u.test(name))) {
    throw Error('区域复核候选无效，保留已有记录。');
  }
  const allNames = predictions.map(p => p.name_zh).concat(uncertainNames);
  if (new Set(allNames).size !== allNames.length) throw Error('区域复核菜名重复，保留已有记录。');
  return {predictions: predictions.map(p => ({class_name: p.class_name, name_zh: p.name_zh})), uncertainNames, rechecked: true};
}
async function reviewOpenRegions(selected) {
  if (busy || !selected.length || !file || !imageReady || !recognizerReady() || draft.length || editingId) return;
  const regions = selected.map(({id, polygon}) => ({id, polygon}));
  const operation = beginOperation(regions.length === 1 ? '正在复核这个可见区域…' : '正在逐个复核可见区域…');
  try {
    const result = await post('/api/predict', {image: await encodedImage(file), regions, profile: 'open_food'}, operation);
    if (!currentOperation(operation)) return;
    const nextCatalog = mergedOpenCatalog(result.catalog);
    const returned = new Map();
    const names = new Map(result.catalog.map(food => [food.id, food.name]));
    if (result.profile !== 'open_food' || !Array.isArray(result.regions) || result.regions.length !== regions.length)
      throw Error('区域复核返回不完整，保留已有记录。');
    for (const candidate of result.regions) {
      if (!candidate || returned.has(candidate.id) || !regions.some(r => r.id === candidate.id))
        throw Error('区域复核结果与请求不一致，保留已有记录。');
      returned.set(candidate.id, openRegionSuggestions(candidate, names));
    }
    const added = nextCatalog.filter(food => !openFoodCatalog.some(old => old.id === food.id));
    openFoodCatalog = nextCatalog;
    if (added.length) {
      populateSingleClasses();
      for (const select of $('mealItems').querySelectorAll('.item-food')) {
        for (const food of added) select.insertBefore(foodOption(food), select.querySelector('optgroup'));
      }
    }
    let clearedPhotoWeight = false;
    for (const region of selected) {
      const item = ownerOf(region.id);
      const row = $('mealItems').querySelector(`[data-id="${item.id}"]`);
      const view = row.querySelector(`[data-region-id="${region.id}"]`);
      Object.assign(region, returned.get(region.id));
      if (region.massEstimate && !region.predictions.some(prediction => prediction.class_name === region.detectedClass)) {
        region.massEstimate = null;
        if (item.portionMethod === 'photo_model' || item.portionMethod === 'fused_photo_model') {
          const grams = row.querySelector('.item-grams');
          grams.value = '';
          grams.dispatchEvent(new Event('input', {bubbles:true}));
          clearedPhotoWeight = true;
        }
        row.dispatchEvent(new Event('photoweightchange'));
      }
      displayRegionCandidates(view, region);
      refreshReview(row, item);
    }
    showRegionWarnings();
    message(clearedPhotoWeight ? '区域复核未支持原菜名，已清除这项照片估重。请重新核对份量。'
      : '区域候选已更新。已核对的菜名和份量已保留。');
  } catch (error) {
    if (currentOperation(operation)) message(error.message, true);
  } finally { finishOperation(operation); }
}
$('recognizeRegions').addEventListener('click', async () => {
  if (busy || !file || !imageReady || !recognizerReady() || draft.length || editingId) return;
  if (profile() === 'open_food') return reviewOpenRegions(allRegions());
  const regions = allRegions().map(region => ({id: region.id, polygon: region.polygon}));
  if (!regions.length) return;
  changed(); const selectedFile = file;
  const operation = beginOperation('正在分别识别可见区域…');
  try {
    const result = await post('/api/predict', {image: await encodedImage(selectedFile), regions, profile: profile()}, operation);
    if (!currentOperation(operation)) return;
    for (const prediction of result.regions) {
      const region = findRegion(prediction.id), item = ownerOf(prediction.id);
      if (!region) continue;
      region.predictions = prediction.predictions; region.massEstimate = null;
      item.confirmed = false; item.classReviewed = false;
      if (result.needs_review) {
        region.needsReview = true; region.reviewReason = 'chinese_candidate_requires_confirmation';
        if (item.status !== 'excluded') item.className = '';
      }
    }
    for (const item of items) if (item.status !== 'excluded' && reviewReasons(item).length) item.className = '';
    renderItems(); showRegionWarnings(result.warnings || []);
    message(result.note || '请逐项选择实际菜品，填写克数并勾选确认。');
  } catch (error) { if (currentOperation(operation)) message(error.message, true); }
  finally { finishOperation(operation); }
});
for (const id of ['food', 'grams']) $(id).addEventListener(id === 'grams' ? 'input' : 'change', changed);
trackServingSource($('food'), $('grams'), singlePortion);
const singleScale = scaleReading($('food'), $('grams'));
const singlePieceGuide = window.pieceWeights?.guide($('food'), $('grams'), singlePortion, () => busy, readMealLog) || document.createDocumentFragment();
$('singlePersonal').before(singleScale, singlePieceGuide);
$('food').addEventListener('change', () => {
  singleScale.dispatchEvent(new Event('scaleclear'));
  syncPersonalPortion($('singlePersonal'), $('food'), $('grams'));
  usdaServingRefresh.get($('food'))?.();
  $('singleMenu').querySelector('.package-label')?.dispatchEvent(new Event('packagelabelcontrols'));
  $('singleMenu').querySelector('.recipe-builder')?.dispatchEvent(new Event('recipecontrols'));
});
$('estimate').addEventListener('click', async () => {
  if (busy) return;
  clearSingle(); const operation = beginOperation('正在计算…');
  try {
    const name = $('food').value;
    if (!name) throw Error('请先选择实际菜品');
    if (!nutritionReady(name)) throw Error('该菜品的营养来源待补，请选择与实际做法相符的营养参考。');
    const grams = Number($('grams').value);
    if (!$('grams').value.trim() || !Number.isFinite(grams) || grams <= 0) throw Error('请输入有效克数');
    if (grams > 5000) throw Error('份量不能超过5000克');
    const payload = {class_name: name, grams, ...nutritionInput(name)};
    const result = await post('/api/estimate', payload, operation);
    if (!currentOperation(operation)) return;
    showSingleEnergy(result); $('note').textContent = nutritionNote(result);
    const draftKey = JSON.stringify([uploadGeneration, payload, portionIdentity(singlePortion)]);
    lastSingleEstimate = mealLogEstimate(result, draftKey);
    addSources($('sources'), result); message('已按输入份量计算。');
  } catch (error) { if (currentOperation(operation)) message(error.message, true); }
  finally { finishOperation(operation); }
});
$('estimateMeal').addEventListener('click', async () => {
  if (busy || !items.length || draft.length || editingId) return;
  clearMeal(); const operation = beginOperation('正在核对各项份量…');
  try {
    const payload = items.map((item, index) => {
      const region_ids = regionsOf(item).map(region => region.id);
      if (item.status === 'excluded') {
        if (!item.reason) throw Error(`请为菜品 ${index + 1} 选择暂不估算的原因`);
        return {id: item.id, region_ids, status: 'excluded', reason: item.reason};
      }
      if (!item.className) throw Error(`请为菜品 ${index + 1} 选择实际菜品`);
      if (!nutritionReady(item.className)) return {id: item.id, region_ids, status: 'excluded', reason: 'nutrition_source_pending'};
      if (reviewReasons(item).length && !item.classReviewed) throw Error(`请主动选择菜品 ${index + 1} 的实际类别，完成分歧复核`);
      const grams = Number(item.grams);
      if (!item.grams.trim() || !Number.isFinite(grams) || grams <= 0) throw Error(`请为菜品 ${index + 1} 输入有效克数`);
      if (['retrieved_portion','retrieved_portion_history','ingredient_photo_model','ingredient_photo_model_history',
           'ingredient_retrieval','ingredient_retrieval_history'].includes(item.portionMethod) && sameFoodInAnotherItem(item)) {
        throw Error(`「${foodName(item.className)}」的照片参考覆盖全盘同名菜。请合并同菜项目或分别填写食用克数。`);
      }
      if (grams > 5000) throw Error(`菜品 ${index + 1} 的份量不能超过5000克`);
      if (!item.confirmed) throw Error(`请核对菜品 ${index + 1} 的类别和份量并勾选确认`);
      return {id: item.id, region_ids, class_name: item.className, grams, confirmed: true, ...nutritionInput(item.className)};
    });
    const result = await post('/api/estimate-meal', {items: payload}, operation);
    if (!currentOperation(operation)) return;
    for (const estimate of result.items) {
      const row = [...$('mealItems').children].find(row => row.dataset.id === estimate.id);
      if (!row) continue;
      const method = items.find(item => item.id === estimate.id)?.portionMethod;
      const basis = photoWeightMethods.has(method) ? ` · ${portionMethodLabels.get(method)}` : '';
      row.querySelector('.item-subtotal').textContent = `${estimate.name_zh} · ${estimate.grams} 克 · ${kcal(estimate)}${basis}`;
      row.querySelector('.item-note').textContent = nutritionNote(estimate); addSources(row.querySelector('.item-sources'), estimate);
    }
    for (const excluded of result.excluded || []) {
      const row = [...$('mealItems').children].find(row => row.dataset.id === excluded.id);
      if (row) row.querySelector('.item-subtotal').textContent = '暂不估算；此项未计入热量，不能视为零热量。';
    }
    for (const skipped of result.not_eaten || []) {
      const row = [...$('mealItems').children].find(row => row.dataset.id === skipped.id);
      if (row) row.querySelector('.item-subtotal').textContent = '未食用（0 克）。';
    }
    const excludedCount = result.excluded_count ?? result.excluded?.length ?? 0;
    const skippedCount = result.not_eaten?.length || 0;
    const noneEaten = !result.items.length && !excludedCount && skippedCount > 0;
    $('mealResult').textContent = result.items.length ? (result.is_partial ? '部分合计 ' : '合计 ') + kcal(result)
      : noneEaten ? '本餐没有食用记录' : '暂无可估算的菜品';
    const counts = `已估算 ${result.items.length} 份，另 ${excludedCount} 份未估算。` + (skippedCount ? `明确未食用 ${skippedCount} 份。` : '');
    const includedMethods = result.items.map(({id}) => items.find(item => item.id === id)?.portionMethod);
    const usesRetrieved = includedMethods.some(method => method === 'retrieved_portion' || method === 'retrieved_portion_history');
    const usesPhotoWeight = includedMethods.some(method => photoWeightMethods.has(method) && !method.startsWith('retrieved_portion'));
    $('mealNote').textContent = counts + (result.items.length ? `已估算份量共 ${result.grams} 克。` : '')
      + (usesPhotoWeight ? '合计包含照片模型估重，热量随实际克数变化。' : '')
      + (usesRetrieved ? '合计包含同菜照片检索的参考份量，已按确认克数换算。' : '')
      + (result.note || '');
    const portions = items.map(item => (item.status === 'included' || notEaten(item)) ? portionIdentity(item) : null);
    const draftKey = JSON.stringify([uploadGeneration, payload, portions]);
    lastMealEstimate = mealLogEstimate(result, draftKey, excludedCount);
    message(noneEaten ? '所列菜品均未食用，无需保存空餐。' : excludedCount
      ? '这是部分记录，未估算食物仍保留在列表中，不能把本结果当成整餐热量。'
      : '已合计列表中所有确认的份量，未添加的食物不在合计内。');
  } catch (error) { if (currentOperation(operation)) message(error.message, true); }
  finally { finishOperation(operation); }
});
async function saveCurrentMeal(mode) {
  const current = mode === 'single' ? lastSingleEstimate : lastMealEstimate;
  if (busy || !current || savingMealModes.has(mode)) return;
  const {draftKey, weighedHistoryKeys, ...estimate} = current;
  const now = new Date();
  let timing;
  try { timing = recordingTime.read(now); }
  catch (error) { message(error.message, true); return; }
  const timingKey = recordingTime.signature();
  const historyCutoff = $('mealTimeMode').value === 'custom' ? Date.parse(timing.at) : undefined;
  const id = crypto.randomUUID();
  const record = {id, ...timing, ...estimate};
  const savingRevision = revision;
  const button = mode === 'single' ? $('saveSingleMeal') : $('saveMeal');
  if (button.disabled) return;
  savingMealModes.add(mode);
  button.disabled = true;
  let rejection = '';
  let retentionNotice = '';
  try {
    await changeMealLog(entries => {
      const latest = mode === 'single' ? lastSingleEstimate : lastMealEstimate;
      if (weighedHistoryKeys.some(({id, key}) => !window.weighedHistory.contains(entries, id, key,
        row => matchesWeighedNutrition(id, row), historyCutoff))) {
        rejection = '引用的实称记录已删除或修改，本餐未保存。请重新核对份量。';
        return;
      }
      if (latest !== current || revision !== savingRevision) {
        rejection = '当前菜品或份量已变更，本餐未保存。请重新估算。';
        return;
      }
      if (recordingTime.signature() !== timingKey) {
        rejection = '记录时间或餐别已变更，请确认后重新保存。';
        return;
      }
      const retained = recentMeals([...entries, record]);
      if (!retained.includes(record)) {
        rejection = '本机已保留 200 餐，这餐早于最早一条。可以先删除一条旧记录，再保存本餐。';
        return;
      }
      if (retained.length === entries.length) {
        const kept = new Set(retained);
        const dropped = entries.find(entry => !kept.has(entry));
        retentionNotice = '已保留实际进餐时间最近的 200 餐，最早的 ' + window.mealTiming.recordedMinute(dropped).replace('T', ' ') + ' 已移出记录。';
      }
      return retained;
    });
  } catch { message('浏览器无法写入本机存储，本餐未保存；请检查隐私或存储设置。', true); return; }
  finally { savingMealModes.delete(mode); refreshControls(); }
  if (rejection) { message(rejection, true); return; }
  const saved = savedMealDrafts.get(mode);
  const occurrences = saved?.key === draftKey ? saved.occurrences : [];
  savedMealDrafts.set(mode, {key:draftKey, revision:savingRevision, justSaved:current,
    occurrences:[...occurrences, {id, minute:window.mealTiming.recordedMinute(record), type:record.meal_type || ''}]});
  mealLogDate = record.date; $('mealLog').open = true;
  if (recordingTime.signature() === timingKey) recordingTime.reset();
  refreshControls();
  renderMealLog();
  const day = record.date === localDateKey(new Date()) ? '今日' : record.date;
  mealLogStatus(`已保存到${day}饮食记录。` + retentionNotice);
  message(`已保存到本机${day}记录。` + retentionNotice);
}
$('saveMeal').addEventListener('click', () => saveCurrentMeal('multi'));
$('saveSingleMeal').addEventListener('click', () => saveCurrentMeal('single'));
$('mealLogDate').addEventListener('change', event => {
  closeMealLogEdit();
  mealLogDate = event.target.value;
  mealLogStatus('');
  renderMealLog();
});
$('mealLog').addEventListener('toggle', () => {
  if ($('mealLog').open) renderMealLog();
  else { closeMealLogEdit(); mealLogStatus(''); }
});
$('mealLogEditItem').addEventListener('change', () => {
  if (mealLogEdit) $('mealLogEditGrams').value = mealLogEdit.entry.items[Number($('mealLogEditItem').value)].grams;
});
$('mealLogEditCancel').addEventListener('click', () => { closeMealLogEdit(); mealLogStatus('已取消修改。'); });
$('mealLogEdit').addEventListener('submit', saveMealLogEdit);
window.addEventListener('storage', event => {
  if (event.key === MEAL_LOG_KEY || event.key === null) {
    window.weighedHistory?.refresh(readMealLog());
    renderMealLog();
  }
  if (event.key === RECIPE_BOOK_KEY || event.key === null) refreshRecipePanels();
  if (event.key === LEFTOVER_DRAFT_KEY || event.key === null) refreshLeftoverDraft();
});
$('mealLogList').addEventListener('click', async event => {
  const button = event.target.closest('.meal-log-delete, .meal-log-reuse, .meal-log-edit, .meal-log-retime');
  if (!button || busy) return;
  const entries = readMealLog();
  const selected = entries.find(entry => entry.id === button.dataset.id);
  if (!selected) { renderMealLog(); return; }
  if (button.matches('.meal-log-retime')) { closeMealLogEdit(); logTimeEditor.start(selected); return; }
  if (button.matches('.meal-log-edit')) { startMealLogEdit(selected); return; }
  if (button.matches('.meal-log-reuse')) {
    if (info) reuseMeal(selected, button.dataset.portions === 'true');
    return;
  }
  try { await changeMealLog(latest => latest.filter(entry => entry.id !== selected.id)); }
  catch { mealLogStatus('浏览器无法更新本机存储，记录未删除。', true); return; }
  renderMealLog(); mealLogStatus('已删除这餐记录。');
});
$('exportMealLog').addEventListener('click', () => {
  const entries = readMealLog();
  if (!entries.length) { mealLogStatus('还没有可导出的记录。', true); return; }
  const blob = new Blob([JSON.stringify(window.mealLogBackup.payload(entries), null, 2)], {type:'application/json'});
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = 'foodcal-meals-' + localDateKey(new Date()) + '.json';
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 0);
  mealLogStatus(`已导出 ${entries.length} 餐到备份文件。`);
});
$('importMealLog').addEventListener('click', () => $('mealLogBackupFile').click());
$('mealLogBackupFile').addEventListener('change', async event => {
  const file = event.target.files?.[0];
  event.target.value = '';
  if (!file) return;
  if (file.size > window.mealLogBackup.MAX_FILE_BYTES) {
    mealLogStatus('备份文件超过 2 MB，无法导入。', true); return;
  }
  let parsed;
  try { parsed = window.mealLogBackup.parse(await file.text()); }
  catch { mealLogStatus('备份文件无法读取。', true); return; }
  if (parsed.error) { mealLogStatus(parsed.error, true); return; }
  const preview = window.mealLogBackup.merge(readMealLog(), parsed.entries);
  if (!preview.added.length) {
    mealLogStatus(preview.overflow
      ? `本机已保存 ${window.mealLogBackup.MAX_ENTRIES} 餐，达到上限；请先清理旧记录再导入。`
      : preview.duplicates
        ? `备份中的 ${preview.duplicates} 餐都已在本机记录中，无需重复导入。`
        : '备份中没有可新增的记录。');
    return;
  }
  pendingMealLogImport = parsed.entries;
  $('mealLogImportSummary').textContent = `备份含 ${parsed.entries.length} 餐，可新增 ${preview.added.length} 餐`
    + (preview.duplicates ? `，跳过 ${preview.duplicates} 餐本机已有的记录` : '')
    + (preview.overflow ? `，另有 ${preview.overflow} 餐超出 200 餐上限` : '') + '。';
  $('mealLogImportPreview').hidden = false;
  mealLogStatus('请确认导入内容。');
});
$('mealLogImportCancel').addEventListener('click', () => {
  pendingMealLogImport = null;
  $('mealLogImportPreview').hidden = true;
  mealLogStatus('已取消导入。');
});
$('mealLogImportConfirm').addEventListener('click', async () => {
  if (!pendingMealLogImport || busy) return;
  let outcome;
  try {
    await changeMealLog(latest => {
      outcome = window.mealLogBackup.merge(latest, pendingMealLogImport);
      return outcome.entries;
    });
  } catch { mealLogStatus('浏览器无法写入本机存储，记录未导入。', true); return; }
  pendingMealLogImport = null;
  $('mealLogImportPreview').hidden = true;
  renderMealLog();
  mealLogStatus(`已导入 ${outcome.added.length} 餐`
    + (outcome.duplicates ? `，跳过 ${outcome.duplicates} 餐本机已有的记录` : '')
    + (outcome.overflow ? `，另有 ${outcome.overflow} 餐超出 200 餐上限未导入` : '') + '。');
});
$('clearMealLog').addEventListener('click', async () => {
  const today = localDateKey(new Date());
  const entries = readMealLog();
  if (busy || mealLogDate || !entries.some(entry => entry.date === today)) return;
  if (!window.confirm('清除今天保存的全部饮食记录？此操作不能撤销。')) return;
  const ids = new Set(entries.filter(entry => entry.date === today).map(entry => entry.id));
  try { await changeMealLog(latest => latest.filter(entry => !ids.has(entry.id))); }
  catch { mealLogStatus('浏览器无法更新本机存储，记录未清除。', true); return; }
  renderMealLog(); mealLogStatus('已清除今日饮食记录。');
});
function resetAnnotationForm() {
  for (const id of ['annotationDataset', 'annotationReference', 'annotationGroup', 'annotationPermission', 'annotationNotes', 'weighedParticipant']) $(id).value = '';
  $('annotationSplit').value = 'unassigned'; $('annotationDomain').value = 'other';
  $('annotationComplete').checked = false; $('annotationStatus').textContent = ''; $('annotationFile').value = '';
}
for (const id of ['annotationDataset', 'annotationReference', 'annotationGroup', 'annotationPermission', 'annotationSplit', 'annotationDomain', 'annotationReviewer', 'annotationNotes', 'weighedParticipant']) {
  $(id).addEventListener('input', () => {
    if (id !== 'weighedParticipant') $('annotationComplete').checked = false;
    $('weighedPhotoAttested').checked = false;
    $('weighedPhotoStatus').textContent = '';
  });
}
async function annotationImageIdentity(selectedFile) {
  const hash = await crypto.subtle.digest('SHA-256', await selectedFile.arrayBuffer());
  const sha256 = [...new Uint8Array(hash)].map(byte => byte.toString(16).padStart(2, '0')).join('');
  return {sha256, filename:selectedFile.name, width:$('preview').naturalWidth, height:$('preview').naturalHeight};
}
function annotationSource() {
  return {dataset:$('annotationDataset').value, reference:$('annotationReference').value,
    group_id:$('annotationGroup').value, permission:$('annotationPermission').value,
    split:$('annotationSplit').value, domain:$('annotationDomain').value};
}
function downloadPhotoRecord(data, prefix) {
  const url = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2) + '\n'], {type:'application/json'}));
  const link = document.createElement('a');
  link.href = url; link.download = `${prefix}-${data.image.sha256.slice(0, 12)}.json`;
  document.body.append(link); link.click(); link.remove(); setTimeout(() => URL.revokeObjectURL(url), 1000);
}
async function annotationDocument(selectedFile) {
  const image = await annotationImageIdentity(selectedFile);
  const complete = $('annotationComplete').checked;
  const open = profile() === 'open_food' || items.some(item => item.className.startsWith('open_food_'));
  const diaryFood = item => packageLabels.has(item.className) || recipeId(item.className) || item.className.startsWith('ingredient_');
  const annotatedClass = item => diaryFood(item) ? null : usdaEntry(item.className)?.base_class_name || item.className || null;
  if (complete && items.some(item => diaryFood(item) && regionsOf(item).some(region => !region.ignore))) {
    throw Error('营养条目未对应分类类别。导出完整分类标注时，请为对应区域选择分类类别，或明确勾选忽略并填写原因。');
  }
  const chinese = profile() === 'chinese' || items.some(item => info?.chinese_classes?.some(food => food.id === item.className) || legacyChineseEntry(item.className));
  return {schema_version: 1, catalog_version: open ? 'open_food_v1' : chinese ? 'chinese_food_v1' : 'food101_10_v1',
    ...(open ? {open_food_catalog: structuredClone(openFoodCatalog)} : {}),
    image, source: annotationSource(),
    review: {complete, reviewer: $('annotationReviewer').value, reviewed_at: complete ? new Date().toISOString() : null},
    regions: items.flatMap(item => regionsOf(item).map(region => ({id: region.id, polygon: region.polygon,
      current_origin: region.origin, mass_estimate: instanceMass(region.massEstimate),
      class_name: region.ignore ? null : annotatedClass(item), portion_id: item.id,
      occlusion: region.occlusion || 'unknown', reviewed: Boolean(region.reviewed), ignore: Boolean(region.ignore),
      ignore_reason: region.ignoreReason || '', original: region.original || {origin: region.origin, polygon: region.polygon,
        detected_class: region.detectedClass || null, predictions: region.rechecked ? [] : region.predictions || []},
      ...(open && region.rechecked ? {crop_review: {polygon: region.polygon,
        predictions: region.predictions, uncertain_names: region.uncertainNames}} : {})}))),
    portions: items.filter(item => !diaryFood(item) || regionsOf(item).length).map(item => {
      const photoEstimated = photoWeightMethods.has(item.portionMethod);
      return {id: item.id, class_name: annotatedClass(item), region_ids: regionsOf(item).map(region => region.id),
        grams: !photoEstimated && item.grams.trim() ? Number(item.grams) : null,
        nutrition_confirmed: Boolean(!photoEstimated && item.confirmed && !diaryFood(item) && !usdaEntry(item.className)),
        status: diaryFood(item) ? 'excluded' : item.status || 'included',
        reason: diaryFood(item) ? '自录营养条目不属于图像分类范围' : item.reason || ''};
    }),
    model_metadata: lastDetectionMetadata || {}, notes: $('annotationNotes').value};
}
$('exportAnnotation').addEventListener('click', async () => {
  if (busy || !file || !imageReady || draft.length || editingId) return;
  const selectedFile = file, operation = beginOperation('正在校验本地纠错记录…');
  try {
    const annotation = await annotationDocument(selectedFile);
    const result = await post('/api/annotations/validate', {image: await encodedImage(selectedFile), annotation}, operation);
    if (!currentOperation(operation)) return;
    const data = result.annotation;
    downloadPhotoRecord(data, 'food-review');
    const boundImage = $('downloadResizedPhoto').hidden ? '对应原图' : '识别所用的缩小图';
    $('annotationStatus').textContent = data.review.complete ? `已校验并导出已审核记录。请保留${boundImage}，评估前还需检查数据划分。`
      : `已校验并导出草稿。请保留${boundImage}，完成全图审核后再用于训练或评估。`;
    message('纠错记录已在本机校验并下载，原图未上传到外部服务。');
  } catch (error) { if (currentOperation(operation)) { $('annotationStatus').textContent = error.message; message(error.message, true); } }
  finally { finishOperation(operation); }
});
function weighedPhotoPortions() {
  return items.flatMap(item => {
    const evidence = weighedPhotoEvidence.get(item), regions = regionsOf(item);
    if (!evidence || evidence.generation !== uploadGeneration || evidence.className !== item.className
        || evidence.method !== item.portionMethod || evidence.grams !== Number(item.grams)
        || evidence.regions !== measuredRegionSignature(item) || item.status !== 'included' || !item.confirmed
        || !nutritionReady(item.className) || packageLabels.has(item.className) || recipeId(item.className)
        || regions.some(region => !region.reviewed || region.ignore)) return [];
    return [{id:item.id, class_name:item.className, name:foodName(item.className), grams:evidence.grams,
      regions:regions.map(({id, polygon, occlusion}) => ({id, polygon, occlusion:occlusion || 'unknown'})),
      measurement:evidence.measurement}];
  });
}
$('exportWeighedPhoto').addEventListener('click', async () => {
  if ($('exportWeighedPhoto').disabled) return;
  const status = $('weighedPhotoStatus');
  const portions = weighedPhotoPortions();
  if (!portions.length) {
    status.textContent = '至少需要一道已审核区域、已确认份量的菜，并保留本图的电子秤去皮或逐道称重读数。';
    return;
  }
  if (!$('weighedPhotoAttested').checked) {
    status.textContent = '请确认秤读数对应当前照片中各菜品的可食总量。';
    return;
  }
  const selectedFile = file;
  const source = {...annotationSource(), participant_id:$('weighedParticipant').value};
  if ([source.dataset, source.reference, source.group_id, source.permission].some(value => !value.trim())) {
    status.textContent = '请填写数据集、图片来源、同餐次分组和使用许可。';
    return;
  }
  const operation = beginOperation('正在校验实称样本与当前照片…');
  try {
    const record = {schema_version:1, kind:'foodcal_weighed_photo', image:await annotationImageIdentity(selectedFile),
      source, attested:true, portions};
    const result = await post('/api/weighed-photo/validate', {image:await encodedImage(selectedFile), record}, operation);
    if (!currentOperation(operation)) return;
    downloadPhotoRecord(result.record, 'food-weighed');
    const boundImage = $('downloadResizedPhoto').hidden ? '对应原图' : '识别所用的缩小图';
    status.textContent = `已导出 ${result.record.portions.length} 道实称菜品。请保留${boundImage}。`;
    message('逐菜实称样本已在本机校验并下载。');
  } catch (error) {
    if (currentOperation(operation)) { status.textContent = error.message; message(error.message, true); }
  } finally { finishOperation(operation); }
});
$('annotationFile').addEventListener('change', async event => {
  const recordFile = event.target.files[0];
  if (!recordFile || busy || !file || !imageReady) return;
  const selectedFile = file, operation = beginOperation('正在核对导入记录与当前图片…');
  try {
    if (recordFile.size > 1000000) throw Error('标注JSON不能超过1MB');
    const annotation = JSON.parse(await recordFile.text());
    const result = await post('/api/annotations/validate', {image: await encodedImage(selectedFile), annotation}, operation);
    if (!currentOperation(operation)) return;
    const doc = result.annotation;
    const nextCatalog = doc.catalog_version === 'open_food_v1' ? mergedOpenCatalog(doc.open_food_catalog, true) : [];
    const names = new Map(nextCatalog.map(food => [food.id, food.name]));
    if (doc.regions.length > MAX_ITEMS || doc.portions.length > MAX_ITEMS) {
      throw Error('该离线标注超过网页12个区域/份量的编辑上限，不能完整载入；请使用离线评估工具，当前列表已保留。');
    }
    const replacement = doc.portions.map(portion => {
      const regions = doc.regions.filter(region => region.portion_id === portion.id).map(region => {
        const polygon = JSON.stringify(region.polygon);
        const sameGeometry = polygon === JSON.stringify(region.original?.polygon);
        const automatic = region.current_origin !== 'manual' && sameGeometry && Boolean(region.original?.detected_class);
        const manualOriginal = region.original?.origin === 'manual'
          && (sameGeometry || !region.original.polygon);
        const crop = region.crop_review;
        const suggestions = doc.catalog_version === 'open_food_v1' && crop && polygon === JSON.stringify(crop.polygon)
          ? openRegionSuggestions(crop, names) : {predictions: (automatic || manualOriginal) ? region.original?.predictions || [] : []};
        return {id: region.id,
        polygon: region.polygon, origin: automatic ? 'automatic' : 'manual',
        detectedClass: automatic ? region.original.detected_class : '', detectedName: automatic ? region.original.detected_name || '' : '',
        needsReview: automatic && Boolean(region.original.needs_review), reviewReason: automatic ? region.original.review_reason || '' : '', ...suggestions,
        massEstimate: automatic && region.original?.detected_class === portion.class_name ? instanceMass(region.mass_estimate) : null,
        original: manualOriginal && !region.original.polygon ? {...region.original, polygon: region.polygon} : region.original || {},
        occlusion: region.occlusion, reviewed: region.reviewed,
        ignore: region.ignore, ignoreReason: region.ignore_reason || ''}; });
      return {...makeItem(portion.id, regions, portion.class_name || ''), grams: portion.grams == null || notEaten(portion) ? '' : String(portion.grams),
        status: portion.status, reason: portion.reason || '', classReviewed: Boolean(portion.class_name), confirmed: false};
    });
    openFoodCatalog = nextCatalog;
    $('recognitionProfile').value = doc.catalog_version === 'open_food_v1' ? 'open_food' : doc.catalog_version === 'chinese_food_v1' ? 'chinese' : 'food101';
    updateModeDescription(); window.foodExamples.update(); populateSingleClasses(); refreshModelStatus();
    items = replacement; draft = []; editingId = null; selectedGroups.clear(); serverRegionWarnings = [];
    lastDetectionMetadata = doc.model_metadata || null; pendingDetection = false;
    clearSingle(); clearMeal();
    for (const [id, value] of Object.entries({annotationDataset: doc.source.dataset, annotationReference: doc.source.reference,
      annotationGroup: doc.source.group_id, annotationPermission: doc.source.permission, annotationSplit: doc.source.split,
      annotationDomain: doc.source.domain, annotationReviewer: doc.review.reviewer, annotationNotes: doc.notes || ''})) $(id).value = value;
    $('annotationComplete').checked = doc.review.complete;
    $('weighedPhotoAttested').checked = false;
    $('weighedPhotoStatus').textContent = '';
    $('annotationStatus').textContent = '已核验同一原图并恢复记录。热量确认及旧合计已清除，请重新核对份量后计算。';
    renderItems(); drawRegions(); message('导入成功；当前图片的人工记录已恢复，营养计算需要重新确认。');
  } catch (error) { if (currentOperation(operation)) { $('annotationStatus').textContent = '导入未完成，当前列表保留。' + error.message; message(error.message, true); } }
  finally { finishOperation(operation); $('annotationFile').value = ''; }
});

async function maybeEstimateMass() {
  if (mixedMode || !pendingMass || busy || !file || !imageReady || !info) return;
  if (profile() === 'chinese' && info.chinese_plate_model?.ready) {
    pendingMass = false;
    await analyzeChinesePlate();
    return;
  }
  if (!info.mass_model?.ready) return;
  pendingMass = false;
  await estimateMass();
}
async function estimateMass(method = 'default') {
  const useDpf = method === 'dpf';
  if (busy || !file || !imageReady || !(useDpf ? info?.dpf_mass_model?.available : massReady())) return;
  pendingMass = false;
  const selectedFile = file, operation = beginOperation('正在估计整餐总重…');
  $('massStatus').textContent = '正在本机估计整张照片中食物的总重…';
  $('massResult').textContent = $('massNote').textContent = '';
  try {
    const payload = {image: await encodedImage(selectedFile)};
    if (useDpf) payload.model = 'dpf';
    const result = await post('/api/estimate-mass', payload, operation);
    if (!currentOperation(operation)) return;
    if (result.target_scope !== 'meal_total' || result.mass_source !== 'model_prediction' || !Number.isFinite(result.grams_estimate)) throw Error('重量模型返回无效结果，未填入菜品份量。');
    $('massResult').textContent = `整餐约 ${result.grams_estimate.toFixed(0)} 克`;
    const validationNote = Number.isFinite(result.validation_mae_grams) && result.validation_mae_grams >= 0
      ? ` 该模型在验证集上的平均绝对误差为 ${result.validation_mae_grams.toFixed(1)} 克；这是数据集统计，不是当前照片的误差范围。` : '';
    $('massNote').textContent = (result.note || '') + ' 未将总重分配到菜品。' + validationNote;
    $('massStatus').textContent = useDpf ? 'DPF-Nutrition · 整餐可食重量' : '已完成整餐总重估计。';
    message('整餐总重估计已完成；菜品份量仍需结合实际核对。');
  } catch (error) {
    if (currentOperation(operation)) { $('massResult').textContent = ''; $('massStatus').textContent = '整餐重量估计未完成：' + error.message; message(error.message, true); }
  } finally { finishOperation(operation); }
}
$('estimateMass').addEventListener('click', () => estimateMass());
$('estimateDpfMass').addEventListener('click', () => estimateMass('dpf'));

function chineseSampleText(id) {
  const ref = info?.chinese_plate_model?.references?.[id];
  if (!ref) return '';
  return `${foodName(id)}的同菜实称样本来自 ${ref.groups} 位采集对象、${ref.n} 张照片，中位数 ${Math.round(ref.median)} 克，第 10 至 90 百分位为 ${Math.round(ref.range[0])}–${Math.round(ref.range[1])} 克。`;
}
function chineseBandText(value) {
  return `约 ${Math.round(value.grams)} 克，经验范围 ${Math.round(value.range[0])}–${Math.round(value.range[1])} 克`;
}
function renderChineseDish() {
  const name = $('chinesePlateDish').value.trim();
  const pick = chineseMenu().find(food => food.name === name);
  const value = pick && chinesePlateResult?.portions?.[pick.id];
  const result = $('chinesePlateDishResult');
  $('chinesePlateSample').textContent = pick ? chineseSampleText(pick.id) : '';
  if (!name) result.textContent = '';
  else if (!pick) result.textContent = '请从中餐菜单选择与照片相符的菜名。';
  else if (value) result.textContent = `${name} · 全盘合计${chineseBandText(value)}。`;
  else if (chinesePlateResult?.located) result.textContent = '这个菜名暂未开放照片估重。';
  else result.textContent = $('chinesePlateSample').textContent ? '' : '该菜暂无足够的同菜实称参考。';
}
function clearChinesePlate() {
  plateAnswer = null;
  clearPlateQuestion();
  $('regionBagStatus').textContent = '';
  $('regionBagSceneNote').hidden = true;
  $('regionBagSuggestions').replaceChildren();
  $('regionBagMissing').hidden = true;
  $('regionBagEvidence').hidden = true;
  $('regionBagEvidence').open = false;
  clearRegionalLookup();
  chinesePlateResult = null;
  $('chinesePlateStatus').textContent = ''; $('chinesePlateTotal').textContent = '';
  $('chinesePlateSuggestions').replaceChildren(); $('chinesePlateDish').value = '';
  renderChineseDish();
  refreshMenuCandidates();
}
function clearRegionalLookup() {
  regionalCandidates = [];
  $('regionalStatus').textContent = '';
  $('regionalCandidates').replaceChildren();
  refreshMenuCandidates();
}
function renderRegionalLookup() {
  $('regionalCandidates').replaceChildren(...regionalCandidates.map(dish => {
    const row = element('li');
    row.append(element('span','regional-name',dish.name));
    for (const entry of regionalReferences(dish)) {
      const text = multi() ? '新增一项并核对' : '核对';
      const button = element('button','secondary regional-review',text + '「' + entry.name + '」');
      button.type = 'button';
      button.addEventListener('click', () => {
        if (busy) return;
        let parent = $('singleMenu');
        if (multi()) {
          if ($('addManualItem').disabled) { message('当前列表已满，请先核对已有菜品。',true); return; }
          $('addManualItem').click();
          parent = $('mealItems').lastElementChild;
        }
        const details = parent.querySelector('.chinese-menu-search');
        const field = details.querySelector('.menu-query');
        details.open = true;
        field.value = entry.name;
        field.dispatchEvent(new Event('input'));
        field.focus();
      });
      row.append(document.createTextNode(' '),button);
    }
    return row;
  }));
}
$('lookupRegional').addEventListener('click', async () => {
  if ($('lookupRegional').disabled) return;
  const selected = file, operation = beginOperation('正在识别点心与地方菜…');
  clearRegionalLookup();
  $('regionalStatus').textContent = '正在识别照片中的主要菜品…';
  try {
    const result = await post('/api/lookup-regional-dish', {image: await encodedImage(selected)}, operation);
    if (!currentOperation(operation)) return;
    if (result.target_scope !== 'dominant_regional_dish' || !Array.isArray(result.candidates)
        || result.candidates.some(dish => typeof dish.name !== 'string' || !Array.isArray(dish.aliases))) {
      throw Error('地方菜候选格式有误，请重试。');
    }
    regionalCandidates = result.candidates;
    renderRegionalLookup();
    $('regionalStatus').textContent = regionalCandidates.length
      ? '请核对照片中主要菜品的候选名称。' : '这张照片没有足够明确的地方菜候选，可手动查找菜名。';
    refreshMenuCandidates();
    message($('regionalStatus').textContent);
  } catch (error) {
    if (currentOperation(operation)) { $('regionalStatus').textContent = error.message; message(error.message, true); }
  } finally {
    if (operation.controller.signal.aborted && !activeOperation && file === selected
        && uploadGeneration === operation.generation && profile() === operation.profile) clearRegionalLookup();
    finishOperation(operation);
  }
});
function refreshMenuCandidates() {
  document.querySelectorAll('.chinese-menu-search[open]').forEach(details => details.dispatchEvent(new Event('platecandidates')));
}
function renderChineseValidation() {
  const study = info?.chinese_plate_model;
  if (!study?.held_out?.photos) return;
  const v = study.validation, sample = study.held_out;
  const parts = [`独立留出 ${sample.participants} 位采集对象，${sample.photos} 张照片中有 ${sample.located} 张定位到单盘。`];
  if (v.total) parts.push(`整盘重量平均绝对误差 ${v.total.mae.toFixed(1)} 克，经验范围覆盖 ${(100*v.total.band).toFixed(0)}% 的实称结果。`);
  if (v.portion) parts.push(`${v.portion.menu_count} 种可估菜名合计 ${v.portion.n} 个留出份量，平均绝对误差 ${v.portion.mae.toFixed(1)} 克，范围覆盖 ${(100*v.portion.band).toFixed(0)}%。`);
  if (v.presence) parts.push(`前三个候选找回 ${(100*v.presence.recall3).toFixed(1)}% 的在盘菜名。`);
  const external = study.external_validation;
  if (external?.located) parts.push(`在另一组不同餐具与相机的 ${external.photos} 张照片中，${external.located} 张定位到单盘，平均绝对误差为 ${external.mae.toFixed(1)} 克，原经验范围覆盖其中 ${(100*external.band_coverage).toFixed(1)}%。`);
  const official = external?.official_fpb_sample;
  if (official) parts.push(`另一组实称重量中位数 ${Math.round(official.median_actual)} 克的照片中，${official.photos} 张有 ${official.located} 张定位到单盘，平均绝对误差为 ${official.mae.toFixed(1)} 克。`);
  $('chinesePlateValidation').textContent = parts.join(' ');
}
$('chinesePlateDish').addEventListener('input', renderChineseDish);
function refreshPlateCandidateButtons() {
  for (const button of document.querySelectorAll('.plate-add')) {
    const added = items.some(item => item.className === button.dataset.food);
    button.disabled = added;
    button.textContent = added ? '已加入' : '加入这一餐';
  }
}
function addPlateCandidate(candidate, retrieved = null) {
  if (busy || !imageReady || !file) return message('请先上传图片并等待识别完成。', true);
  if (items.length >= MAX_ITEMS) return message('这一餐最多记录 12 项，请先移除或合并已有项目。', true);
  const existing = items.find(item => item.className === candidate.id);
  if (existing) {
    $('mealItems').querySelector(`[data-id="${CSS.escape(existing.id)}"]`)?.scrollIntoView({block: 'center', behavior: 'smooth'});
    return message('这道菜已经加入，请直接核对克数；如果盘中有两份，可再手动添加一项。');
  }
  const ref = info?.chinese_plate_model?.references?.[candidate.id];
  const item = makeItem(newItemId(), [], candidate.id);
  item.grams = retrieved ? String(retrieved.estimated_g) : ref ? String(Math.round(ref.median)) : '';
  if (item.grams) {
    item.servingFood = candidate.id;
    item.portionMethod = retrieved ? 'retrieved_portion' : 'dish_median';
  }
  item.classReviewed = true;
  items.push(item);
  if (!multi()) {
    $('mode').value = 'multi';
    $('mode').dispatchEvent(new Event('change'));
  } else {
    changed();
  }
  renderItems(); drawRegions();
  const row = $('mealItems').querySelector(`[data-id="${CSS.escape(item.id)}"]`);
  row?.scrollIntoView({block: 'center', behavior: 'smooth'});
  row?.querySelector('.item-grams')?.focus({preventScroll: true});
  if (retrieved) return message(`已加入「${candidate.name}」，参考份量 ${item.grams} 克。请对照实际食用量后勾选确认。`);
  message(ref
    ? `已加入「${candidate.name}」，克数预填同菜实称中位数 ${Math.round(ref.median)} 克；这不是本盘称重，请按实际份量修改并勾选确认。`
    : `已加入「${candidate.name}」，请填写实际份量并勾选确认。`);
}
function plateCandidateRow(row) {
  const food = menuEntry(row.class_name);
  if (!food || food.name !== row.name || !Number.isFinite(row.estimated_g)) throw Error('候选与本地营养菜单不一致。');
  const entry = element('div', 'plate-candidate');
  const bounds = row.reference_range_g;
  const range = row.reference_people === 9 && Array.isArray(bounds) && bounds.length === 2
    ? `，九份实称范围 ${gramReading.format(bounds[0])}–${gramReading.format(bounds[1])} 克` : '';
  entry.append(element('strong', '', food.name), element('span', 'muted',
    `参考 ${gramReading.format(row.estimated_g)} 克 · ${row.reference_people} 位参与者的同菜实称中位数${range}`));
  const button = element('button','secondary plate-add','加入这一餐');
  button.type = 'button';
  button.dataset.food = food.id;
  button.addEventListener('click', () => addPlateCandidate(food, row));
  entry.append(button);
  return entry;
}
function clearPlateQuestion() {
  plateQuestion = null;
  $('regionBagReview').hidden = true;
  $('regionBagAsk').hidden = false;
  $('regionBagPrompt').hidden = true;
  $('regionBagQuestion').textContent = '';
  $('regionBagAnswer').replaceChildren();
}
function showPlateAnswer(answer, moveFocus) {
  $('regionBagAsk').hidden = true;
  $('regionBagPrompt').hidden = true;
  const box = $('regionBagAnswer');
  if (answer === 'yes') {
    box.replaceChildren(element('p','muted','已确认盘中有这道菜。可以加入这一餐，再核对实际食用克数。'), plateCandidateRow(plateQuestion));
    refreshPlateCandidateButtons();
  } else {
    box.textContent = answer === 'no' ? '已排除这道菜。' : '已跳过这次核查。';
  }
  if (moveFocus) box.focus();
}
function preparePlateQuestion(row) {
  if (!row) return;
  const food = menuEntry(row.class_name);
  if (food?.name !== row.name || row.reference_people !== 9) throw Error('待核查菜品与本地营养菜单不一致。');
  plateQuestion = row;
  $('regionBagReview').hidden = false;
  if (plateAnswer?.food === row.class_name) showPlateAnswer(plateAnswer.answer, false);
}
$('regionBagAsk').addEventListener('click', () => {
  if (busy || !plateQuestion) return;
  $('regionBagAsk').hidden = true;
  $('regionBagQuestion').textContent = `盘中还有「${plateQuestion.name}」吗？`;
  $('regionBagPrompt').hidden = false;
  $('regionBagYes').focus();
});
for (const [id,answer] of [['regionBagYes','yes'],['regionBagNo','no'],['regionBagSkip','skip']]) {
  $(id).addEventListener('click', () => {
    if (busy || !plateQuestion || $('regionBagPrompt').hidden) return;
    plateAnswer = {food:plateQuestion.class_name, answer};
    showPlateAnswer(answer, true);
  });
}
$('previewPlateDishes').addEventListener('click', async () => {
  if ($('previewPlateDishes').disabled) return;
  const selected = file, operation = beginOperation('正在本机查找菜名和份量参考…');
  const status = $('regionBagStatus'), list = $('regionBagSuggestions');
  list.replaceChildren();
  clearPlateQuestion();
  $('regionBagSceneNote').hidden = true;
  $('regionBagMissing').hidden = true;
  $('regionBagEvidence').hidden = true;
  status.textContent = '正在定位餐盘并检索同菜实称记录…';
  try {
    const request = {image:await encodedImage(selected)};
    if (info.region_bag_preview?.presence_review) request.include_review = true;
    if (info.open_food_recognizer?.ready) request.include_scene = true;
    const result = await post('/api/preview-plate-dishes', request, operation);
    if (!currentOperation(operation)) return;
    for (const row of result.candidates) list.append(plateCandidateRow(row));
    $('regionBagSceneNote').hidden = result.possible_drink_only !== true;
    preparePlateQuestion(result.presence_question);
    refreshPlateCandidateButtons();
    status.textContent = result.candidates.length
      ? `列出 ${result.candidates.length} 道候选。请对照原图逐道选用，其他菜可以手动补上。`
      : result.located ? '已定位餐盘，未找到达到模型阈值的菜名。请手动填写实际菜品。' : '未能定位餐盘。可换一张照片或手动填写实际菜品。';
    $('regionBagMissing').hidden = false;
    $('regionBagEvidence').hidden = false;
    message(status.textContent);
  } catch (error) {
    if (currentOperation(operation)) {
      clearPlateQuestion();
      $('regionBagSceneNote').hidden = true;
      list.replaceChildren(); status.textContent = error.message; $('regionBagMissing').hidden = false;
      message(error.message, true);
    }
  } finally {
    if (operation.controller.signal.aborted && !activeOperation && file === selected
        && uploadGeneration === operation.generation && profile() === operation.profile) {
      status.textContent = '本次逐菜预览已取消。'; $('regionBagMissing').hidden = false;
    }
    finishOperation(operation);
  }
});
function addWithMenuSearch(category) {
  if (busy || $('addManualItem').disabled) return;
  $('addManualItem').click();
  if (!multi()) {
    $('mode').value = 'multi';
    $('mode').dispatchEvent(new Event('change'));
  }
  const search = $('mealItems').lastElementChild?.querySelector('.chinese-menu-search');
  if (!search) return;
  search.open = true;
  if (category) {
    const select = search.querySelector('.menu-category');
    select.value = category;
    select.dispatchEvent(new Event('change'));
  }
  search.querySelector('.menu-query').focus();
}
$('regionBagMissing').addEventListener('click', () => addWithMenuSearch());
$('regionBagAddDrink').addEventListener('click', () => addWithMenuSearch('饮品'));
async function analyzeChinesePlate() {
  if (busy || !imageReady || !file || !info?.chinese_plate_model?.ready) return;
  const selected = file, operation = beginOperation('正在分析中餐单盘…');
  chinesePlateResult = null; $('chinesePlateTotal').textContent = ''; $('chinesePlateSuggestions').replaceChildren();
  renderChineseDish(); refreshMenuCandidates();
  $('chinesePlateStatus').textContent = '正在定位餐具并分析盘中食物…';
  try {
    const result = await post('/api/estimate-chinese-plate', {image:await encodedImage(selected)}, operation);
    if (!currentOperation(operation)) return;
    if (result.target_scope !== 'single_chinese_plate') throw Error('返回结果的份量范围无效。');
    chinesePlateResult = result;
    $('chinesePlateStatus').textContent = result.located ? '已定位一只餐盘或碗。' : '未能定位单一餐盘或碗。请上传只含一盘食物的清晰照片，或直接输入实称克数。';
    if (result.total) {
      $('chinesePlateTotal').textContent = '整盘食物' + chineseBandText(result.total) + '（同类采集条件）';
      const external = info.chinese_plate_model.external_validation;
      if (external?.official_fpb_sample) $('chinesePlateStatus').textContent += ' 在不同餐具和相机的两组实测中，平均误差可达数百克。';
      else if (external?.located) $('chinesePlateStatus').textContent += ` 换用其他餐具和相机的实测平均误差约 ${Math.round(external.mae)} 克。`;
    }
    if (result.suggestions.length) {
      $('chinesePlateSuggestions').append(element('p', 'muted plate-candidate-intro',
        '盘中可能有（最多5个候选，按整盘可能性排序，不是概率；请逐项核对。加入后按同菜实称中位数预填，不是本盘称重；都不对时请在下方菜品搜索中手动添加）'));
      for (const id of result.suggestions) {
        const candidate = chineseMenu().find(food => food.id === id);
        if (!candidate) continue;
        const ref = info?.chinese_plate_model?.references?.[id];
        const row = element('div', 'plate-candidate');
        row.append(element('strong', '', candidate.name));
        row.append(element('span', 'muted', ref
          ? `同菜中位数 ${Math.round(ref.median)} 克（${Math.round(ref.range[0])}–${Math.round(ref.range[1])}）`
          : '暂无同菜份量参考，加入后请填写克数'));
        const button = element('button', 'secondary plate-add', '加入这一餐');
        button.type = 'button';
        button.dataset.food = id;
        if (items.some(item => item.className === id)) { button.disabled = true; button.textContent = '已加入'; }
        button.addEventListener('click', () => addPlateCandidate(candidate));
        row.append(button);
        $('chinesePlateSuggestions').append(row);
      }
    }
    renderChineseDish(); refreshMenuCandidates(); message('单盘分析完成，可在“菜品与份量”中核对。');
  } catch (error) {
    if (currentOperation(operation)) { $('chinesePlateStatus').textContent = error.message; message(error.message,true); }
  } finally {
    if (operation.controller.signal.aborted && !activeOperation && !chinesePlateResult && file === selected && profile() === operation.profile)
      $('chinesePlateStatus').textContent = '本次中餐单盘分析已取消。';
    finishOperation(operation);
  }
}
$('analyzeChinesePlate').addEventListener('click', analyzeChinesePlate);
function refreshComponentMassControls() {
  const working = componentOperation !== null;
  $('componentMassCard').setAttribute('aria-busy', String(working));
  $('estimateComponents').disabled = working || !file || !imageReady || !componentsReady();
  $('estimateComponents').textContent = working ? '正在生成研究预估…'
    : componentPhase === 'complete' || componentPhase === 'error' ? '重新查看研究预估' : '查看研究预估';
  $('cancelComponents').hidden = !working;
}
function refreshComponentMassStatus() {
  if (componentPhase !== 'idle') return;
  const model = info?.component_mass_model;
  const modelError = typeof model?.error === 'string' ? model.error : '';
  $('componentMassStatus').textContent = profile() !== 'food101'
    ? '中餐自动食物组估重尚未通过验证，可手动查看研究预估。'
    : model?.message || (model?.ready
    ? '研究模型已就绪，上传图片后会生成整图食物组重量研究预估。'
    : modelError ? '食物组重量模型未就绪：' + modelError
      : '食物组重量模型尚未准备；菜品识别与手动份量填写可继续使用。');
  $('componentMassStatus').className = modelError ? 'error' : 'muted';
  refreshComponentMassControls();
}
function clearComponentMass() {
  componentPhase = 'idle';
  $('componentMassResult').textContent = '';
  $('componentMassRows').replaceChildren();
  $('componentMassTable').hidden = true;
  $('componentMassResidual').textContent = '';
  $('componentMassNote').textContent = '小份额食物组可能不单列，会合并在剩余估计重量中。重量占比指该组占本分析估计总重的比例，不是识别概率。';
}
function currentComponentEstimate(operation) {
  return componentOperation === operation && operation.generation === uploadGeneration
    && operation.file === file && imageReady && !operation.controller.signal.aborted;
}
function cancelComponentEstimate(reason = '', operation = componentOperation) {
  if (!operation || componentOperation !== operation) return;
  operation.controller.abort(); clearTimeout(operation.timer);
  componentOperation = null; pendingComponents = false;
  if (reason) {
    componentPhase = 'error';
    $('componentMassStatus').textContent = reason;
    $('componentMassStatus').className = 'muted';
  }
  refreshComponentMassControls();
}
function maybeEstimateComponents() {
  if (mixedMode) return;
  if (profile() !== 'food101') { pendingComponents = false; return; }
  if (!pendingComponents || componentOperation || !file || !imageReady || !info?.component_mass_model?.ready) return;
  estimateComponents();
}
async function estimateComponents() {
  if (componentOperation || !file || !imageReady || !componentsReady()) return;
  pendingComponents = false;
  clearComponentMass();
  const operation = {generation: uploadGeneration, file, controller: new AbortController(), timer: null};
  componentOperation = operation; componentPhase = 'busy';
  operation.timer = setTimeout(() => cancelComponentEstimate('食物组重量分析等待已超过90秒，可以重试；旧响应不会覆盖当前图片。', operation), REQUEST_TIMEOUT_MS);
  $('componentMassStatus').textContent = '正在本机生成整图食物组重量研究预估；结果可能误判食材，不会填入份量。';
  $('componentMassStatus').className = 'muted';
  refreshComponentMassControls();
  try {
    const image = await encodedImage(operation.file);
    if (!currentComponentEstimate(operation)) return;
    const response = await fetch('/api/estimate-components', {method: 'POST', signal: operation.controller.signal,
      headers: {'Content-Type': 'application/json', 'X-Food-Token': info?.token || ''}, body: JSON.stringify({image})});
    const result = await response.json();
    if (!currentComponentEstimate(operation)) return;
    if (!response.ok) throw Error(result.error || '食物组重量分析失败，请稍后重试。');
    const validMass = value => typeof value === 'number' && Number.isFinite(value) && value >= 0;
    if (result.target_scope !== 'ingredient_group_totals' || result.mass_source !== 'model_prediction'
      || !validMass(result.total_grams_estimate) || !validMass(result.residual_grams_estimate)
      || result.residual_grams_estimate > result.total_grams_estimate || !Array.isArray(result.groups)
      || result.groups.some(group => !group || typeof group.id !== 'string' || !group.id
        || typeof group.name_zh !== 'string' || !group.name_zh || !validMass(group.grams_estimate)
        || !Number.isFinite(group.share) || group.share < 0 || group.share > 1)
      || new Set(result.groups.map(group => group.id)).size !== result.groups.length) {
      throw Error('食物组重量模型返回无效结果，未填入任何菜品份量。');
    }
    for (const group of result.groups) {
      const row = document.createElement('tr'); row.dataset.groupId = group.id;
      row.append(element('td', '', group.name_zh), element('td', '', `约 ${group.grams_estimate.toFixed(1)} 克`),
        element('td', '', `${(group.share * 100).toFixed(1)}%`));
      $('componentMassRows').append(row);
    }
    $('componentMassTable').hidden = !result.groups.length;
    $('componentMassResult').textContent = `研究预估总重约 ${result.total_grams_estimate.toFixed(1)} 克`;
    $('componentMassResidual').textContent = `未单列的小份额食物组合计约 ${result.residual_grams_estimate.toFixed(1)} 克，已包含在本分析估计总重中。`
      + (result.groups.length ? '' : '本次没有单列食物组，不能据此认为图片中没有食物。');
    $('componentMassNote').textContent = (result.note ? result.note + ' ' : '')
      + '这些是整图食材组的模型估计，不是每道菜或每个框的重量；重量占比不是识别概率。'
      + '与上方整餐模型估计可能不同，两者不能相加。分析结果未填入菜品份量，也未用于热量计算。';
    componentPhase = 'complete';
    $('componentMassStatus').textContent = '研究预估已生成；尚未适配常见中餐，可能误判食材，不可作为逐菜重量。';
  } catch (error) {
    if (currentComponentEstimate(operation)) {
      clearComponentMass(); componentPhase = 'error';
      $('componentMassStatus').textContent = '食物组重量分析未完成：' + error.message;
      $('componentMassStatus').className = 'error';
    }
  } finally {
    clearTimeout(operation.timer);
    if (componentOperation === operation) { componentOperation = null; refreshComponentMassControls(); }
  }
}
$('estimateComponents').addEventListener('click', estimateComponents);
$('cancelComponents').addEventListener('click', () => cancelComponentEstimate('已取消本次食物组重量分析，可以重试；旧响应不会覆盖当前结果。'));
function updateModeDescription() {
  const descriptions = {
    chinese: unifiedReady() ? '限定 VIREO 的 172 类菜品，由同一模型列出前三个候选。'
      : `${chineseModelLabel()}列出三道候选菜。请核对菜名、选择营养来源，再按食用量计算热量。`,
    auto: autoDescription(),
    food101: '课程十类覆盖披萨、汉堡、薯条、热狗、炒饭、煎饺、寿司、冰淇淋、华夫饼和肉酱意大利面。',
    open_food: '开放菜品模型提供本机可识别的食物名称，请核对候选及营养来源。',
  };
  $('analysisModeHelp').textContent = mixedMode
    ? '适用于与 DFood-TJ 称重餐照相似的中餐混盘。请对照照片核对候选菜品。' : descriptions[profile()];
  if (!info) return;
  const readiness = {auto: autoReady(), chinese: info.chinese_recognizer?.ready || info.chinese_recognizer?.retryable,
    food101: info.model_ready, open_food: info.open_food_recognizer?.ready || info.open_food_recognizer?.retryable};
  const names = {auto:unifiedReady() ? unifiedLabel() : '自动识别 · 中餐与课程十类',
    chinese:unifiedReady() ? '仅中餐 · VIREO 172 类' : chineseModelLabel(),
    food101:unifiedReady() ? '仅课程十类 · Food-101' : '课程十类 · Food-101',open_food:'开放菜品 · 本机模型'};
  for (const option of $('recognitionProfile').options) {
    option.textContent = names[option.value] + (readiness[option.value] ? '' : '（未就绪）');
  }
}
function paintAnalysisMode() {
  document.body.dataset.analysisMode = mixedMode ? 'mixed' : 'identify';
  $('modeIdentify').setAttribute('aria-pressed', String(!mixedMode));
  $('modeMixed').setAttribute('aria-pressed', String(mixedMode));
  $('mixedPanel').hidden = !mixedMode;
  for (const id of ['portionPanel','identifyScope','recognitionSettings','weightResearch','annotationForm','message']) {
    $(id).hidden = mixedMode;
  }
  document.querySelector('.calculation-note').hidden = mixedMode;
  updateModeDescription();
  window.foodExamples.update();
  refreshControls();
}
function setAnalysisMode(next, syncLocation = true) {
  if (next === mixedMode) return;
  mixedMode = next;
  if (syncLocation) {
    const url = new URL(location.href);
    url.pathname = next ? '/mixed-plate' : '/';
    url.hash = '';
    history.pushState(null, '', url);
  }
  paintAnalysisMode();
  if (mixedMode) mixedPlate.maybeRun();
  else { maybeDetectFoods(); maybeEstimateMass(); maybeEstimateComponents(); }
}
$('modeIdentify').addEventListener('click', () => setAnalysisMode(false));
$('modeMixed').addEventListener('click', () => setAnalysisMode(true));
$('runMixed').addEventListener('click', mixedPlate.estimate);
$('mixedToSingle').addEventListener('click', () => {
  if (!mixedMode || !file || !imageReady) return;
  if (activeOperation && (multi() || profile() !== 'auto')) cancelOperation('正在切换为单道菜识别。');
  for (const [id, value] of [['mode', 'single'], ['recognitionProfile', 'auto']]) {
    const select = $(id);
    if (select.value !== value) { select.value = value; select.dispatchEvent(new Event('change')); }
  }
  if (!busy) pendingDetection = !$('predictions').children.length && !$('food').value;
  setAnalysisMode(false);
  $('modeIdentify').focus();
});
window.addEventListener('popstate', () => setAnalysisMode(location.pathname === '/mixed-plate', false));
paintAnalysisMode(); renderMealLog(); updateInfo(); setInterval(updateInfo, 10000);
