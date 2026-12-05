import {
  ATLAS_GRID,
  ATLAS_SIZE,
  CUTOUT_ROW_COUNT,
  TANGRAM_LUT_WIDTH,
  TILE_GUTTER,
  TILE_SIZE,
  type ForestMethodId,
  type LanguageId,
  type SingleMethodId,
  type SpeciesId,
  type TangramQualitySummary,
  type ThemeId,
} from '../core/types';

const PERSIAN_DIGITS = ['۰', '۱', '۲', '۳', '۴', '۵', '۶', '۷', '۸', '۹'];
const LRI = '\u2066';
const PDI = '\u2069';

const DEFAULT_TANGRAM_LUT_BYTES = CUTOUT_ROW_COUNT * TANGRAM_LUT_WIDTH * 4;
let currentTangramLutBytes = DEFAULT_TANGRAM_LUT_BYTES;

/** Sync the live Tangram LUT byte count from EngineSnapshot for dynamic i18n copy. */
export function setTangramLutBytes(bytes: number): void {
  if (Number.isFinite(bytes) && bytes > 0) {
    currentTangramLutBytes = Math.round(bytes);
  }
}

export function toLocalDigits(value: string, lang: LanguageId): string {
  if (lang !== 'fa') return value;
  return value.replace(/[0-9]/g, (d) => PERSIAN_DIGITS[Number(d)] ?? d);
}

/** Isolate numeric/math tokens (e.g. 6+1, 4×896, 18°) so RTL BiDi never flips their order. */
export function isoToken(value: string, lang: LanguageId): string {
  const localized = toLocalDigits(value, lang);
  return lang === 'fa' ? `${LRI}${localized}${PDI}` : localized;
}

export function formatInt(n: number, lang: LanguageId): string {
  const rounded = Math.round(n);
  const raw = rounded.toLocaleString('en-US');
  if (lang === 'fa') {
    return toLocalDigits(raw.replace(/,/g, '٬'), 'fa');
  }
  return raw;
}

export function formatDecimal(n: number, digits: number, lang: LanguageId): string {
  const raw = n.toFixed(digits);
  if (lang === 'fa') {
    return toLocalDigits(raw.replace('.', '٫'), 'fa');
  }
  return raw;
}

export function formatPct(n: number, lang: LanguageId): string {
  const rounded = Math.round(n);
  return lang === 'fa' ? isoToken(`${formatInt(rounded, 'fa')}٪`, 'fa') : `${rounded}%`;
}

export function formatDeg(n: number, lang: LanguageId): string {
  const rounded = Math.round(n);
  return isoToken(`${rounded}°`, lang);
}

export function formatMs(n: number, lang: LanguageId): string {
  const value = formatDecimal(n, n >= 10 ? 1 : 2, lang);
  return lang === 'fa' ? `${value} میلی‌ثانیه` : `${value} ms`;
}

export function formatMsCompact(n: number, lang: LanguageId): string {
  const value = formatDecimal(n, n >= 10 ? 1 : 2, lang);
  return lang === 'fa' ? `${value} مث` : `${value} ms`;
}

export function formatBytes(bytes: number, lang: LanguageId): string {
  return lang === 'fa' ? `${formatInt(bytes, 'fa')} بایت` : `${formatInt(bytes, 'en')} B`;
}

export function formatKb(bytes: number, lang: LanguageId): string {
  const value = formatDecimal(bytes / 1024, 1, lang);
  return lang === 'fa' ? `${value} کیلوبایت` : `${value} KB`;
}

function getFarLutBytes(tangramBytes: number): number {
  return Math.max(1, Math.round(tangramBytes / 2));
}

export function formatTangramLutDims(bytes: number, lang: LanguageId): string {
  const raw = bytes === 1960 ? '5×98' : `4×${Math.max(1, Math.round(bytes / 16))}`;
  return isoToken(raw, lang);
}

export function formatFarLutDims(tangramBytes: number, lang: LanguageId): string {
  const rows = tangramBytes === 1960 ? 98 : Math.max(1, Math.round(tangramBytes / 16));
  return isoToken(`2×${rows}`, lang);
}

function formatTangramLutSpec(bytes: number, lang: LanguageId): string {
  if (bytes === 1960) {
    const dims = formatTangramLutDims(bytes, lang);
    return lang === 'fa'
      ? `${dims} تکسل، ۱ تا ۳ بخش`
      : `${dims} texels, 1–3 bands`;
  }
  const rows = Math.max(1, Math.round(bytes / 16));
  return lang === 'fa'
    ? `${isoToken(`4×${rows}+2×${rows}`, 'fa')} تکسل، ۱ تا ۳ بخش`
    : `4×${rows} + 2×${rows} texels, 1–3 bands`;
}

/** Condense raw WebGL UNMASKED_RENDERER_WEBGL strings into a clean short display name. */
export function formatRendererShort(raw: string): string {
  const trimmed = raw.trim();
  if (/swiftshader/i.test(trimmed)) return 'SwiftShader';
  if (/llvmpipe/i.test(trimmed)) return 'llvmpipe';
  let s = trimmed;
  const angleMatch = s.match(/^ANGLE\s*\([^,]+,\s*(.+)\)$/i);
  if (angleMatch?.[1]) {
    s = angleMatch[1].split(',')[0] ?? s;
  }
  s = s
    .replace(/\(TM\)|\(R\)|\(C\)/gi, '')
    .replace(/\s*\(0x[0-9a-f]+\)/gi, '')
    .replace(/\s+Direct3D\d+.*$/i, '')
    .replace(/\s+vs_\d+.*$/i, '')
    .replace(/\s+OpenGL.*$/i, '')
    .replace(/\s+Vulkan.*$/i, '')
    .replace(/\s+driver$/i, '')
    .replace(/\s+/g, ' ')
    .trim();
  if (!s) s = 'WebGL';
  return s.length > 36 ? `${s.slice(0, 35).trimEnd()}…` : s;
}

export interface Strings {
  pageTitle: string;
  sceneTabsLabel: string;
  sceneSingle: string;
  sceneForest: string;
  methodGroupLabel: string;
  toggleGroupLabel: string;
  speciesGroupLabel: string;
  elevationGroupLabel: string;
  singleMethodsCompact: Record<SingleMethodId, string>;
  singleBarName: (method: SingleMethodId, sourceTris: number, tangramTris?: number) => string;
  forestMethods: Record<ForestMethodId, string>;
  species: Record<SpeciesId, string>;
  toggles: {
    wireframe: string;
    blend: string;
    parallax: string;
    spin: string;
    lodColorTint: string;
  };
  switchLangLabel: string;
  switchLangAria: string;
  themeLabel: (current: ThemeId) => string;
  themeAria: (current: ThemeId) => string;
  steps: {
    meshTitle: string;
    meshStat: (sourceTris: number) => string;
    meshActionIdle: string;
    meshActionActive: string;
    atlasTitle: string;
    atlasStat: string;
    wasteTitle: string;
    wasteTitleMesh: string;
    wasteStat: (
      method: SingleMethodId,
      tris: number,
      pct: number,
      tangramQuads: 1 | 2 | 3,
    ) => string;
  };
  diagnostics: {
    atlas: string;
    cutout: string;
    waste: string;
    sheetTitle: string;
    atlasDesc: string;
    cutoutDesc: (
      method: SingleMethodId,
      sourceTris: number,
      tangramQuads: number,
      activeTris?: number,
      isFallback?: boolean,
    ) => string;
    wasteDesc: (method: SingleMethodId) => string;
    cameraReadout: (
      elDeg: number,
      tris: number,
      shadedPct: number,
      floorPct: number,
      tangramQuads?: 1 | 2 | 3,
    ) => string;
  };
  titleSingle: string;
  thesisSingle: (sourceTris: number) => string;
  titleForest: string;
  thesisForest: string;
  thesisForestShort: string;
  bars: {
    headingMetric: string;
    microHint: string;
    microHintShort: string;
    floorNote: (floorPct: number) => string;
    displayHeading: string;
  };
  forest: {
    heroTris: (tris: number, isActiveSubset: boolean) => string;
    splitLine: (visible: number, total: number, mid: number, far: number, draws: number) => string;
    splitLineCompact: (mid: number, far: number) => string;
    timingGpu: (ms: number) => string;
    timingFrame: (ms: number) => string;
    softwareBadge: string;
    softwareBadgeShort: string;
    runBenchmark: string;
    runBenchmarkShort: string;
    cancelBenchmark: (pct: number) => string;
    colMethod: string;
    colVisibleTrees: (count: number) => string;
    metaSpecies: (speciesName: string) => string;
    metaBlend: (on: boolean) => string;
    metaParallax: (on: boolean) => string;
    metaCull: (culled: boolean, total: number) => string;
    staleWarning: (measuredSpecies: string, activeSpecies: string) => string;
    tableLegend: (timingKind: 'gpu-query' | 'frame-interval') => string;
    timingSourceGpu: string;
    timingSourceFrame: string;
    cameraHint: string;
    cameraHintTouch: string;
  };
  actions: {
    pipelineGuide: string;
    pipelineGuideShort: string;
    diagnosticsOpen: string;
    close: string;
  };
  pipeline: {
    title: string;
    intro: string;
    stepsHeading: string;
    steps: [string, string, string];
    assetsHeading: string;
    colAsset: string;
    colSpec: string;
    colSize: string;
    assetAlbedo: string;
    assetAlbedoSpec: string;
    assetAlbedoSize: string;
    assetNormal: string;
    assetNormalSpec: string;
    assetNormalSize: string;
    assetTangramLut: string;
    assetTangramLutSpec: string;
    assetTangramLutSize: (bytes: number) => string;
    assetMeshes: string;
    assetMeshesSpec: (sourceTris: number) => string;
    assetMeshesSize: string;
    coverageHeading: string;
    coverageLead: (
      testedViews: number,
      blendedOnly: boolean,
      tangram6CutoffPx: number,
      tangramFar1CutoffPx: number,
      totalOpaquePx: number,
    ) => string;
    cutoffTangramLabel: string;
    cutoffRow: (label: string, px: number) => string;
    qualityMargin: (quality: TangramQualitySummary) => string;
    qualityFallback: string;
    limitsHeading: string;
    limits: [string, string, string];
  };
}

const ATLAS_DIM_FA = isoToken(`${ATLAS_SIZE}×${ATLAS_SIZE}`, 'fa');
const TILE_DIM_FA = isoToken(`${TILE_SIZE}×${TILE_SIZE}`, 'fa');
const GRID_DIM_FA = isoToken(`${ATLAS_GRID}×${ATLAS_GRID}`, 'fa');

const ATLAS_DIM_EN = `${ATLAS_SIZE}×${ATLAS_SIZE}`;
const TILE_DIM_EN = `${TILE_SIZE}×${TILE_SIZE}`;
const GRID_DIM_EN = `${ATLAS_GRID}×${ATLAS_GRID}`;

const FA_STRINGS: Strings = {
  pageTitle: 'برچسب تاشوی درخت — Folding Cutout Trees',
  sceneTabsLabel: 'نمای صحنه',
  sceneSingle: 'تک‌درخت',
  sceneForest: 'جنگل ۵۰ هزار',
  methodGroupLabel: 'روش برش برچسب',
  toggleGroupLabel: 'گزینه‌های نمایش',
  speciesGroupLabel: 'نوع درخت',
  elevationGroupLabel: 'زاویهٔ دوربین',
  singleMethodsCompact: {
    tangram: 'تانگرام',
    far1: 'دور',
    star: 'ستاره',
    strips: 'نوار',
    card: 'کارت',
    mesh: 'مدل',
  },
  singleBarName: (method, sourceTris, tangramTris = 6) => {
    switch (method) {
      case 'tangram':
        return `تانگرام ${isoToken(formatInt(tangramTris, 'fa'), 'fa')} مثلث`;
      case 'far1':
        return 'دور ۱ مثلث';
      case 'star':
        return 'ستاره ۱۶ مثلث';
      case 'strips':
        return 'نوار ۱۶ مثلث';
      case 'card':
        return 'کارت ۲ مثلث';
      case 'mesh':
        return `مدل سه‌بعدی (${formatInt(sourceTris, 'fa')})`;
    }
  },
  forestMethods: {
    tangramLod: `تانگرام ${isoToken('6+1', 'fa')}`,
    tangram6: 'تانگرام ۶',
    starLod: `ستاره ${isoToken('16+1', 'fa')}`,
    star16: 'ستاره ۱۶',
    strips16: 'نوار ۱۶',
    card2: 'کارت ۲',
  },
  species: {
    broadleaf: 'پهن‌برگ',
    conifer: 'کاج',
    windswept: 'بادخورده',
  },
  toggles: {
    wireframe: 'خطوط',
    blend: 'ترکیب',
    parallax: 'عمق',
    spin: 'چرخش',
    lodColorTint: 'رنگ نزدیک/دور',
  },
  switchLangLabel: 'EN',
  switchLangAria: 'تغییر زبان به انگلیسی',
  themeLabel: (current) => (current === 'dark' ? 'روشن' : 'تیره'),
  themeAria: (current) => (current === 'dark' ? 'رفتن به پوستهٔ روشن' : 'رفتن به پوستهٔ تیره'),
  steps: {
    meshTitle: '۱. مدل سه‌بعدی',
    meshStat: (sourceTris) => `${formatInt(sourceTris, 'fa')} مثلث`,
    meshActionIdle: 'پیش‌نمایش مدل',
    meshActionActive: 'در حال نمایش',
    atlasTitle: '۲. عکس از ۶۴ زاویه',
    atlasStat: `شبکهٔ ${GRID_DIM_FA} نما`,
    wasteTitle: '۳. برش و هوای هدررفته',
    wasteTitleMesh: '۳. خود مدل سه‌بعدی',
    wasteStat: (method, tris, pct, tangramBands) => {
      if (method === 'mesh') {
        return `${formatInt(tris, 'fa')} مثلث، خود درخت ${formatPct(pct, 'fa')}`;
      }
      if (method === 'tangram') {
        return `${isoToken(formatInt(tangramBands, 'fa'), 'fa')} بخش (${isoToken(formatInt(tris, 'fa'), 'fa')} مثلث)، ${formatPct(pct, 'fa')} فضا`;
      }
      return `${formatInt(tris, 'fa')} مثلث، ${formatPct(pct, 'fa')} فضا`;
    },
  },
  diagnostics: {
    atlas: 'عکس از ۶۴ زاویه',
    cutout: 'برش زنده',
    waste: 'هوای هدررفته',
    sheetTitle: 'تحلیل زندهٔ برش',
    atlasDesc: 'از درخت توی ۶۴ زاویه عکس گرفته شده و همه توی یه ورق عکس کنار هم چیده شدن.',
    cutoutDesc: (method, sourceTris, tangramBands, activeTris, isFallback) => {
      switch (method) {
        case 'tangram': {
          if (isFallback) {
            return `توی این نما، تانگرام خودکار به کارت کامل ${isoToken(formatInt(2, 'fa'), 'fa')} مثلثی برمی‌گرده تا هیچ برگی بریده نشه.`;
          }
          const tris = activeTris ?? tangramBands * 2;
          const trisTok = isoToken(formatInt(tris, 'fa'), 'fa');
          if (tangramBands === 1) {
            return `این زاویه ساده‌ست؛ ۱ بخش (${trisTok} مثلث) کل درخت رو می‌پوشونه و ۲ بخش دیگه خودکار حذف شدن.`;
          }
          if (tangramBands === 2) {
            return `برای این زاویه ۲ بخش (${trisTok} مثلث) کافیه؛ بخش سوم خودکار حذف شده تا هوای اضافی کم بشه.`;
          }
          return `برای این زاویه ۳ بخش تاشو (${trisTok} مثلث) دور تنه و برگ می‌شینه تا هوای اضافی کم بشه.`;
        }
        case 'far1':
          if (isFallback || (activeTris !== undefined && activeTris >= 2)) {
            return `توی این نما، حالت دور خودکار به کارت کامل ${formatInt(2, 'fa')} مثلثی برمی‌گرده تا هیچ برگی بریده نشه.`;
          }
          return 'فقط ۱ مثلث کل درخت رو از همین زاویه می‌پوشونه؛ بهترین حالت وقتی درخت خیلی دوره.';
        case 'star':
          if (isFallback) {
            return `توی این نما، روش ستاره خودکار به کارت کامل ${formatInt(2, 'fa')} مثلثی برمی‌گرده تا هیچ برگی بریده نشه.`;
          }
          return '۱۶ مثلث مثل قاچ‌های یه ستاره از مرکز باز می‌شن تا دور درخت رو بپوشونن.';
        case 'strips':
          if (isFallback) {
            return `توی این نما، روش نوار خودکار به کارت کامل ${formatInt(2, 'fa')} مثلثی برمی‌گرده تا هیچ برگی بریده نشه.`;
          }
          return '۸ نوار افقی (۱۶ مثلث) دور درخت رو لایه‌لایه می‌بُرن تا فضای خالی کم بشه.';
        case 'card':
          return 'یه مستطیل ساده (۲ مثلث) کل عکس رو می‌کشه؛ ساده‌ست ولی هوای خالی زیادی رنگ می‌شه.';
        case 'mesh':
          return `الان خود مدل سه‌بعدی واقعی با ${formatInt(sourceTris, 'fa')} مثلث داره نشون داده می‌شه، نه برچسب.`;
      }
    },
    wasteDesc: (method) =>
      method === 'mesh'
        ? 'مدل سه‌بعدی واقعی هوای شفافِ هدررفته نداره، اما به‌جاش هزاران مثلث می‌کشه.'
        : 'بخش‌های نارنجی هوای خالیِ دور برگ هستن که کارت گرافیک مجبور می‌شه رنگ کنه و دور بریزه.',
    cameraReadout: (elDeg, tris, shadedPct, floorPct, tangramBands) =>
      tangramBands !== undefined
        ? `زاویه ${formatDeg(elDeg, 'fa')}، ${isoToken(formatInt(tangramBands, 'fa'), 'fa')} بخش (${isoToken(formatInt(tris, 'fa'), 'fa')} مثلث)، فضای رنگ‌شده ${formatPct(shadedPct, 'fa')} (خود درخت ${formatPct(floorPct, 'fa')})`
        : `زاویه ${formatDeg(elDeg, 'fa')}، ${isoToken(formatInt(tris, 'fa'), 'fa')} مثلث، فضای رنگ‌شده ${formatPct(shadedPct, 'fa')} (خود درخت ${formatPct(floorPct, 'fa')})`,
  },
  titleSingle: 'برچسب تاشوی درخت',
  thesisSingle: (sourceTris) =>
    `۶۴ عکس به جای ${formatInt(sourceTris, 'fa')} مثلث. ۲ تا ۶ مثلث نزدیک، ۱ دور.`,
  titleForest: 'جنگل ۵۰ هزار درختی',
  thesisForest:
    'درخت نزدیک ۲ تا ۶ مثلث، دور ۱؛ برای مقایسهٔ مثلث و زمان واقعی رسم.',
  thesisForestShort: '۲ تا ۶ مثلث نزدیک، ۱ دور.',
  bars: {
    headingMetric: 'فضای رنگ‌شده',
    microHint: 'کمتر یعنی کار کمتر برای کارت گرافیک',
    microHintShort: 'کمتر یعنی کار کمتر گرافیک',
    floorNote: (floorPct) => `خط سبز: خود درخت (${formatPct(floorPct, 'fa')})`,
    displayHeading: 'گزینه‌های نمایش',
  },
  forest: {
    heroTris: (tris, isActiveSubset) =>
      isActiveSubset ? `${formatInt(tris, 'fa')} مثلث فعال` : `${formatInt(tris, 'fa')} مثلث`,
    splitLine: (visible, total, mid, far, draws) =>
      visible < total
        ? `${formatInt(visible, 'fa')} در کادر: ${formatInt(mid, 'fa')} نزدیک، ${formatInt(far, 'fa')} دور، ${formatInt(draws, 'fa')} بار رسم`
        : `نزدیک: ${formatInt(mid, 'fa')}، دور: ${formatInt(far, 'fa')} (${formatInt(draws, 'fa')} بار رسم)`,
    splitLineCompact: (mid, far) =>
      `نزدیک ${formatInt(mid, 'fa')}، دور ${formatInt(far, 'fa')}`,
    timingGpu: (ms) => `زمان رسم کارت گرافیک: ${formatMs(ms, 'fa')}`,
    timingFrame: (ms) => `فاصلهٔ فریم: ${formatMs(ms, 'fa')}`,
    softwareBadge: 'رندر نرم‌افزاری (بدون کارت گرافیک)',
    softwareBadgeShort: 'رندر نرم‌افزاری',
    runBenchmark: `اجرای بنچمارک (${formatDeg(8, 'fa')}، ${formatDeg(45, 'fa')}، ${formatDeg(85, 'fa')})`,
    runBenchmarkShort: 'بنچمارک',
    cancelBenchmark: (pct) => `توقف اندازه‌گیری (${formatPct(pct, 'fa')})`,
    colMethod: 'روش',
    colVisibleTrees: (count) => `${formatInt(count, 'fa')} درخت`,
    metaSpecies: (speciesName) => `درخت: ${speciesName}`,
    metaBlend: (on) => (on ? 'ترکیب نماها: روشن' : 'ترکیب نماها: خاموش'),
    metaParallax: (on) => (on ? 'عمق: روشن' : 'عمق: خاموش'),
    metaCull: (culled, total) =>
      culled ? 'فقط درخت‌های داخل کادر' : `کل ${formatInt(total, 'fa')} درخت`,
    staleWarning: (measuredSpecies, activeSpecies) =>
      `این نتیجه برای «${measuredSpecies}» گرفته شده، نه «${activeSpecies}». برای مقایسهٔ دقیق دوباره اجرا کن.`,
    tableLegend: (_timingKind) => 'بالا: میلی‌ثانیه، پایین: مثلث ارسالی',
    timingSourceGpu: 'منبع: زمان رسم کارت گرافیک روی',
    timingSourceFrame: 'منبع: فاصلهٔ فریم روی',
    cameraHint: 'بکش برای چرخش، شیفت برای جابه‌جایی',
    cameraHintTouch: 'بکش برای چرخش، دو انگشت زوم',
  },
  actions: {
    pipelineGuide: 'راهنمای یونیتی و گودوت',
    pipelineGuideShort: 'یونیتی و گودوت',
    diagnosticsOpen: 'تحلیل زنده',
    close: 'بستن',
  },
  pipeline: {
    title: 'راهنمای یونیتی و گودوت',
    get intro(): string {
      const totalBytes = currentTangramLutBytes + getFarLutBytes(currentTangramLutBytes);
      return `همهٔ برش‌ها یه بار موقع ساخت بازی آماده می‌شن؛ وسط بازی فقط دو ورق عکس و جدول برش نزدیک و دور (جمعاً ${formatKb(totalBytes, 'fa')}) خونده می‌شه.`;
    },
    stepsHeading: '۳ قدم ساده برای وصل کردن به موتور بازی',
    get steps(): [string, string, string] {
      const farBytes = getFarLutBytes(currentTangramLutBytes);
      const totalBytes = currentTangramLutBytes + farBytes;
      return [
        `۱. یه بار می‌سازی: دو ورق عکس ۶۴ نما و جدول‌های برش تانگرام (${formatBytes(currentTangramLutBytes, 'fa')}) و دور (${formatBytes(farBytes, 'fa')}، جمعاً ${formatBytes(totalBytes, 'fa')}) رو می‌گیری؛ توی نماهای ساده یا از بالا خودش به ۲ تا ۵ مثلث جمع می‌شه.`,
        '۲. در یونیتی (LOD Group، تغییر خودکار با فاصله): مدل سه‌بعدی نزدیک، تانگرام میانی (۲ تا ۶ مثلث) و ۱ مثلثی دور، با AlphaToMask برای ترکیب نرم.',
        '۳. در گودوت: برای تک‌درخت دو MeshInstance3D (تا ۶ و ۱ مثلث) با بازهٔ دید (visibility_range) بذار. در جنگل چون روی کل MultiMeshInstance3D می‌شینه، درخت‌ها رو با فاصله در دو دسته (تا ۶ نزدیک، ۱ دور) بچین و برای ترکیب نرم render_mode alpha_to_coverage بزن.',
      ];
    },
    assetsHeading: 'فایل‌های آماده برای همین درخت',
    colAsset: 'فایل یا بافت',
    colSpec: 'مشخصات',
    colSize: 'اندازه',
    assetAlbedo: 'ورق رنگ و شفافیت',
    assetAlbedoSpec: `۶۴ نما، کاشی ${TILE_DIM_FA} (حاشیه ${formatInt(TILE_GUTTER, 'fa')})`,
    assetAlbedoSize: ATLAS_DIM_FA,
    assetNormal: 'ورق نورپردازی و عمق',
    assetNormalSpec: '۶۴ نما، جهت نور و عمق محدود',
    assetNormalSize: ATLAS_DIM_FA,
    assetTangramLut: 'جدول‌های برش',
    get assetTangramLutSpec(): string {
      return formatTangramLutSpec(currentTangramLutBytes, 'fa');
    },
    assetTangramLutSize: (bytes) => {
      const farBytes = getFarLutBytes(bytes);
      const totalBytes = bytes + farBytes;
      return `${isoToken(`${formatInt(bytes, 'fa')}+${formatInt(farBytes, 'fa')}`, 'fa')} بایت (${formatKb(totalBytes, 'fa')})`;
    },
    assetMeshes: 'مش‌های آخرین سطح',
    assetMeshesSpec: (sourceTris) =>
      `۲ تا ۶ نزدیک، ۱ دور (جای ${formatInt(sourceTris, 'fa')})`,
    assetMeshesSize: `${isoToken('6 + 1', 'fa')} مثلث`,
    coverageHeading: 'بررسی بریده‌نشدن برگ‌ها و محدودیت‌ها',
    coverageLead: (
      testedViews,
      blendedOnly,
      tangram6CutoffPx,
      tangramFar1CutoffPx,
      totalOpaquePx,
    ) => {
      const modes = blendedOnly ? 2 : 6;
      const poses = Math.max(1, Math.round(testedViews / modes));
      const modePart = blendedOnly
        ? `${isoToken('2', 'fa')} حالت شیدر با ترکیب و عمق`
        : `${isoToken('6', 'fa')} حالت شیدر با ترکیب، لبهٔ نرم و عمق`;
      const scope = `${isoToken(formatInt(testedViews, 'fa'), 'fa')} حالت آزمایش‌شده (${isoToken(formatInt(poses, 'fa'), 'fa')} زاویه و فاصله، ${modePart}) و ${isoToken(formatInt(totalOpaquePx, 'fa'), 'fa')} پیکسل درخت`;
      if (tangram6CutoffPx === 0 && tangramFar1CutoffPx === 0) {
        return `توی ${scope}، تانگرام ۲ تا ۶ مثلثی و برش ۱ مثلثی دور صفر پیکسل بریده داشتن:`;
      }
      if (tangram6CutoffPx === 0 && tangramFar1CutoffPx > 0) {
        return `توی ${scope}، تانگرام ۲ تا ۶ مثلثی صفر پیکسل بریده داشت و برش ۱ مثلثی دور ${isoToken(formatInt(tangramFar1CutoffPx, 'fa'), 'fa')} پیکسل:`;
      }
      return `توی ${scope}، پیکسل‌های بریده‌شده برای هر روش:`;
    },
    cutoffTangramLabel: 'تانگرام ۲ تا ۶ مثلث',
    cutoffRow: (label, px) => `${label}: ${formatInt(px, 'fa')} پیکسل بریده`,
    qualityMargin: (quality) => {
      const rows = isoToken(formatInt(quality.totalRows, 'fa'), 'fa');
      const msaa = isoToken(`${quality.verifiedMsaaSamples ?? 4}× MSAA`, 'fa');
      const minAngle = isoToken(`${formatDecimal(quality.minAngleDeg, 1, 'fa')}°`, 'fa');
      const gpu = isoToken('GPU', 'fa');
      const gpuAngle = isoToken(
        `${formatDecimal(quality.minAngleRuntimeGuardDeg ?? quality.minAngleGuard24Deg, 1, 'fa')}°`,
        'fa',
      );
      const maxAspect = isoToken(`${formatDecimal(quality.maxAspect, 1, 'fa')}×`, 'fa');
      const slivers = isoToken(formatInt(quality.sliverCount, 'fa'), 'fa');
      return `شکل روی کارت و حاشیهٔ تأییدشده (${rows} ردیف · ${msaa}): کمترین زاویه ${minAngle} (با حاشیهٔ ${gpu} دست‌کم ${gpuAngle}) · بیشترین کشیدگی ${maxAspect} · ${slivers} مثلث نازک`;
    },
    qualityFallback: `حالت پشتیبان ${isoToken(formatInt(2, 'fa'), 'fa')} مثلثی فعاله؛ حاشیه‌های تأییدشدهٔ جدول برش اعمال نمی‌شن.`,
    limitsHeading: 'نکته‌های مهم قبل از استفاده',
    get limits(): [string, string, string] {
      return [
        `کارت گرافیک گوشه‌های هر بخش رو از جدول ${formatTangramLutDims(currentTangramLutBytes, 'fa')} (و مثلث دور رو از ${formatFarLutDims(currentTangramLutBytes, 'fa')}) می‌خونه؛ مثلث‌های جمع‌شده با مساحت صفر هم خودکار رد می‌شن.`,
        'وقتی درخت‌های جنگل خیلی روی هم بیفتن، لبه‌های شفافِ دور برگ هنوز کمی رنگ‌کردن اضافه دارن؛ تانگرام این فضا رو خیلی کم می‌کنه ولی صفرش نمی‌کنه.',
        'برای اینکه سایهٔ درخت هم دقیقاً هم‌شکل برش تاشو باشه، همین جابه‌جایی گوشه‌ها رو توی بخش رسم سایه هم بذار.',
      ];
    },
  },
};

const EN_STRINGS: Strings = {
  pageTitle: 'Folding Cutout Trees — Octahedral Impostors',
  sceneTabsLabel: 'Scene mode',
  sceneSingle: 'Single Tree',
  sceneForest: '50k Forest',
  methodGroupLabel: 'Cutout method',
  toggleGroupLabel: 'Display options',
  speciesGroupLabel: 'Tree species',
  elevationGroupLabel: 'Camera elevation',
  singleMethodsCompact: {
    tangram: 'Tangram',
    far1: 'Far',
    star: 'Star',
    strips: 'Strips',
    card: 'Card',
    mesh: '3D',
  },
  singleBarName: (method, sourceTris, tangramTris = 6) => {
    switch (method) {
      case 'tangram': {
        const triWord = tangramTris === 1 ? 'tri' : 'tris';
        return `Tangram ${formatInt(tangramTris, 'en')} ${triWord}`;
      }
      case 'far1':
        return 'Far 1 tri';
      case 'star':
        return 'Star 16 tris';
      case 'strips':
        return 'Strips 16 tris';
      case 'card':
        return 'Card 2 tris';
      case 'mesh':
        return `3D Mesh (${formatInt(sourceTris, 'en')})`;
    }
  },
  forestMethods: {
    tangramLod: 'Tangram 6+1',
    tangram6: 'Tangram 6',
    starLod: 'Star 16+1',
    star16: 'Star 16',
    strips16: 'Strips 16',
    card2: 'Card 2',
  },
  species: {
    broadleaf: 'Broadleaf',
    conifer: 'Conifer',
    windswept: 'Windswept',
  },
  toggles: {
    wireframe: 'Wire',
    blend: 'Blend',
    parallax: 'Parallax',
    spin: 'Spin',
    lodColorTint: 'LOD Tint',
  },
  switchLangLabel: 'فارسی',
  switchLangAria: 'Switch language to Persian',
  themeLabel: (current) => (current === 'dark' ? 'Light' : 'Dark'),
  themeAria: (current) =>
    current === 'dark' ? 'Switch to light theme' : 'Switch to dark theme',
  steps: {
    meshTitle: '1. 3D Mesh',
    meshStat: (sourceTris) => `${formatInt(sourceTris, 'en')} tris`,
    meshActionIdle: 'Preview 3D',
    meshActionActive: 'Viewing 3D',
    atlasTitle: '2. 64-Angle Sheet',
    atlasStat: `${GRID_DIM_EN} view grid`,
    wasteTitle: '3. Cutout & Waste',
    wasteTitleMesh: '3. Full 3D Model',
    wasteStat: (method, tris, pct, tangramBands) => {
      if (method === 'mesh') {
        return `${formatInt(tris, 'en')} tris, ${formatPct(pct, 'en')} tree`;
      }
      if (method === 'tangram') {
        const bandWord = tangramBands === 1 ? 'band' : 'bands';
        const triWord = tris === 1 ? 'tri' : 'tris';
        return `${formatInt(tangramBands, 'en')} ${bandWord} (${formatInt(tris, 'en')} ${triWord}), ${formatPct(pct, 'en')} area`;
      }
      const triWord = tris === 1 ? 'tri' : 'tris';
      return `${formatInt(tris, 'en')} ${triWord}, ${formatPct(pct, 'en')} area`;
    },
  },
  diagnostics: {
    atlas: '64-Angle Sheet',
    cutout: 'Live Cutout',
    waste: 'Wasted Sky',
    sheetTitle: 'Live Cutout Analysis',
    atlasDesc: 'The 3D tree is photographed from 64 directions and packed into one 8×8 texture sheet.',
    cutoutDesc: (method, sourceTris, tangramBands, activeTris, isFallback) => {
      switch (method) {
        case 'tangram': {
          if (isFallback) {
            return `For this view, Tangram falls back safely to a ${formatInt(2, 'en')}-triangle full card so nothing clips.`;
          }
          const tris = activeTris ?? tangramBands * 2;
          const triWord = tris === 1 ? 'triangle' : 'triangles';
          if (tangramBands === 1) {
            return `This angle is compact: 1 band (${formatInt(tris, 'en')} ${triWord}) wraps the whole tree while the other 2 bands collapse.`;
          }
          if (tangramBands === 2) {
            return `2 bands (${formatInt(tris, 'en')} ${triWord}) cover this angle while the 3rd band collapses to keep wasted sky low.`;
          }
          return `3 folding bands (${formatInt(tris, 'en')} ${triWord}) wrap the trunk and canopy for this angle to cut wasted sky.`;
        }
        case 'far1':
          if (isFallback || (activeTris !== undefined && activeTris >= 2)) {
            return `For this view, Far falls back safely to a ${formatInt(2, 'en')}-triangle full card so nothing clips.`;
          }
          return 'A single triangle wraps the whole tree from this angle — ideal when the tree is far away.';
        case 'star':
          if (isFallback) {
            return `For this view, Star falls back safely to a ${formatInt(2, 'en')}-triangle full card so nothing clips.`;
          }
          return 'Sixteen triangles fan out from the center like star slices to trace the tree silhouette.';
        case 'strips':
          if (isFallback) {
            return `For this view, Strips falls back safely to a ${formatInt(2, 'en')}-triangle full card so nothing clips.`;
          }
          return 'Eight horizontal strips (16 triangles) hug the tree row by row to trim empty sky.';
        case 'card':
          return 'A plain rectangle (2 triangles) draws the whole tile — simple, but shades lots of empty sky.';
        case 'mesh':
          return `You are viewing the real ${formatInt(sourceTris, 'en')}-triangle 3D mesh itself, not a cutout.`;
      }
    },
    wasteDesc: (method) =>
      method === 'mesh'
        ? 'The real 3D mesh has no wasted transparent cutout sky, but draws thousands of triangles instead.'
        : 'Orange pixels are empty sky inside the cutout that the GPU still has to shade and discard.',
    cameraReadout: (elDeg, tris, shadedPct, floorPct, tangramBands) => {
      const triWord = tris === 1 ? 'tri' : 'tris';
      if (tangramBands !== undefined) {
        const bandWord = tangramBands === 1 ? 'band' : 'bands';
        return `Angle ${formatDeg(elDeg, 'en')}, ${formatInt(tangramBands, 'en')} ${bandWord} (${formatInt(tris, 'en')} ${triWord}), shaded area ${formatPct(shadedPct, 'en')} (tree ${formatPct(floorPct, 'en')})`;
      }
      return `Angle ${formatDeg(elDeg, 'en')}, ${formatInt(tris, 'en')} ${triWord}, shaded area ${formatPct(shadedPct, 'en')} (tree ${formatPct(floorPct, 'en')})`;
    },
  },
  titleSingle: 'Folding Cutout Trees',
  thesisSingle: (sourceTris) =>
    `64 photos replace ${formatInt(sourceTris, 'en')} triangles. 2–6 near, 1 far away.`,
  titleForest: '50,000-Tree Forest',
  thesisForest:
    '2–6 tris near, 1 far — compare submitted triangles and real draw time.',
  thesisForestShort: '2–6 tris near, 1 far.',
  bars: {
    headingMetric: 'Shaded area',
    microHint: 'Lower means less GPU work',
    microHintShort: 'Lower means less GPU work',
    floorNote: (floorPct) => `Green line: actual tree (${formatPct(floorPct, 'en')})`,
    displayHeading: 'Display options',
  },
  forest: {
    heroTris: (tris, isActiveSubset) =>
      isActiveSubset ? `${formatInt(tris, 'en')} active tris` : `${formatInt(tris, 'en')} tris`,
    splitLine: (visible, total, mid, far, draws) =>
      visible < total
        ? `${formatInt(visible, 'en')} in frame (${formatInt(mid, 'en')} close, ${formatInt(far, 'en')} far, ${formatInt(draws, 'en')} draws)`
        : `Close: ${formatInt(mid, 'en')}, Far: ${formatInt(far, 'en')} (${formatInt(draws, 'en')} draws)`,
    splitLineCompact: (mid, far) =>
      `Close ${formatInt(mid, 'en')}, Far ${formatInt(far, 'en')}`,
    timingGpu: (ms) => `GPU draw time: ${formatMs(ms, 'en')}`,
    timingFrame: (ms) => `Frame interval: ${formatMs(ms, 'en')}`,
    softwareBadge: 'Software WebGL (SwiftShader)',
    softwareBadgeShort: 'Software WebGL',
    runBenchmark: 'Run Benchmark (8°, 45°, 85°)',
    runBenchmarkShort: 'Benchmark (8°, 45°, 85°)',
    cancelBenchmark: (pct) => `Stop Benchmark (${formatPct(pct, 'en')})`,
    colMethod: 'Method',
    colVisibleTrees: (count) => `${formatInt(count, 'en')} trees`,
    metaSpecies: (speciesName) => `Species: ${speciesName}`,
    metaBlend: (on) => (on ? 'Blend: On' : 'Blend: Off'),
    metaParallax: (on) => (on ? 'Parallax: On' : 'Parallax: Off'),
    metaCull: (culled, total) =>
      culled ? 'In-frame trees only' : `All ${formatInt(total, 'en')} trees`,
    staleWarning: (measuredSpecies, activeSpecies) =>
      `Measured on ${measuredSpecies}, not ${activeSpecies}. Re-run to compare this species.`,
    tableLegend: (timingKind) =>
      timingKind === 'gpu-query'
        ? 'Top: GPU draw time (ms), Bottom: submitted tris'
        : 'Top: frame interval (ms), Bottom: submitted tris',
    timingSourceGpu: 'Source: GPU draw time on',
    timingSourceFrame: 'Source: frame interval on',
    cameraHint: 'Drag to orbit, Shift-drag to pan, zoom',
    cameraHintTouch: 'Drag to orbit, pinch zoom',
  },
  actions: {
    pipelineGuide: 'Unity & Godot Guide',
    pipelineGuideShort: 'Unity & Godot',
    diagnosticsOpen: 'Live Analysis',
    close: 'Close',
  },
  pipeline: {
    title: 'Unity & Godot Integration Guide',
    get intro(): string {
      const totalBytes = currentTangramLutBytes + getFarLutBytes(currentTangramLutBytes);
      return `Cutouts are baked once per tree species offline. At runtime, distant trees draw directly from two 64-view sheets and compact lookup tables (${formatKb(totalBytes, 'en')} total for near + far).`;
    },
    stepsHeading: '3 Steps to Wire Into Your Engine',
    get steps(): [string, string, string] {
      const farBytes = getFarLutBytes(currentTangramLutBytes);
      const totalBytes = currentTangramLutBytes + farBytes;
      return [
        `1. Bake once per species: export both 64-view sheets plus the Tangram (${formatBytes(currentTangramLutBytes, 'en')}) and Far 1 (${formatBytes(farBytes, 'en')}) lookup tables (${formatBytes(totalBytes, 'en')} total); simpler or overhead views automatically collapse bands or tips (2–6 tris).`,
        '2. Unity (LOD Group — distance switching): keep the 3D mesh near, 2–6 tri Tangram mid, and 1-tri far, with AlphaToMask for smooth blending.',
        '3. Godot: for one tree, pair two MeshInstance3D nodes (2–6, 1 tri) with visibility_range. For forests, visibility_range is per MultiMeshInstance3D, so split trees by distance into two batches (2–6 near, 1 far) using render_mode alpha_to_coverage for smooth blending.',
      ];
    },
    assetsHeading: 'Baked Assets for This Tree',
    colAsset: 'Asset',
    colSpec: 'Specification',
    colSize: 'Size',
    assetAlbedo: 'Color + cutout sheet',
    assetAlbedoSpec: `64 views (${TILE_DIM_EN}, ${TILE_GUTTER} px gutter)`,
    assetAlbedoSize: ATLAS_DIM_EN,
    assetNormal: 'Normal + depth sheet',
    assetNormalSpec: '64 views (normals + depth)',
    assetNormalSize: ATLAS_DIM_EN,
    assetTangramLut: 'Shape lookup tables',
    get assetTangramLutSpec(): string {
      return formatTangramLutSpec(currentTangramLutBytes, 'en');
    },
    assetTangramLutSize: (bytes) => {
      const farBytes = getFarLutBytes(bytes);
      const totalBytes = bytes + farBytes;
      return `${formatInt(bytes, 'en')} + ${formatInt(farBytes, 'en')} B (${formatKb(totalBytes, 'en')})`;
    },
    assetMeshes: 'Last-LOD meshes',
    assetMeshesSpec: (sourceTris) => `2–6 near, 1 far (vs ${formatInt(sourceTris, 'en')})`,
    assetMeshesSize: '6 + 1 tris',
    coverageHeading: 'Tested Coverage & Honest Limits',
    coverageLead: (
      testedViews,
      blendedOnly,
      tangram6CutoffPx,
      tangramFar1CutoffPx,
      totalOpaquePx,
    ) => {
      const modes = blendedOnly ? 2 : 6;
      const poses = Math.max(1, Math.round(testedViews / modes));
      const modePart = blendedOnly
        ? '2 shader modes: blended, parallax off/on'
        : '6 shader modes: blend, alpha-to-coverage, parallax';
      const scope = `${formatInt(testedViews, 'en')} holdout checks (${formatInt(poses, 'en')} camera poses, ${modePart}; ${formatInt(totalOpaquePx, 'en')} opaque tree pixels)`;
      if (tangram6CutoffPx === 0 && tangramFar1CutoffPx === 0) {
        return `Zero cut-off pixels for Tangram 2–6 and Far 1 across ${scope}:`;
      }
      if (tangram6CutoffPx === 0 && tangramFar1CutoffPx > 0) {
        return `Across ${scope}, Tangram 2–6 cut off 0 px and Far 1 cut off ${formatInt(tangramFar1CutoffPx, 'en')} px:`;
      }
      return `Measured across ${scope}:`;
    },
    cutoffTangramLabel: 'Tangram 2–6 tris',
    cutoffRow: (label, px) => `${label}: ${formatInt(px, 'en')} cut-off px`,
    qualityMargin: (quality) => {
      const rows = formatInt(quality.totalRows, 'en');
      const msaa = `${quality.verifiedMsaaSamples ?? 4}× MSAA`;
      const minAngle = `${formatDecimal(quality.minAngleDeg, 1, 'en')}°`;
      const gpuAngle = `${formatDecimal(
        quality.minAngleRuntimeGuardDeg ?? quality.minAngleGuard24Deg,
        1,
        'en',
      )}°`;
      const maxAspect = `${formatDecimal(quality.maxAspect, 1, 'en')}×`;
      const sliverWord = quality.sliverCount === 1 ? 'sliver' : 'slivers';
      return `Verified on-card shape & ${msaa} margin (${rows} rows): min angle ${minAngle} baked (${gpuAngle} GPU AA) · max aspect ${maxAspect} · ${formatInt(quality.sliverCount, 'en')} ${sliverWord}`;
    },
    qualityFallback: '2-triangle fallback active — verified lookup-table margins are not in use.',
    limitsHeading: 'Honest Limits',
    get limits(): [string, string, string] {
      const shape = currentTangramLutBytes === 1960 ? 'band' : 'horizontal band';
      return [
        `The GPU vertex shader reads the ${formatTangramLutDims(currentTangramLutBytes, 'en')} table to fold each ${shape} (and ${formatFarLutDims(currentTangramLutBytes, 'en')} for Far 1); collapsed zero-area triangles are skipped automatically.`,
        'In dense overlapping forests, transparent margins still cause some overdraw; tight cutouts shrink wasted shading sharply without eliminating overlap.',
        'For cutout-matched shadows in Three.js, Unity, or Godot, share the same vertex folding inside the shadow-caster pass.',
      ];
    },
  },
};

export function getStrings(lang: LanguageId, tangramLutBytes?: number): Strings {
  if (tangramLutBytes !== undefined) {
    setTangramLutBytes(tangramLutBytes);
  }
  return lang === 'fa' ? FA_STRINGS : EN_STRINGS;
}
