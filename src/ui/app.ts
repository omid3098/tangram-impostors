import type {
  BenchmarkReport,
  EngineController,
  EngineSnapshot,
  EngineState,
  ForestElevationPreset,
  ForestMethodId,
  LanguageId,
  SceneMode,
  SingleMethodId,
  SpeciesId,
  TangramFallbackReason,
  ThemeId,
} from '../core/types';
import {
  formatDeg,
  formatInt,
  formatMs,
  formatMsCompact,
  formatPct,
  formatRendererShort,
  getStrings,
  setTangramLutBytes,
} from './i18n';
import { type ActiveSheet, createSheets } from './pipelineSheet';

const SINGLE_METHODS: readonly SingleMethodId[] = [
  'tangram',
  'far1',
  'star',
  'strips',
  'card',
  'mesh',
];

const FOREST_METHODS: readonly ForestMethodId[] = [
  'tangramLod',
  'tangram6',
  'starLod',
  'star16',
  'strips16',
  'card2',
];

const SPECIES_LIST: readonly SpeciesId[] = ['broadleaf', 'conifer', 'windswept'];
const ELEVATIONS: readonly ForestElevationPreset[] = [8, 45, 85];
const SINGLE_TOGGLES = ['wireframe', 'blend', 'parallax', 'spin'] as const;

const PASSIVE_HOLD_MS = 2650;
const PASSIVE_THROTTLE_MS = 2600;
const USER_ACTIVE_WINDOW_MS = 900;
const STAGE_NAV_KEYS = new Set([
  'w',
  'a',
  's',
  'd',
  'arrowleft',
  'arrowright',
  'arrowup',
  'arrowdown',
]);

function hasEngineStateChanged(prev: EngineState | null, next: EngineState): boolean {
  if (!prev) return true;
  return (
    prev.sceneMode !== next.sceneMode
    || prev.species !== next.species
    || prev.singleMethod !== next.singleMethod
    || prev.forestMethod !== next.forestMethod
    || prev.wireframe !== next.wireframe
    || prev.blend !== next.blend
    || prev.parallax !== next.parallax
    || prev.spin !== next.spin
    || prev.lodColorTint !== next.lodColorTint
    || prev.forestElevationDeg !== next.forestElevationDeg
  );
}

function getBenchSignature(snapshot: EngineSnapshot): string {
  return `${snapshot.benchmarkRunning}:${Math.round(snapshot.benchmarkProgress * 100)}:${snapshot.benchmarkReport?.rows.length ?? 0}`;
}

const SVG_NS = 'http://www.w3.org/2000/svg';

function setTextIfChanged(el: Element, value: string): void {
  if (el.textContent !== value) {
    el.textContent = value;
  }
}

function setAttrIfChanged(el: Element, name: string, value: string): void {
  if (el.getAttribute(name) !== value) {
    el.setAttribute(name, value);
  }
}

function createSvgEl<K extends keyof SVGElementTagNameMap>(
  tag: K,
  attrs?: Record<string, string>,
): SVGElementTagNameMap[K] {
  const el = document.createElementNS(SVG_NS, tag);
  if (attrs) {
    for (const [k, v] of Object.entries(attrs)) {
      el.setAttribute(k, v);
    }
  }
  return el;
}

function createStepArrowSvg(): { svg: SVGSVGElement; path: SVGPathElement } {
  const svg = createSvgEl('svg', {
    class: 'step-arrow-svg',
    viewBox: '0 0 20 20',
    width: '20',
    height: '20',
    'aria-hidden': 'true',
    fill: 'none',
  });
  const path = createSvgEl('path', {
    d: 'M15 10H5m4-4-4 4 4 4',
    stroke: 'currentColor',
    'stroke-width': '1.75',
    'stroke-linecap': 'round',
    'stroke-linejoin': 'round',
  });
  svg.appendChild(path);
  return { svg, path };
}

function createMeshPreviewSvg(): {
  svg: SVGSVGElement;
  broadleaf: SVGGElement;
  conifer: SVGGElement;
  windswept: SVGGElement;
} {
  const svg = createSvgEl('svg', {
    class: 'mesh-step-svg',
    viewBox: '0 0 84 84',
    width: '84',
    height: '84',
    'aria-hidden': 'true',
  });

  // Broadleaf faceted silhouette + wire hints
  const broadleaf = createSvgEl('g', { class: 'mesh-icon-group' });
  broadleaf.append(
    createSvgEl('path', {
      class: 'mesh-trunk',
      d: 'M39 74 L40 50 L44 50 L45 74 Z M41 53 L31 44 L33 42 L42 50 Z M43 52 L53 45 L51 43 L42 49 Z',
    }),
    createSvgEl('polygon', {
      class: 'mesh-canopy',
      points: '42,10 60,18 68,32 63,46 48,50 36,50 21,46 16,32 24,18',
    }),
    createSvgEl('path', {
      class: 'mesh-facet-lines',
      d: 'M42 10 L42 50 M24 18 L63 46 M60 18 L21 46 M16 32 L68 32 M31 28 L53 28',
    }),
  );

  // Conifer layered pine silhouette + wire hints
  const conifer = createSvgEl('g', { class: 'mesh-icon-group' });
  conifer.setAttribute('display', 'none');
  conifer.append(
    createSvgEl('path', {
      class: 'mesh-trunk',
      d: 'M39 74 L40 56 L44 56 L45 74 Z',
    }),
    createSvgEl('polygon', {
      class: 'mesh-canopy',
      points: '42,8 56,28 50,28 62,46 54,46 66,62 18,62 30,46 22,46 34,28 28,28',
    }),
    createSvgEl('path', {
      class: 'mesh-facet-lines',
      d: 'M42 8 L42 62 M28 28 L56 28 M22 46 L62 46 M30 46 L54 46',
    }),
  );

  // Windswept leaning canopy + wire hints
  const windswept = createSvgEl('g', { class: 'mesh-icon-group' });
  windswept.setAttribute('display', 'none');
  windswept.append(
    createSvgEl('path', {
      class: 'mesh-trunk',
      d: 'M32 74 L39 48 L44 48 L38 74 Z M40 50 L54 42 L53 39 L39 47 Z',
    }),
    createSvgEl('polygon', {
      class: 'mesh-canopy',
      points: '48,14 68,20 74,34 64,46 44,48 26,42 22,30 34,18',
    }),
    createSvgEl('path', {
      class: 'mesh-facet-lines',
      d: 'M48 14 L44 48 M26 42 L68 20 M22 30 L74 34 M34 18 L64 46',
    }),
  );

  svg.append(broadleaf, conifer, windswept);
  return { svg, broadleaf, conifer, windswept };
}

function resolveInitialLang(): LanguageId {
  const params = new URLSearchParams(window.location.search);
  return params.get('lang') === 'en' ? 'en' : 'fa';
}

function resolveInitialTheme(): { theme: ThemeId; explicit: boolean } {
  const params = new URLSearchParams(window.location.search);
  const raw = params.get('theme');
  if (raw === 'light' || raw === 'dark') {
    return { theme: raw, explicit: true };
  }
  const prefersLight =
    window.matchMedia && window.matchMedia('(prefers-color-scheme: light)').matches;
  return { theme: prefersLight ? 'light' : 'dark', explicit: false };
}

function parseHashState(hash: string): { modeOverride: SceneMode | null; sheet: ActiveSheet } {
  const normalized = hash.replace(/^#/, '').trim().toLowerCase();
  if (normalized === 'forest') {
    return { modeOverride: 'forest', sheet: 'none' };
  }
  if (normalized === 'pipeline') {
    return { modeOverride: null, sheet: 'pipeline' };
  }
  if (normalized === 'diagnostics') {
    return { modeOverride: 'single', sheet: 'diagnostics' };
  }
  return { modeOverride: 'single', sheet: 'none' };
}

function writeHashSilently(nextHash: string): void {
  const clean = nextHash ? `#${nextHash}` : '';
  if (window.location.hash === clean) return;
  try {
    const base = window.location.pathname + window.location.search;
    window.history.replaceState(null, '', base + clean);
  } catch {
    window.location.hash = clean;
  }
}

function wireRovingKeys(
  container: HTMLElement,
  selector: string,
  onActivate: (btn: HTMLButtonElement) => void,
  options: AddEventListenerOptions,
  vertical = false,
): void {
  container.addEventListener('keydown', (e) => {
    const keys = vertical
      ? ['ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight', 'Home', 'End']
      : ['ArrowLeft', 'ArrowRight', 'Home', 'End'];
    if (!keys.includes(e.key)) return;
    const items = Array.from(container.querySelectorAll<HTMLButtonElement>(selector)).filter(
      (b) => !b.hidden && !b.disabled,
    );
    if (items.length < 2) return;
    const currentIdx = items.indexOf(document.activeElement as HTMLButtonElement);
    if (currentIdx < 0) return;

    e.preventDefault();
    const isRtl = document.documentElement.dir === 'rtl';
    let nextIdx = currentIdx;
    if (e.key === 'Home') {
      nextIdx = 0;
    } else if (e.key === 'End') {
      nextIdx = items.length - 1;
    } else if (e.key === 'ArrowDown') {
      nextIdx = (currentIdx + 1) % items.length;
    } else if (e.key === 'ArrowUp') {
      nextIdx = (currentIdx - 1 + items.length) % items.length;
    } else if (e.key === 'ArrowRight') {
      nextIdx = (currentIdx + (isRtl ? -1 : 1) + items.length) % items.length;
    } else if (e.key === 'ArrowLeft') {
      nextIdx = (currentIdx + (isRtl ? 1 : -1) + items.length) % items.length;
    }

    const nextBtn = items[nextIdx];
    if (nextBtn) {
      nextBtn.focus();
      onActivate(nextBtn);
    }
  }, options);
}

function getShadedPctForSingle(snapshot: EngineSnapshot, method: SingleMethodId): number {
  switch (method) {
    case 'tangram':
      return snapshot.currentShadedPct.tangram6;
    case 'far1':
      return snapshot.currentShadedPct.far1;
    case 'star':
      return snapshot.currentShadedPct.star16;
    case 'strips':
      return snapshot.currentShadedPct.strips16;
    case 'card':
      return snapshot.currentShadedPct.card2;
    case 'mesh':
      return snapshot.currentShadedPct.treeFill;
  }
}

export function mountApp(root: HTMLElement, engine: EngineController): () => void {
  let viewportHost = root.querySelector<HTMLElement>('#viewport-host');
  const existingCanvas = !viewportHost ? root.querySelector<HTMLCanvasElement>('canvas') : null;
  if (viewportHost) {
    viewportHost.remove();
    viewportHost.className = 'viewport-host';
  } else {
    viewportHost = document.createElement('div');
    viewportHost.id = 'viewport-host';
    viewportHost.className = 'viewport-host';
    if (existingCanvas) {
      viewportHost.appendChild(existingCanvas);
    }
  }

  root.replaceChildren();

  let lang: LanguageId = resolveInitialLang();
  const initialThemeInfo = resolveInitialTheme();
  let theme: ThemeId = initialThemeInfo.theme;
  let themeManual = initialThemeInfo.explicit;
  let activeSheet: ActiveSheet = 'none';
  let disposed = false;
  const uiEvents = new AbortController();
  const uiListenerOptions = { signal: uiEvents.signal };
  let pendingRafId: number | null = null;

  const scheduleResize = (): void => {
    if (pendingRafId !== null) {
      cancelAnimationFrame(pendingRafId);
    }
    pendingRafId = requestAnimationFrame(() => {
      pendingRafId = null;
      if (!disposed) {
        engine.resize();
      }
    });
  };

  const applyDocMeta = (): void => {
    const doc = document.documentElement;
    doc.lang = lang;
    doc.dir = lang === 'fa' ? 'rtl' : 'ltr';
    doc.dataset.theme = theme;
    document.title = getStrings(lang).pageTitle;
    engine.setTheme(theme);
    engine.setLanguage(lang);
  };

  applyDocMeta();

  const initialHash = parseHashState(window.location.hash);
  activeSheet = initialHash.sheet;

  const mountTime = performance.now();
  const holdUntil = mountTime + PASSIVE_HOLD_MS;
  let lastPassiveRenderAt = mountTime;
  let lastUserActionAt = -Infinity;
  let pointerDownOnStage = false;
  const heldStageNavKeys = new Set<string>();
  let lastState: EngineState | null = null;
  let lastTangramActiveTriangles: number | null = null;
  let lastTangramFallbackActive: boolean | null = null;
  let lastTangramFallbackReason: TangramFallbackReason | null = null;
  let lastActiveTriangles: number | null = null;
  let lastBenchSignature = '';
  let lastBenchmarkReport: BenchmarkReport | null = null;
  let forestCameraMoved = false;
  let lastSheetTrigger: HTMLElement | null = null;

  const markUserAction = (): void => {
    lastUserActionAt = performance.now();
    lastPassiveRenderAt = lastUserActionAt;
  };

  // --- Shell ---
  const shell = document.createElement('div');
  shell.className = 'app-shell';

  // --- Mobile Compact Top Bar (48px, shown only < 900px) ---
  const mobileTopbar = document.createElement('header');
  mobileTopbar.className = 'mobile-topbar';

  const mobileSceneTabs = document.createElement('div');
  mobileSceneTabs.className = 'pill-group';
  mobileSceneTabs.setAttribute('role', 'tablist');

  const mobileTabSingle = document.createElement('button');
  mobileTabSingle.type = 'button';
  mobileTabSingle.className = 'seg-btn';
  mobileTabSingle.setAttribute('role', 'tab');

  const mobileTabForest = document.createElement('button');
  mobileTabForest.type = 'button';
  mobileTabForest.className = 'seg-btn';
  mobileTabForest.setAttribute('role', 'tab');

  mobileSceneTabs.append(mobileTabSingle, mobileTabForest);

  const mobileUtilityActions = document.createElement('div');
  mobileUtilityActions.className = 'utility-actions';

  const mobileLangBtn = document.createElement('button');
  mobileLangBtn.type = 'button';
  mobileLangBtn.className = 'util-btn';

  const mobileThemeBtn = document.createElement('button');
  mobileThemeBtn.type = 'button';
  mobileThemeBtn.className = 'util-btn';

  mobileUtilityActions.append(mobileLangBtn, mobileThemeBtn);
  mobileTopbar.append(mobileSceneTabs, mobileUtilityActions);

  // --- 3D Stage Column (68% Desktop / Phone Top Viewport) ---
  const stage = document.createElement('main');
  stage.className = 'stage';
  stage.appendChild(viewportHost);

  const onStagePointerDown = (): void => {
    pointerDownOnStage = true;
    markUserAction();
  };
  const onWindowPointerUp = (): void => {
    if (pointerDownOnStage) {
      pointerDownOnStage = false;
      markUserAction();
    }
  };
  const onStageWheel = (): void => {
    markUserAction();
  };
  const onStageKeyDown = (e: KeyboardEvent): void => {
    if (e.ctrlKey || e.metaKey || e.altKey) return;
    const key = e.key.toLowerCase();
    if (STAGE_NAV_KEYS.has(key)) {
      heldStageNavKeys.add(key);
      markUserAction();
    }
  };
  const onWindowKeyUp = (e: KeyboardEvent): void => {
    if (heldStageNavKeys.delete(e.key.toLowerCase())) {
      markUserAction();
    }
  };
  const clearHeldStageNavKeys = (): void => {
    if (heldStageNavKeys.size > 0) {
      heldStageNavKeys.clear();
      markUserAction();
    }
  };

  viewportHost.addEventListener('pointerdown', onStagePointerDown);
  window.addEventListener('pointerup', onWindowPointerUp);
  viewportHost.addEventListener('wheel', onStageWheel, { passive: true });
  viewportHost.addEventListener('keydown', onStageKeyDown);
  viewportHost.addEventListener('focusout', clearHeldStageNavKeys);
  window.addEventListener('keyup', onWindowKeyUp);
  window.addEventListener('blur', clearHeldStageNavKeys);

  // --- Calm Desktop Top Floating Bar (ONLY Scene + Species = 5 buttons; +3 in sidebar = 8 total!) ---
  const stageToolbar = document.createElement('div');
  stageToolbar.className = 'stage-toolbar';

  const deskSceneTabs = document.createElement('div');
  deskSceneTabs.className = 'pill-group';
  deskSceneTabs.setAttribute('role', 'tablist');

  const deskTabSingle = document.createElement('button');
  deskTabSingle.type = 'button';
  deskTabSingle.className = 'seg-btn';
  deskTabSingle.setAttribute('role', 'tab');

  const deskTabForest = document.createElement('button');
  deskTabForest.type = 'button';
  deskTabForest.className = 'seg-btn';
  deskTabForest.setAttribute('role', 'tab');

  deskSceneTabs.append(deskTabSingle, deskTabForest);

  const deskSpeciesGroup = document.createElement('div');
  deskSpeciesGroup.className = 'pill-group';
  deskSpeciesGroup.setAttribute('role', 'radiogroup');
  const deskSpeciesBtns = new Map<SpeciesId, HTMLButtonElement>();
  for (const sp of SPECIES_LIST) {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'seg-btn';
    btn.setAttribute('role', 'radio');
    btn.dataset.species = sp;
    btn.addEventListener('click', () => {
      markUserAction();
      void engine.setSpecies(sp).then(() => {
        if (disposed) return;
        markUserAction();
        render(engine.getSnapshot());
      });
    }, uiListenerOptions);
    deskSpeciesBtns.set(sp, btn);
    deskSpeciesGroup.appendChild(btn);
  }

  stageToolbar.append(deskSceneTabs, deskSpeciesGroup);

  // --- Mobile Stage Corner Controls (Phone only) ---
  const mobileStageControls = document.createElement('div');
  mobileStageControls.className = 'mobile-stage-controls';

  const mobileSingleToggleGroup = document.createElement('div');
  mobileSingleToggleGroup.className = 'pill-group';
  mobileSingleToggleGroup.setAttribute('role', 'group');

  const mobileWireBtn = document.createElement('button');
  mobileWireBtn.type = 'button';
  mobileWireBtn.className = 'toggle-btn';
  mobileWireBtn.setAttribute('aria-pressed', 'false');
  mobileWireBtn.addEventListener('click', () => {
    markUserAction();
    engine.setToggle('wireframe', !engine.getState().wireframe);
    render(engine.getSnapshot());
  }, uiListenerOptions);

  const mobileSpinBtn = document.createElement('button');
  mobileSpinBtn.type = 'button';
  mobileSpinBtn.className = 'toggle-btn';
  mobileSpinBtn.setAttribute('aria-pressed', 'false');
  mobileSpinBtn.addEventListener('click', () => {
    markUserAction();
    engine.setToggle('spin', !engine.getState().spin);
    render(engine.getSnapshot());
  }, uiListenerOptions);

  mobileSingleToggleGroup.append(mobileWireBtn, mobileSpinBtn);

  const mobileForestElevGroup = document.createElement('div');
  mobileForestElevGroup.className = 'pill-group';
  mobileForestElevGroup.setAttribute('role', 'radiogroup');
  const mobileElevBtns = new Map<ForestElevationPreset, HTMLButtonElement>();
  for (const deg of ELEVATIONS) {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'seg-btn tabular';
    btn.setAttribute('role', 'radio');
    btn.addEventListener('click', () => {
      markUserAction();
      engine.setForestElevation(deg);
      render(engine.getSnapshot());
    }, uiListenerOptions);
    mobileElevBtns.set(deg, btn);
    mobileForestElevGroup.appendChild(btn);
  }

  const mobileLodTintWrap = document.createElement('div');
  mobileLodTintWrap.className = 'pill-group';
  mobileLodTintWrap.setAttribute('role', 'group');
  const mobileLodTintBtn = document.createElement('button');
  mobileLodTintBtn.type = 'button';
  mobileLodTintBtn.className = 'toggle-btn';
  mobileLodTintBtn.setAttribute('aria-pressed', 'false');
  mobileLodTintBtn.addEventListener('click', () => {
    markUserAction();
    engine.setToggle('lodColorTint', !engine.getState().lodColorTint);
    render(engine.getSnapshot());
  }, uiListenerOptions);
  mobileLodTintWrap.appendChild(mobileLodTintBtn);

  mobileStageControls.append(mobileSingleToggleGroup, mobileForestElevGroup, mobileLodTintWrap);

  // --- Bottom Kvyverse-Style 3-Step Visual Strip (Desktop Single Tree ONLY, max 108px tall) ---
  const diagStrip = document.createElement('div');
  diagStrip.className = 'pipeline-strip';

  // Diagnostic canvases (reused live in step strip AND #diagnostics sheet)
  const atlasCanvas = document.createElement('canvas');
  atlasCanvas.className = 'diag-canvas diag-canvas-atlas';
  atlasCanvas.width = 92;
  atlasCanvas.height = 92;

  const cutoutCanvas = document.createElement('canvas');
  cutoutCanvas.className = 'diag-canvas diag-canvas-square';
  cutoutCanvas.width = 92;
  cutoutCanvas.height = 92;

  const wasteCanvas = document.createElement('canvas');
  wasteCanvas.className = 'diag-canvas diag-canvas-square';
  wasteCanvas.width = 92;
  wasteCanvas.height = 92;

  // Step 1: 3D Mesh card (click to preview real 3D mesh)
  const stepMeshBtn = document.createElement('button');
  stepMeshBtn.type = 'button';
  stepMeshBtn.className = 'step-card';
  const stepMeshMedia = document.createElement('div');
  stepMeshMedia.className = 'step-media step-media-square';
  const meshPreview = createMeshPreviewSvg();
  stepMeshMedia.appendChild(meshPreview.svg);
  const stepMeshText = document.createElement('div');
  stepMeshText.className = 'step-copy';
  const stepMeshTitle = document.createElement('span');
  stepMeshTitle.className = 'step-title';
  const stepMeshStat = document.createElement('span');
  stepMeshStat.className = 'step-stat tabular';
  const stepMeshCue = document.createElement('span');
  stepMeshCue.className = 'step-cue';
  stepMeshText.append(stepMeshTitle, stepMeshStat, stepMeshCue);
  stepMeshBtn.append(stepMeshMedia, stepMeshText);
  stepMeshBtn.addEventListener('click', () => {
    markUserAction();
    engine.setSingleMethod('mesh');
    render(engine.getSnapshot());
  }, uiListenerOptions);

  const arrow1 = createStepArrowSvg();

  // Step 2: 64-Angle Sheet card (live atlas canvas; click opens #diagnostics)
  const stepAtlasBtn = document.createElement('button');
  stepAtlasBtn.type = 'button';
  stepAtlasBtn.className = 'step-card';
  const stepAtlasMedia = document.createElement('div');
  stepAtlasMedia.className = 'step-media step-media-atlas';
  stepAtlasMedia.appendChild(atlasCanvas);
  const stepAtlasText = document.createElement('div');
  stepAtlasText.className = 'step-copy';
  const stepAtlasTitle = document.createElement('span');
  stepAtlasTitle.className = 'step-title';
  const stepAtlasStat = document.createElement('span');
  stepAtlasStat.className = 'step-stat tabular';
  stepAtlasText.append(stepAtlasTitle, stepAtlasStat);
  stepAtlasBtn.append(stepAtlasMedia, stepAtlasText);

  const arrow2 = createStepArrowSvg();

  // Step 3: Cutout & Wasted Sky card (live waste canvas; click opens #diagnostics)
  const stepWasteBtn = document.createElement('button');
  stepWasteBtn.type = 'button';
  stepWasteBtn.className = 'step-card';
  const stepWasteMedia = document.createElement('div');
  stepWasteMedia.className = 'step-media step-media-square';
  stepWasteMedia.appendChild(wasteCanvas);
  const stepWasteText = document.createElement('div');
  stepWasteText.className = 'step-copy';
  const stepWasteTitle = document.createElement('span');
  stepWasteTitle.className = 'step-title';
  const stepWasteStat = document.createElement('span');
  stepWasteStat.className = 'step-stat tabular';
  stepWasteText.append(stepWasteTitle, stepWasteStat);
  stepWasteBtn.append(stepWasteMedia, stepWasteText);

  // --- Quiet Forest Camera Movement Hint (Forest mode ONLY, sits over canvas bottom edge) ---
  const forestHintBar = document.createElement('div');
  forestHintBar.className = 'forest-hint-bar';
  forestHintBar.hidden = true;
  const forestCameraHint = document.createElement('span');
  forestCameraHint.className = 'forest-camera-hint';
  forestHintBar.appendChild(forestCameraHint);

  diagStrip.append(stepMeshBtn, arrow1.svg, stepAtlasBtn, arrow2.svg, stepWasteBtn);
  stage.append(stageToolbar, mobileStageControls, diagStrip, forestHintBar);

  // --- Mobile Thumb-Zone Method Selector (Phone only) ---
  const mobileMethodBar = document.createElement('div');
  mobileMethodBar.className = 'mobile-method-bar';

  // Single-tree: 6 equal-width compact labels (59px * 6 + 4px * 5 = 374px)
  const mobileSingleRadios = document.createElement('div');
  mobileSingleRadios.className = 'mobile-radio-grid is-single';
  mobileSingleRadios.setAttribute('role', 'radiogroup');
  const mobileSingleMethodBtns = new Map<SingleMethodId, HTMLButtonElement>();
  for (const method of SINGLE_METHODS) {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'mobile-radio-btn';
    btn.setAttribute('role', 'radio');
    btn.dataset.method = method;
    btn.addEventListener('click', () => {
      markUserAction();
      engine.setSingleMethod(method);
      render(engine.getSnapshot());
    }, uiListenerOptions);
    mobileSingleMethodBtns.set(method, btn);
    mobileSingleRadios.appendChild(btn);
  }

  // Forest: 3x2 equal-width readable names (114px * 3 + 8px * 2 = 358px, ZERO 1-letter codes!)
  const mobileForestRadios = document.createElement('div');
  mobileForestRadios.className = 'mobile-radio-grid is-forest';
  mobileForestRadios.setAttribute('role', 'radiogroup');
  const mobileForestMethodBtns = new Map<ForestMethodId, HTMLButtonElement>();
  for (const method of FOREST_METHODS) {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'mobile-radio-btn tabular';
    btn.setAttribute('role', 'radio');
    btn.dataset.method = method;
    btn.addEventListener('click', () => {
      markUserAction();
      engine.setForestMethod(method);
      render(engine.getSnapshot());
    }, uiListenerOptions);
    mobileForestMethodBtns.set(method, btn);
    mobileForestRadios.appendChild(btn);
  }

  mobileMethodBar.append(mobileSingleRadios, mobileForestRadios);

  // --- Editorial Proof Column (32% Desktop, calm transparent surface) ---
  const proofCol = document.createElement('aside');
  proofCol.className = 'proof-column';
  proofCol.setAttribute('data-scroll', 'list');

  // Top Utility Row: Desktop = [Guide button] + [EN | Theme] (3 buttons!); Phone = [Species]
  const utilityRow = document.createElement('div');
  utilityRow.className = 'utility-row';

  const mobileSpeciesGroup = document.createElement('div');
  mobileSpeciesGroup.className = 'species-group mobile-only-species';
  mobileSpeciesGroup.setAttribute('role', 'radiogroup');
  const mobileSpeciesBtns = new Map<SpeciesId, HTMLButtonElement>();
  for (const sp of SPECIES_LIST) {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'species-btn';
    btn.setAttribute('role', 'radio');
    btn.dataset.species = sp;
    btn.addEventListener('click', () => {
      markUserAction();
      void engine.setSpecies(sp).then(() => {
        if (disposed) return;
        markUserAction();
        render(engine.getSnapshot());
      });
    }, uiListenerOptions);
    mobileSpeciesBtns.set(sp, btn);
    mobileSpeciesGroup.appendChild(btn);
  }

  const deskGuideBtn = document.createElement('button');
  deskGuideBtn.type = 'button';
  deskGuideBtn.className = 'util-btn desk-guide-btn';

  const deskUtilityActions = document.createElement('div');
  deskUtilityActions.className = 'utility-actions desk-only-actions';

  const deskLangBtn = document.createElement('button');
  deskLangBtn.type = 'button';
  deskLangBtn.className = 'util-btn';

  const deskThemeBtn = document.createElement('button');
  deskThemeBtn.type = 'button';
  deskThemeBtn.className = 'util-btn';

  deskUtilityActions.append(deskLangBtn, deskThemeBtn);
  utilityRow.append(mobileSpeciesGroup, deskGuideBtn, deskUtilityActions);

  // Title & 1-Sentence Plain Thesis
  const editorialHeader = document.createElement('div');
  editorialHeader.className = 'editorial-header';
  const titleEl = document.createElement('h1');
  titleEl.className = 'proof-title';
  const thesisEl = document.createElement('p');
  thesisEl.className = 'proof-thesis';
  editorialHeader.append(titleEl, thesisEl);

  // --- Single Tree Proof Body ---
  const singleProof = document.createElement('div');
  singleProof.className = 'proof-body';

  const barsSection = document.createElement('section');
  barsSection.className = 'bars-section';

  const barsHeader = document.createElement('div');
  barsHeader.className = 'bars-header';
  const barsHeadMetric = document.createElement('span');
  barsHeadMetric.className = 'section-kicker';
  const barsMicroHint = document.createElement('span');
  barsMicroHint.className = 'bars-hint';
  barsHeader.append(barsHeadMetric, barsMicroHint);

  // SINGLE interactive method selector on desktop (all 6 methods including 3D Mesh!)
  const barsList = document.createElement('div');
  barsList.className = 'bars-list';
  barsList.setAttribute('role', 'radiogroup');

  interface BarRefs {
    btn: HTMLButtonElement;
    name: HTMLSpanElement;
    fill: HTMLDivElement;
    floorTick: HTMLDivElement;
    metric: HTMLSpanElement;
  }

  const barRows = new Map<SingleMethodId, BarRefs>();
  for (const method of SINGLE_METHODS) {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'bar-row';
    btn.setAttribute('role', 'radio');
    btn.dataset.method = method;
    if (method === 'tangram') btn.classList.add('is-tangram');
    if (method === 'mesh') btn.classList.add('is-mesh');

    const name = document.createElement('span');
    name.className = 'bar-name tabular';

    const track = document.createElement('div');
    track.className = 'bar-track';

    const fill = document.createElement('div');
    fill.className =
      method === 'tangram'
        ? 'bar-fill is-accent'
        : method === 'mesh'
          ? 'bar-fill is-tree'
          : 'bar-fill';

    const floorTick = document.createElement('div');
    floorTick.className = 'bar-floor-tick';

    track.append(fill, floorTick);

    const metric = document.createElement('span');
    metric.className = 'bar-metric tabular';

    btn.append(name, track, metric);
    btn.addEventListener('click', () => {
      markUserAction();
      engine.setSingleMethod(method);
      render(engine.getSnapshot());
    }, uiListenerOptions);

    barRows.set(method, { btn, name, fill, floorTick, metric });
    barsList.appendChild(btn);
  }

  const floorNote = document.createElement('div');
  floorNote.className = 'floor-note tabular';

  barsSection.append(barsHeader, barsList, floorNote);

  // Quiet Single-Tree Display Options (Desktop sidebar — keeps top bar ultra calm!)
  const deskDisplaySection = document.createElement('section');
  deskDisplaySection.className = 'display-options-section';

  const deskDisplayHeading = document.createElement('span');
  deskDisplayHeading.className = 'section-kicker';

  const deskDisplayGrid = document.createElement('div');
  deskDisplayGrid.className = 'display-toggle-grid';
  deskDisplayGrid.setAttribute('role', 'group');

  const deskToggleBtns = new Map<(typeof SINGLE_TOGGLES)[number], HTMLButtonElement>();
  for (const key of SINGLE_TOGGLES) {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'toggle-btn';
    btn.setAttribute('aria-pressed', 'false');
    btn.addEventListener('click', () => {
      markUserAction();
      engine.setToggle(key, !engine.getState()[key]);
      render(engine.getSnapshot());
    }, uiListenerOptions);
    deskToggleBtns.set(key, btn);
    deskDisplayGrid.appendChild(btn);
  }

  deskDisplaySection.append(deskDisplayHeading, deskDisplayGrid);
  singleProof.append(barsSection, deskDisplaySection);

  // --- Forest Proof Body ---
  const forestProof = document.createElement('div');
  forestProof.className = 'proof-body';
  forestProof.hidden = true;

  const forestHero = document.createElement('div');
  forestHero.className = 'forest-hero';

  const forestHeroTris = document.createElement('div');
  forestHeroTris.className = 'forest-hero-value tabular';

  const forestSplitLine = document.createElement('p');
  forestSplitLine.className = 'forest-split tabular';

  const forestTimingRow = document.createElement('div');
  forestTimingRow.className = 'forest-timing-row';

  const forestTimingText = document.createElement('span');
  forestTimingText.className = 'forest-timing tabular';

  const forestSwBadge = document.createElement('span');
  forestSwBadge.className = 'software-badge';
  forestSwBadge.hidden = true;

  forestTimingRow.append(forestTimingText, forestSwBadge);
  forestHero.append(forestHeroTris, forestSplitLine, forestTimingRow);

  // Desktop Forest Controls inside sidebar (keeps top bar calm at 8 items!)
  const deskForestControls = document.createElement('div');
  deskForestControls.className = 'desk-forest-controls';

  const deskForestMethodGroup = document.createElement('div');
  deskForestMethodGroup.className = 'forest-method-grid';
  deskForestMethodGroup.setAttribute('role', 'radiogroup');
  const deskForestMethodBtns = new Map<ForestMethodId, HTMLButtonElement>();
  for (const method of FOREST_METHODS) {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'forest-method-btn tabular';
    btn.setAttribute('role', 'radio');
    btn.dataset.method = method;
    btn.addEventListener('click', () => {
      markUserAction();
      engine.setForestMethod(method);
      render(engine.getSnapshot());
    }, uiListenerOptions);
    deskForestMethodBtns.set(method, btn);
    deskForestMethodGroup.appendChild(btn);
  }

  const deskForestSubRow = document.createElement('div');
  deskForestSubRow.className = 'forest-sub-row';

  const deskElevGroup = document.createElement('div');
  deskElevGroup.className = 'inline-radio-group';
  deskElevGroup.setAttribute('role', 'radiogroup');
  const deskElevBtns = new Map<ForestElevationPreset, HTMLButtonElement>();
  for (const deg of ELEVATIONS) {
    const btn = document.createElement('button');
    btn.type = 'button';
    btn.className = 'seg-btn tabular';
    btn.setAttribute('role', 'radio');
    btn.addEventListener('click', () => {
      markUserAction();
      engine.setForestElevation(deg);
      render(engine.getSnapshot());
    }, uiListenerOptions);
    deskElevBtns.set(deg, btn);
    deskElevGroup.appendChild(btn);
  }

  const deskLodTintWrap = document.createElement('div');
  deskLodTintWrap.className = 'inline-toggle-wrap';
  deskLodTintWrap.setAttribute('role', 'group');
  const deskLodTintBtn = document.createElement('button');
  deskLodTintBtn.type = 'button';
  deskLodTintBtn.className = 'toggle-btn';
  deskLodTintBtn.setAttribute('aria-pressed', 'false');
  deskLodTintBtn.addEventListener('click', () => {
    markUserAction();
    engine.setToggle('lodColorTint', !engine.getState().lodColorTint);
    render(engine.getSnapshot());
  }, uiListenerOptions);
  deskLodTintWrap.appendChild(deskLodTintBtn);

  deskForestSubRow.append(deskElevGroup, deskLodTintWrap);
  deskForestControls.append(deskForestMethodGroup, deskForestSubRow);

  // Benchmark Action + Progress
  const benchActionWrap = document.createElement('div');
  benchActionWrap.className = 'bench-action-wrap';

  const benchBtn = document.createElement('button');
  benchBtn.type = 'button';
  benchBtn.className = 'bench-btn';
  benchBtn.addEventListener('click', () => {
    markUserAction();
    if (engine.getSnapshot().benchmarkRunning) {
      engine.cancelBenchmark();
      render(engine.getSnapshot());
      return;
    }
    void engine
      .runBenchmark()
      .catch(() => {
        // Cancelled or aborted benchmark — state updates through snapshot
      })
      .finally(() => {
        if (disposed) return;
        markUserAction();
        render(engine.getSnapshot());
      });
    render(engine.getSnapshot());
  }, uiListenerOptions);

  const progressTrack = document.createElement('div');
  progressTrack.className = 'progress-track';
  progressTrack.hidden = true;
  const progressFill = document.createElement('div');
  progressFill.className = 'progress-fill';
  progressTrack.appendChild(progressFill);

  benchActionWrap.append(benchBtn, progressTrack);

  // Honest Benchmark Results Block (hidden until benchmarkReport !== null)
  const benchResultsWrap = document.createElement('div');
  benchResultsWrap.className = 'bench-results';
  benchResultsWrap.hidden = true;

  const benchStaleBanner = document.createElement('p');
  benchStaleBanner.className = 'bench-stale-banner';
  benchStaleBanner.hidden = true;

  const benchMetaChips = document.createElement('div');
  benchMetaChips.className = 'bench-meta-chips';
  const chipSpecies = document.createElement('span');
  chipSpecies.className = 'meta-chip';
  const chipBlend = document.createElement('span');
  chipBlend.className = 'meta-chip';
  const chipParallax = document.createElement('span');
  chipParallax.className = 'meta-chip';
  const chipCull = document.createElement('span');
  chipCull.className = 'meta-chip';
  benchMetaChips.append(chipSpecies, chipBlend, chipParallax, chipCull);

  const benchTable = document.createElement('table');
  benchTable.className = 'bench-table tabular';
  const benchThead = document.createElement('thead');
  const benchHeadRow = document.createElement('tr');
  const thBenchMethod = document.createElement('th');

  const makeAngleTh = () => {
    const th = document.createElement('th');
    th.className = 'bench-angle-th';
    const degEl = document.createElement('span');
    degEl.className = 'bench-th-deg';
    const visEl = document.createElement('span');
    visEl.className = 'bench-th-vis';
    th.append(degEl, visEl);
    return { th, degEl, visEl };
  };

  const th8 = makeAngleTh();
  const th45 = makeAngleTh();
  const th85 = makeAngleTh();
  benchHeadRow.append(thBenchMethod, th8.th, th45.th, th85.th);
  benchThead.appendChild(benchHeadRow);

  const benchTbody = document.createElement('tbody');
  interface BenchAngleCell {
    td: HTMLTableCellElement;
    msEl: HTMLSpanElement;
    trisEl: HTMLSpanElement;
  }
  const benchRowCells = new Map<
    ForestMethodId,
    { tr: HTMLTableRowElement; methodCell: HTMLTableCellElement; angles: [BenchAngleCell, BenchAngleCell, BenchAngleCell] }
  >();

  const makeAngleTd = (): BenchAngleCell => {
    const td = document.createElement('td');
    td.className = 'bench-angle-td';
    const msEl = document.createElement('span');
    msEl.className = 'bench-cell-ms';
    const trisEl = document.createElement('span');
    trisEl.className = 'bench-cell-tris';
    td.append(msEl, trisEl);
    return { td, msEl, trisEl };
  };

  for (const method of FOREST_METHODS) {
    const tr = document.createElement('tr');
    if (method === 'tangramLod') tr.classList.add('is-accent-row');
    const methodCell = document.createElement('td');
    methodCell.className = 'bench-method-td';
    const a8 = makeAngleTd();
    const a45 = makeAngleTd();
    const a85 = makeAngleTd();
    tr.append(methodCell, a8.td, a45.td, a85.td);
    benchTbody.appendChild(tr);
    benchRowCells.set(method, { tr, methodCell, angles: [a8, a45, a85] });
  }
  benchTable.append(benchThead, benchTbody);

  const benchLegend = document.createElement('p');
  benchLegend.className = 'bench-footnote';

  const benchFootnote = document.createElement('p');
  benchFootnote.className = 'bench-footnote';
  const benchFootLabel = document.createElement('span');
  const benchFootGpu = document.createElement('span');
  benchFootGpu.className = 'bench-foot-gpu tabular';
  benchFootGpu.dir = 'ltr';
  benchFootnote.append(benchFootLabel, ' ', benchFootGpu);

  benchResultsWrap.append(benchStaleBanner, benchMetaChips, benchTable, benchLegend, benchFootnote);
  forestProof.append(forestHero, deskForestControls, benchActionWrap, benchResultsWrap);

  // --- Mobile Footer Action Row (Phone only — desktop Guide is in the top bar!) ---
  const footerActions = document.createElement('div');
  footerActions.className = 'proof-actions mobile-footer-actions';

  const openDiagnosticsBtn = document.createElement('button');
  openDiagnosticsBtn.type = 'button';
  openDiagnosticsBtn.className = 'secondary-btn mobile-diag-btn';

  const openPipelineBtn = document.createElement('button');
  openPipelineBtn.type = 'button';
  openPipelineBtn.className = 'secondary-btn pipeline-btn';

  footerActions.append(openDiagnosticsBtn, openPipelineBtn);

  proofCol.append(utilityRow, editorialHeader, singleProof, forestProof, footerActions);

  // --- Sheets Controller (#pipeline & #diagnostics) ---
  const closeActiveSheet = (): void => {
    markUserAction();
    activeSheet = 'none';
    sheets.setOpen('none');
    const mode = engine.getState().sceneMode;
    writeHashSilently(mode === 'forest' ? 'forest' : '');
    render(engine.getSnapshot());
    if (lastSheetTrigger) {
      lastSheetTrigger.focus();
      lastSheetTrigger = null;
    }
  };

  const openSheet = (next: Exclude<ActiveSheet, 'none'>, trigger: HTMLElement | null): void => {
    markUserAction();
    lastSheetTrigger = trigger;
    if (next === 'diagnostics' && engine.getState().sceneMode !== 'single') {
      engine.setSceneMode('single');
    }
    activeSheet = next;
    writeHashSilently(next);
    sheets.setOpen(next);
    render(engine.getSnapshot());
  };

  const sheets = createSheets({
    background: shell,
    diagnosticHome: {
      atlasHost: stepAtlasMedia,
      wasteHost: stepWasteMedia,
    },
    diagnosticCanvases: {
      atlas: atlasCanvas,
      cutout: cutoutCanvas,
      waste: wasteCanvas,
    },
    onClose: closeActiveSheet,
  });

  stepAtlasBtn.addEventListener('click', () => openSheet('diagnostics', stepAtlasBtn), uiListenerOptions);
  stepWasteBtn.addEventListener('click', () => openSheet('diagnostics', stepWasteBtn), uiListenerOptions);
  openDiagnosticsBtn.addEventListener('click', () => openSheet('diagnostics', openDiagnosticsBtn), uiListenerOptions);
  openPipelineBtn.addEventListener('click', () => openSheet('pipeline', openPipelineBtn), uiListenerOptions);
  deskGuideBtn.addEventListener('click', () => openSheet('pipeline', deskGuideBtn), uiListenerOptions);

  // Scene switch handlers
  const switchScene = (mode: SceneMode): void => {
    markUserAction();
    if (activeSheet !== 'none') {
      activeSheet = 'none';
      sheets.setOpen('none');
    }
    engine.setSceneMode(mode);
    writeHashSilently(mode === 'forest' ? 'forest' : '');
    render(engine.getSnapshot());
  };

  deskTabSingle.addEventListener('click', () => switchScene('single'), uiListenerOptions);
  deskTabForest.addEventListener('click', () => switchScene('forest'), uiListenerOptions);
  mobileTabSingle.addEventListener('click', () => switchScene('single'), uiListenerOptions);
  mobileTabForest.addEventListener('click', () => switchScene('forest'), uiListenerOptions);

  // Language toggle handlers
  const toggleLanguage = (): void => {
    markUserAction();
    lang = lang === 'fa' ? 'en' : 'fa';
    applyDocMeta();
    render(engine.getSnapshot());
    scheduleResize();
  };

  deskLangBtn.addEventListener('click', toggleLanguage, uiListenerOptions);
  mobileLangBtn.addEventListener('click', toggleLanguage, uiListenerOptions);

  // Theme toggle handlers
  const toggleTheme = (): void => {
    markUserAction();
    themeManual = true;
    theme = theme === 'dark' ? 'light' : 'dark';
    applyDocMeta();
    render(engine.getSnapshot());
  };

  deskThemeBtn.addEventListener('click', toggleTheme, uiListenerOptions);
  mobileThemeBtn.addEventListener('click', toggleTheme, uiListenerOptions);

  // Sync system prefers-color-scheme when user hasn't forced a theme
  const colorSchemeMedia = window.matchMedia?.('(prefers-color-scheme: light)');
  const onColorSchemeChange = (ev: MediaQueryListEvent): void => {
    if (themeManual || disposed) return;
    theme = ev.matches ? 'light' : 'dark';
    applyDocMeta();
    render(engine.getSnapshot());
  };
  colorSchemeMedia?.addEventListener?.('change', onColorSchemeChange);

  // Keyboard roving navigation
  wireRovingKeys(deskSceneTabs, '[role="tab"]', (b) => b.click(), uiListenerOptions);
  wireRovingKeys(mobileSceneTabs, '[role="tab"]', (b) => b.click(), uiListenerOptions);
  wireRovingKeys(deskSpeciesGroup, '[role="radio"]', (b) => b.click(), uiListenerOptions);
  wireRovingKeys(mobileSpeciesGroup, '[role="radio"]', (b) => b.click(), uiListenerOptions);
  wireRovingKeys(barsList, '[role="radio"]', (b) => b.click(), uiListenerOptions, true);
  wireRovingKeys(deskForestMethodGroup, '[role="radio"]', (b) => b.click(), uiListenerOptions);
  wireRovingKeys(deskElevGroup, '[role="radio"]', (b) => b.click(), uiListenerOptions);
  wireRovingKeys(mobileForestElevGroup, '[role="radio"]', (b) => b.click(), uiListenerOptions);
  wireRovingKeys(mobileSingleRadios, '[role="radio"]', (b) => b.click(), uiListenerOptions);
  wireRovingKeys(mobileForestRadios, '[role="radio"]', (b) => b.click(), uiListenerOptions);

  const onHashChange = (): void => {
    if (disposed) return;
    markUserAction();
    const parsed = parseHashState(window.location.hash);
    if (parsed.modeOverride && engine.getState().sceneMode !== parsed.modeOverride) {
      engine.setSceneMode(parsed.modeOverride);
    }
    activeSheet = parsed.sheet;
    sheets.setOpen(activeSheet);
    render(engine.getSnapshot());
  };
  window.addEventListener('hashchange', onHashChange);

  let wasNarrow = window.innerWidth < 900;
  const onWindowResize = (): void => {
    if (disposed) return;
    const nowNarrow = window.innerWidth < 900;
    if (nowNarrow !== wasNarrow) {
      wasNarrow = nowNarrow;
      render(engine.getSnapshot());
    }
  };
  window.addEventListener('resize', onWindowResize);

  function renderBenchmarkTable(snapshot: EngineSnapshot, report: BenchmarkReport | null): void {
    const t = getStrings(lang);
    const hasResults = Boolean(report && report.rows.length > 0);
    proofCol.classList.toggle('has-bench-results', hasResults);
    if (!report || !hasResults) {
      benchResultsWrap.hidden = true;
      return;
    }

    benchResultsWrap.hidden = false;
    const isStaleSpecies = report.species !== snapshot.state.species;
    benchStaleBanner.hidden = !isStaleSpecies;
    benchTable.classList.toggle('is-stale', isStaleSpecies);
    if (isStaleSpecies) {
      setTextIfChanged(
        benchStaleBanner,
        t.forest.staleWarning(t.species[report.species], t.species[snapshot.state.species]),
      );
    }

    setTextIfChanged(chipSpecies, t.forest.metaSpecies(t.species[report.species]));
    setTextIfChanged(chipBlend, t.forest.metaBlend(report.blend));
    setTextIfChanged(chipParallax, t.forest.metaParallax(report.parallax));
    setTextIfChanged(chipCull, t.forest.metaCull(report.frustumCulled, report.treeCount));

    const firstRowForDeg = (deg: ForestElevationPreset) => report.rows.find((r) => r.elevationDeg === deg);
    const vis8 = firstRowForDeg(8)?.visibleTrees ?? report.treeCount;
    const vis45 = firstRowForDeg(45)?.visibleTrees ?? report.treeCount;
    const vis85 = firstRowForDeg(85)?.visibleTrees ?? report.treeCount;

    setTextIfChanged(thBenchMethod, t.forest.colMethod);
    setTextIfChanged(th8.degEl, formatDeg(8, lang));
    setTextIfChanged(th8.visEl, t.forest.colVisibleTrees(vis8));
    setTextIfChanged(th45.degEl, formatDeg(45, lang));
    setTextIfChanged(th45.visEl, t.forest.colVisibleTrees(vis45));
    setTextIfChanged(th85.degEl, formatDeg(85, lang));
    setTextIfChanged(th85.visEl, t.forest.colVisibleTrees(vis85));

    for (const method of FOREST_METHODS) {
      const ref = benchRowCells.get(method);
      if (!ref) continue;
      const rowsForMethod = report.rows.filter((r) => r.method === method);
      const r8 = rowsForMethod.find((r) => r.elevationDeg === 8);
      const r45 = rowsForMethod.find((r) => r.elevationDeg === 45);
      const r85 = rowsForMethod.find((r) => r.elevationDeg === 85);

      setTextIfChanged(ref.methodCell, t.forestMethods[method]);
      const pairList = [r8, r45, r85] as const;
      pairList.forEach((row, idx) => {
        const cell = ref.angles[idx];
        if (!cell) return;
        setTextIfChanged(cell.msEl, row ? formatMsCompact(row.medianMs, lang) : '—');
        setTextIfChanged(cell.trisEl, row ? formatInt(row.submittedTriangles, lang) : '—');
      });
    }

    setTextIfChanged(benchLegend, t.forest.tableLegend(report.timingKind));
    setTextIfChanged(
      benchFootLabel,
      report.timingKind === 'gpu-query' ? t.forest.timingSourceGpu : t.forest.timingSourceFrame,
    );
    setTextIfChanged(benchFootGpu, formatRendererShort(report.rendererLabel));
  }

  function render(snapshot: EngineSnapshot): void {
    setTangramLutBytes(snapshot.lutBytes.tangram, snapshot.lutBytes.far);
    const t = getStrings(lang);
    const { state } = snapshot;
    lastState = { ...state };
    lastTangramActiveTriangles = snapshot.tangramActiveTriangles;
    lastTangramFallbackActive = snapshot.tangramFallbackActive;
    lastTangramFallbackReason = snapshot.tangramFallbackReason;
    lastActiveTriangles = snapshot.activeTriangles;
    lastBenchSignature = getBenchSignature(snapshot);
    lastBenchmarkReport = snapshot.benchmarkReport;
    const isSingle = state.sceneMode === 'single';
    const isNarrow = window.innerWidth < 900;

    shell.dataset.mode = state.sceneMode;

    // Scene tabs ARIA & labels
    setAttrIfChanged(deskSceneTabs, 'aria-label', t.sceneTabsLabel);
    setAttrIfChanged(mobileSceneTabs, 'aria-label', t.sceneTabsLabel);
    setTextIfChanged(deskTabSingle, t.sceneSingle);
    setTextIfChanged(deskTabForest, t.sceneForest);
    setTextIfChanged(mobileTabSingle, t.sceneSingle);
    setTextIfChanged(mobileTabForest, t.sceneForest);

    setAttrIfChanged(deskTabSingle, 'aria-selected', String(isSingle));
    setAttrIfChanged(deskTabForest, 'aria-selected', String(!isSingle));
    setAttrIfChanged(mobileTabSingle, 'aria-selected', String(isSingle));
    setAttrIfChanged(mobileTabForest, 'aria-selected', String(!isSingle));
    deskTabSingle.tabIndex = isSingle ? 0 : -1;
    deskTabForest.tabIndex = isSingle ? -1 : 0;
    mobileTabSingle.tabIndex = isSingle ? 0 : -1;
    mobileTabForest.tabIndex = isSingle ? -1 : 0;

    // Species switchers (Desktop top pill + Mobile proof row)
    setAttrIfChanged(deskSpeciesGroup, 'aria-label', t.speciesGroupLabel);
    setAttrIfChanged(mobileSpeciesGroup, 'aria-label', t.speciesGroupLabel);
    for (const sp of SPECIES_LIST) {
      const checked = state.species === sp;
      const dBtn = deskSpeciesBtns.get(sp);
      if (dBtn) {
        setTextIfChanged(dBtn, t.species[sp]);
        setAttrIfChanged(dBtn, 'aria-checked', String(checked));
        dBtn.tabIndex = checked ? 0 : -1;
      }
      const mBtn = mobileSpeciesBtns.get(sp);
      if (mBtn) {
        setTextIfChanged(mBtn, t.species[sp]);
        setAttrIfChanged(mBtn, 'aria-checked', String(checked));
        mBtn.tabIndex = checked ? 0 : -1;
      }
    }

    // Mode-specific visibility
    mobileSingleToggleGroup.hidden = !isSingle;
    mobileForestElevGroup.hidden = isSingle;
    mobileLodTintWrap.hidden = isSingle;

    mobileSingleRadios.hidden = !isSingle;
    mobileForestRadios.hidden = isSingle;

    diagStrip.hidden = !isSingle || activeSheet !== 'none';
    forestHintBar.hidden = isSingle;
    if (!isSingle) {
      if (state.forestElevationDeg === null) {
        forestCameraMoved = true;
      }
      setTextIfChanged(
        forestCameraHint,
        isNarrow ? t.forest.cameraHintTouch : t.forest.cameraHint,
      );
      forestCameraHint.classList.toggle('is-interacted', forestCameraMoved);
    }
    singleProof.hidden = !isSingle;
    forestProof.hidden = isSingle;
    openDiagnosticsBtn.hidden = !isSingle;

    // Phone Single-Tree Method Radios
    setAttrIfChanged(mobileSingleRadios, 'aria-label', t.methodGroupLabel);
    for (const method of SINGLE_METHODS) {
      const checked = state.singleMethod === method;
      const mBtn = mobileSingleMethodBtns.get(method);
      if (mBtn) {
        setTextIfChanged(mBtn, t.singleMethodsCompact[method]);
        setAttrIfChanged(mBtn, 'aria-checked', String(checked));
        mBtn.tabIndex = checked ? 0 : -1;
      }
    }

    // Forest Method Radios (Desktop sidebar 3x2 + Phone thumb 3x2)
    setAttrIfChanged(deskForestMethodGroup, 'aria-label', t.methodGroupLabel);
    setAttrIfChanged(mobileForestRadios, 'aria-label', t.methodGroupLabel);
    for (const method of FOREST_METHODS) {
      const checked = state.forestMethod === method;
      const dBtn = deskForestMethodBtns.get(method);
      if (dBtn) {
        setTextIfChanged(dBtn, t.forestMethods[method]);
        setAttrIfChanged(dBtn, 'aria-checked', String(checked));
        dBtn.tabIndex = checked ? 0 : -1;
      }
      const mBtn = mobileForestMethodBtns.get(method);
      if (mBtn) {
        setTextIfChanged(mBtn, t.forestMethods[method]);
        setAttrIfChanged(mBtn, 'aria-checked', String(checked));
        mBtn.tabIndex = checked ? 0 : -1;
      }
    }

    // Single-Tree Display Toggles (Desktop sidebar + Phone corner)
    setTextIfChanged(deskDisplayHeading, t.bars.displayHeading);
    setAttrIfChanged(deskDisplayGrid, 'aria-label', t.toggleGroupLabel);
    setAttrIfChanged(mobileSingleToggleGroup, 'aria-label', t.toggleGroupLabel);
    for (const key of SINGLE_TOGGLES) {
      const dBtn = deskToggleBtns.get(key);
      if (dBtn) {
        setTextIfChanged(dBtn, t.toggles[key]);
        setAttrIfChanged(dBtn, 'aria-pressed', String(state[key]));
      }
    }
    setTextIfChanged(mobileWireBtn, t.toggles.wireframe);
    setAttrIfChanged(mobileWireBtn, 'aria-pressed', String(state.wireframe));
    setTextIfChanged(mobileSpinBtn, t.toggles.spin);
    setAttrIfChanged(mobileSpinBtn, 'aria-pressed', String(state.spin));

    // Forest Elevation & LOD Tint (roving tabindex falls back to 8° when free-moving camera sets null)
    setAttrIfChanged(deskElevGroup, 'aria-label', t.elevationGroupLabel);
    setAttrIfChanged(mobileForestElevGroup, 'aria-label', t.elevationGroupLabel);
    const elevTabStop: ForestElevationPreset = state.forestElevationDeg ?? ELEVATIONS[0];
    for (const deg of ELEVATIONS) {
      const checked = state.forestElevationDeg === deg;
      const tabStop = elevTabStop === deg;
      const label = formatDeg(deg, lang);
      const dBtn = deskElevBtns.get(deg);
      if (dBtn) {
        setTextIfChanged(dBtn, label);
        setAttrIfChanged(dBtn, 'aria-checked', String(checked));
        dBtn.classList.toggle('is-active', checked);
        dBtn.tabIndex = tabStop ? 0 : -1;
      }
      const mBtn = mobileElevBtns.get(deg);
      if (mBtn) {
        setTextIfChanged(mBtn, label);
        setAttrIfChanged(mBtn, 'aria-checked', String(checked));
        mBtn.classList.toggle('is-active', checked);
        mBtn.tabIndex = tabStop ? 0 : -1;
      }
    }
    setTextIfChanged(deskLodTintBtn, t.toggles.lodColorTint);
    setAttrIfChanged(deskLodTintBtn, 'aria-pressed', String(state.lodColorTint));
    setTextIfChanged(mobileLodTintBtn, t.toggles.lodColorTint);
    setAttrIfChanged(mobileLodTintBtn, 'aria-pressed', String(state.lodColorTint));

    // Utility guide, lang & theme buttons
    const themeLabel = t.themeLabel(theme);
    const themeAria = t.themeAria(theme);
    setTextIfChanged(deskGuideBtn, t.actions.pipelineGuide);
    setTextIfChanged(deskLangBtn, t.switchLangLabel);
    setAttrIfChanged(deskLangBtn, 'aria-label', t.switchLangAria);
    setTextIfChanged(mobileLangBtn, t.switchLangLabel);
    setAttrIfChanged(mobileLangBtn, 'aria-label', t.switchLangAria);
    setTextIfChanged(deskThemeBtn, themeLabel);
    setAttrIfChanged(deskThemeBtn, 'aria-label', themeAria);
    setTextIfChanged(mobileThemeBtn, themeLabel);
    setAttrIfChanged(mobileThemeBtn, 'aria-label', themeAria);

    // Title & 1-sentence thesis (dynamic source triangle count!)
    setTextIfChanged(titleEl, isSingle ? t.titleSingle : t.titleForest);
    setTextIfChanged(
      thesisEl,
      isSingle
        ? t.thesisSingle(snapshot.sourceTriangleCount)
        : isNarrow
          ? t.thesisForestShort
          : t.thesisForest,
    );

    // Desktop 3-Step Visual Strip (1 -> 2 -> 3 in LTR, 1 <- 2 <- 3 in RTL)
    const arrowD = lang === 'fa' ? 'M15 10H5m4-4-4 4 4 4' : 'M5 10h10m-4-4 4 4-4 4';
    setAttrIfChanged(arrow1.path, 'd', arrowD);
    setAttrIfChanged(arrow2.path, 'd', arrowD);

    const isMeshActive = state.singleMethod === 'mesh';
    stepMeshBtn.classList.toggle('is-active', isMeshActive);
    setAttrIfChanged(stepMeshBtn, 'aria-current', isMeshActive ? 'true' : 'false');
    meshPreview.broadleaf.setAttribute(
      'display',
      state.species === 'broadleaf' ? 'inline' : 'none',
    );
    meshPreview.conifer.setAttribute('display', state.species === 'conifer' ? 'inline' : 'none');
    meshPreview.windswept.setAttribute(
      'display',
      state.species === 'windswept' ? 'inline' : 'none',
    );
    setTextIfChanged(stepMeshTitle, t.steps.meshTitle);
    setTextIfChanged(stepMeshStat, t.steps.meshStat(snapshot.sourceTriangleCount));
    setTextIfChanged(
      stepMeshCue,
      isMeshActive ? t.steps.meshActionActive : t.steps.meshActionIdle,
    );

    setTextIfChanged(stepAtlasTitle, t.steps.atlasTitle);
    setTextIfChanged(
      stepAtlasStat,
      t.steps.atlasStat(snapshot.view.azimuthDeg, snapshot.view.elevationDeg),
    );

    const activeShadedPct = getShadedPctForSingle(snapshot, state.singleMethod);
    const stepActiveTris =
      state.singleMethod === 'tangram' ? snapshot.tangramActiveTriangles : snapshot.activeTriangles;
    const stepIsFallback =
      state.singleMethod === 'tangram' ? snapshot.tangramFallbackActive : snapshot.cutoutFallback;
    setTextIfChanged(stepWasteTitle, isMeshActive ? t.steps.wasteTitleMesh : t.steps.wasteTitle);
    setTextIfChanged(
      stepWasteStat,
      t.steps.wasteStat(
        state.singleMethod,
        stepActiveTris,
        activeShadedPct,
        stepIsFallback,
      ),
    );

    // Single Tree Proof: 6-Row Interactive Comparison List
    if (isSingle) {
      proofCol.classList.remove('has-bench-results');
      setTextIfChanged(barsHeadMetric, t.bars.headingMetric);
      setTextIfChanged(barsMicroHint, isNarrow ? t.bars.microHintShort : t.bars.microHint);
      setAttrIfChanged(barsList, 'aria-label', t.methodGroupLabel);

      const floorPct = Math.max(0, Math.min(100, snapshot.currentShadedPct.treeFill));
      const floorFallbackReason: TangramFallbackReason = snapshot.tangramFallbackActive
        ? (snapshot.tangramFallbackReason === 'none' ? 'guard' : snapshot.tangramFallbackReason)
        : 'none';
      setTextIfChanged(floorNote, t.bars.floorNote(floorPct, floorFallbackReason));

      // On phone, show Tangram + active cutout (or Star when Tangram/Mesh is selected) -> 2 clean rows!
      const phoneSecondMethod: SingleMethodId =
        state.singleMethod === 'tangram' || state.singleMethod === 'mesh'
          ? 'star'
          : state.singleMethod;

      for (const method of SINGLE_METHODS) {
        const refs = barRows.get(method);
        if (!refs) continue;
        const rawPct = Math.max(0, getShadedPctForSingle(snapshot, method));
        const fillPct = Math.min(100, rawPct);
        const active = state.singleMethod === method;
        const showOnMobile = method === 'tangram' || method === phoneSecondMethod;

        refs.btn.classList.toggle('is-active', active);
        refs.btn.classList.toggle('is-secondary-mobile', !showOnMobile);
        setAttrIfChanged(refs.btn, 'aria-checked', String(active));
        refs.btn.tabIndex = active ? 0 : -1;
        setTextIfChanged(
          refs.name,
          t.singleBarName(
            method,
            snapshot.sourceTriangleCount,
            snapshot.tangramActiveTriangles,
            method === 'tangram' ? snapshot.tangramFallbackActive : false,
          ),
        );
        setTextIfChanged(refs.metric, formatPct(rawPct, lang));
        refs.fill.style.width = `${fillPct.toFixed(1)}%`;
        refs.floorTick.style.insetInlineStart = `${floorPct.toFixed(1)}%`;
        refs.floorTick.hidden = method === 'mesh';
      }
    } else {
      // Forest Proof (Triangle count shown ONCE!)
      const fs = snapshot.forestStats;
      const hasCollapsedTris = fs.activeTriangles < fs.submittedTriangles;
      setTextIfChanged(forestHeroTris, t.forest.heroTris(fs.activeTriangles, hasCollapsedTris));
      setTextIfChanged(
        forestSplitLine,
        isNarrow
          ? t.forest.splitLineCompact(fs.midCount, fs.farCount)
          : t.forest.splitLine(fs.visibleCount, fs.treeCount, fs.midCount, fs.farCount, fs.drawCalls),
      );
      const hasTiming = fs.liveMs > 0;
      forestTimingText.hidden = !hasTiming;
      if (hasTiming) {
        setTextIfChanged(
          forestTimingText,
          fs.timingKind === 'gpu-query'
            ? t.forest.timingGpu(fs.liveMs)
            : t.forest.timingFrame(fs.liveMs),
        );
      }
      forestSwBadge.hidden = !fs.isSoftwareRenderer;
      if (fs.isSoftwareRenderer) {
        setTextIfChanged(
          forestSwBadge,
          isNarrow ? t.forest.softwareBadgeShort : t.forest.softwareBadge,
        );
      }
      forestTimingRow.hidden = !hasTiming && !fs.isSoftwareRenderer;

      benchBtn.classList.toggle('is-running', snapshot.benchmarkRunning);
      setTextIfChanged(
        benchBtn,
        snapshot.benchmarkRunning
          ? t.forest.cancelBenchmark(snapshot.benchmarkProgress * 100)
          : isNarrow
            ? t.forest.runBenchmarkShort
            : t.forest.runBenchmark,
      );
      progressTrack.hidden = !snapshot.benchmarkRunning;
      if (snapshot.benchmarkRunning) {
        progressFill.style.width = `${Math.round(snapshot.benchmarkProgress * 100)}%`;
      }

      renderBenchmarkTable(snapshot, snapshot.benchmarkReport);
    }

    // Mobile Footer Action Buttons
    setTextIfChanged(openDiagnosticsBtn, t.actions.diagnosticsOpen);
    setTextIfChanged(
      openPipelineBtn,
      isNarrow ? t.actions.pipelineGuideShort : t.actions.pipelineGuide,
    );

    // Update modal sheets content
    sheets.update(snapshot, lang);
  }

  // Sync initial hash mode and populate ARIA/active states BEFORE mounting DOM
  // so no 140ms selection transition fires on initial paint.
  if (initialHash.modeOverride && engine.getState().sceneMode !== initialHash.modeOverride) {
    engine.setSceneMode(initialHash.modeOverride);
  }
  shell.classList.add('is-mounting');
  render(engine.getSnapshot());

  // Assemble DOM so #viewport-host has real layout dimensions
  shell.append(mobileTopbar, stage, mobileMethodBar, proofCol);
  root.append(shell, sheets.root);

  // Attach live diagnostic canvases once
  engine.attachDiagnostics({
    atlas: atlasCanvas,
    cutout: cutoutCanvas,
    waste: wasteCanvas,
  });

  // Size WebGL canvas and refresh live snapshot metrics (forest stats & treeFill)
  engine.resize();
  if (activeSheet !== 'none') {
    sheets.setOpen(activeSheet);
  }
  render(engine.getSnapshot());

  let mountRafId: number | null = requestAnimationFrame(() => {
    mountRafId = null;
    if (!disposed) {
      shell.classList.remove('is-mounting');
    }
  });

  // Subscribe to engine snapshots: render any EngineState or benchmark change immediately;
  // keep the 2.65s initial hold and 2.6s throttle strictly for unchanged-state idle ticks.
  const unsubscribeEngine = engine.subscribe((snapshot) => {
    if (disposed) return;
    const now = performance.now();
    const benchChanged =
      getBenchSignature(snapshot) !== lastBenchSignature
      || snapshot.benchmarkReport !== lastBenchmarkReport;
    const stateChanged = hasEngineStateChanged(lastState, snapshot.state);
    const tangramTrisChanged = snapshot.tangramActiveTriangles !== lastTangramActiveTriangles;
    const fallbackChanged =
      snapshot.tangramFallbackActive !== lastTangramFallbackActive
      || snapshot.tangramFallbackReason !== lastTangramFallbackReason;

    const immediateUpdate =
      pointerDownOnStage
      || heldStageNavKeys.size > 0
      || now - lastUserActionAt < USER_ACTIVE_WINDOW_MS
      || stateChanged
      || benchChanged
      || (snapshot.state.sceneMode === 'single'
        && (snapshot.state.singleMethod === 'strips' || snapshot.state.singleMethod === 'far1')
        && snapshot.activeTriangles !== lastActiveTriangles)
      || tangramTrisChanged
      || fallbackChanged;

    if (immediateUpdate) {
      lastPassiveRenderAt = now;
      render(snapshot);
      return;
    }

    if (now < holdUntil) {
      return;
    }

    if (now - lastPassiveRenderAt >= PASSIVE_THROTTLE_MS) {
      lastPassiveRenderAt = now;
      render(snapshot);
    }
  });

  // Keep WebGL viewport tightly synced with stage dimensions
  let resizeObserver: ResizeObserver | null = null;
  if (typeof ResizeObserver !== 'undefined') {
    resizeObserver = new ResizeObserver(() => {
      if (!disposed) {
        engine.resize();
      }
    });
    resizeObserver.observe(stage);
  }
  scheduleResize();

  return function dispose(): void {
    if (disposed) return;
    disposed = true;
    uiEvents.abort();
    if (pendingRafId !== null) {
      cancelAnimationFrame(pendingRafId);
      pendingRafId = null;
    }
    if (mountRafId !== null) {
      cancelAnimationFrame(mountRafId);
      mountRafId = null;
    }
    unsubscribeEngine();
    resizeObserver?.disconnect();
    resizeObserver = null;
    heldStageNavKeys.clear();
    viewportHost.removeEventListener('pointerdown', onStagePointerDown);
    viewportHost.removeEventListener('wheel', onStageWheel);
    viewportHost.removeEventListener('keydown', onStageKeyDown);
    viewportHost.removeEventListener('focusout', clearHeldStageNavKeys);
    window.removeEventListener('pointerup', onWindowPointerUp);
    window.removeEventListener('keyup', onWindowKeyUp);
    window.removeEventListener('blur', clearHeldStageNavKeys);
    window.removeEventListener('hashchange', onHashChange);
    window.removeEventListener('resize', onWindowResize);
    colorSchemeMedia?.removeEventListener?.('change', onColorSchemeChange);
    sheets.dispose();
    sheets.root.remove();
    if (viewportHost.parentElement === stage) {
      root.appendChild(viewportHost);
    }
    shell.remove();
  };
}
