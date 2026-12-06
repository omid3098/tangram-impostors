import type { EngineSnapshot, LanguageId } from '../core/types';
import {
  DEFAULT_FAR_LUT_BYTES,
  DEFAULT_TANGRAM_LUT_BYTES,
  formatInt,
  getStrings,
} from './i18n';

export type ActiveSheet = 'none' | 'pipeline' | 'diagnostics';

export interface DiagnosticMountHosts {
  atlasHost: HTMLElement;
  wasteHost: HTMLElement;
}

export interface DiagnosticCanvasSet {
  atlas: HTMLCanvasElement;
  cutout: HTMLCanvasElement;
  waste: HTMLCanvasElement;
}

export interface SheetController {
  root: HTMLElement;
  setOpen(sheet: ActiveSheet): void;
  update(snapshot: EngineSnapshot, lang: LanguageId): void;
  getOpen(): ActiveSheet;
  dispose(): void;
}

function setTextIfChanged(el: Element, value: string): void {
  if (el.textContent !== value) {
    el.textContent = value;
  }
}

export function createSheets(options: {
  background: HTMLElement;
  diagnosticHome: DiagnosticMountHosts;
  diagnosticCanvases: DiagnosticCanvasSet;
  onClose: () => void;
}): SheetController {
  const { background, diagnosticHome, diagnosticCanvases, onClose } = options;

  const backdrop = document.createElement('div');
  backdrop.className = 'sheet-backdrop';
  backdrop.hidden = true;

  const dialog = document.createElement('section');
  dialog.className = 'sheet-dialog';
  dialog.setAttribute('role', 'dialog');
  dialog.setAttribute('aria-modal', 'true');
  dialog.setAttribute('aria-labelledby', 'sheet-heading');
  dialog.tabIndex = -1;

  const header = document.createElement('header');
  header.className = 'sheet-header';

  const heading = document.createElement('h2');
  heading.id = 'sheet-heading';
  heading.className = 'sheet-title';

  const closeBtn = document.createElement('button');
  closeBtn.type = 'button';
  closeBtn.className = 'sheet-close-btn';
  closeBtn.addEventListener('click', onClose);

  header.append(heading, closeBtn);

  const body = document.createElement('div');
  body.className = 'sheet-body';
  body.setAttribute('data-scroll', 'list');

  // --- Pipeline content container ---
  const pipelinePanel = document.createElement('div');
  pipelinePanel.className = 'sheet-panel';

  const pipeIntro = document.createElement('p');
  pipeIntro.className = 'sheet-prose';

  const stepsSection = document.createElement('section');
  stepsSection.className = 'sheet-section';
  const stepsTitle = document.createElement('h3');
  stepsTitle.className = 'sheet-subheading';
  const stepsList = document.createElement('ol');
  stepsList.className = 'sheet-steps';
  const stepItems = [0, 1, 2].map(() => {
    const li = document.createElement('li');
    li.className = 'sheet-step-item';
    stepsList.appendChild(li);
    return li;
  });
  stepsSection.append(stepsTitle, stepsList);

  const assetsSection = document.createElement('section');
  assetsSection.className = 'sheet-section';
  const assetsTitle = document.createElement('h3');
  assetsTitle.className = 'sheet-subheading';

  const assetTable = document.createElement('table');
  assetTable.className = 'sheet-table';
  const thead = document.createElement('thead');
  const headRow = document.createElement('tr');
  const thAsset = document.createElement('th');
  const thSpec = document.createElement('th');
  const thSize = document.createElement('th');
  headRow.append(thAsset, thSpec, thSize);
  thead.appendChild(headRow);

  const tbody = document.createElement('tbody');
  const makeAssetRow = () => {
    const tr = document.createElement('tr');
    const c1 = document.createElement('td');
    c1.className = 'sheet-table-name';
    const c2 = document.createElement('td');
    const c3 = document.createElement('td');
    c3.className = 'tabular sheet-table-size';
    tr.append(c1, c2, c3);
    tbody.appendChild(tr);
    return [c1, c2, c3] as const;
  };
  const rowAlbedo = makeAssetRow();
  const rowNormal = makeAssetRow();
  const rowLut = makeAssetRow();
  const rowMeshes = makeAssetRow();
  assetTable.append(thead, tbody);
  assetsSection.append(assetsTitle, assetTable);

  const coverageSection = document.createElement('section');
  coverageSection.className = 'sheet-section';
  const coverageTitle = document.createElement('h3');
  coverageTitle.className = 'sheet-subheading';
  const coverageLead = document.createElement('p');
  coverageLead.className = 'sheet-prose';

  const cutoffGrid = document.createElement('ul');
  cutoffGrid.className = 'cutoff-list';
  const cutoffTangram = document.createElement('li');
  cutoffTangram.className = 'cutoff-pill is-accent';
  const cutoffFar = document.createElement('li');
  cutoffFar.className = 'cutoff-pill';
  const cutoffStar = document.createElement('li');
  cutoffStar.className = 'cutoff-pill';
  const cutoffStrips = document.createElement('li');
  cutoffStrips.className = 'cutoff-pill';
  cutoffGrid.append(cutoffTangram, cutoffFar, cutoffStar, cutoffStrips);

  const qualityMarginEl = document.createElement('p');
  qualityMarginEl.className = 'quality-margin-bar tabular';
  qualityMarginEl.hidden = true;

  const limitsSection = document.createElement('section');
  limitsSection.className = 'sheet-section';
  const limitsTitle = document.createElement('h3');
  limitsTitle.className = 'sheet-subheading';
  const limitsList = document.createElement('ul');
  limitsList.className = 'sheet-limits';
  const limitItems = [0, 1, 2].map(() => {
    const li = document.createElement('li');
    li.className = 'sheet-limit-item';
    limitsList.appendChild(li);
    return li;
  });
  limitsSection.append(limitsTitle, limitsList);

  coverageSection.append(coverageTitle, coverageLead, cutoffGrid, qualityMarginEl);
  pipelinePanel.append(pipeIntro, stepsSection, assetsSection, coverageSection, limitsSection);

  // --- Diagnostics content container (compact horizontal rows on BOTH desktop & phone) ---
  const diagPanel = document.createElement('div');
  diagPanel.className = 'sheet-panel';
  diagPanel.hidden = true;

  const diagReadout = document.createElement('p');
  diagReadout.className = 'diag-sheet-readout tabular';

  const diagList = document.createElement('div');
  diagList.className = 'diag-sheet-list';

  const makeDiagRow = () => {
    const block = document.createElement('div');
    block.className = 'diag-sheet-item';
    const slot = document.createElement('div');
    slot.className = 'diag-sheet-slot';
    const textCol = document.createElement('div');
    textCol.className = 'diag-sheet-copy';
    const title = document.createElement('h3');
    title.className = 'diag-sheet-title';
    const desc = document.createElement('p');
    desc.className = 'sheet-prose';
    textCol.append(title, desc);
    block.append(slot, textCol);
    diagList.appendChild(block);
    return { slot, title, desc };
  };

  const diagAtlasRow = makeDiagRow();
  const diagAtlasStat = document.createElement('span');
  diagAtlasStat.className = 'step-stat tabular';
  diagAtlasRow.title.after(diagAtlasStat);
  const diagCutoutRow = makeDiagRow();
  const diagWasteRow = makeDiagRow();

  // Cutout canvas lives permanently inside row 2 of the diagnostics sheet
  diagCutoutRow.slot.appendChild(diagnosticCanvases.cutout);

  diagPanel.append(diagReadout, diagList);

  body.append(pipelinePanel, diagPanel);
  dialog.append(header, body);
  backdrop.appendChild(dialog);

  let activeSheet: ActiveSheet = 'none';
  let lastLang: LanguageId = 'fa';
  let lastSnapshot: EngineSnapshot | null = null;

  const onBackdropClick = (e: MouseEvent) => {
    if (e.target === backdrop) {
      onClose();
    }
  };

  const onKeyDown = (e: KeyboardEvent) => {
    if (e.key === 'Escape' && activeSheet !== 'none') {
      e.preventDefault();
      onClose();
    }
  };

  backdrop.addEventListener('click', onBackdropClick);
  window.addEventListener('keydown', onKeyDown);

  function parkDiagnosticsInHome(): void {
    diagnosticHome.atlasHost.appendChild(diagnosticCanvases.atlas);
    diagnosticHome.wasteHost.appendChild(diagnosticCanvases.waste);
  }

  function mountDiagnosticsInSheet(): void {
    diagAtlasRow.slot.appendChild(diagnosticCanvases.atlas);
    diagWasteRow.slot.appendChild(diagnosticCanvases.waste);
  }

  function render(): void {
    const snap = lastSnapshot;
    const t = getStrings(lastLang, snap?.lutBytes.tangram, snap?.lutBytes.far);
    setTextIfChanged(closeBtn, t.actions.close);

    if (activeSheet === 'pipeline') {
      setTextIfChanged(heading, t.pipeline.title);
    } else if (activeSheet === 'diagnostics') {
      setTextIfChanged(heading, t.diagnostics.sheetTitle);
    }

    // Pipeline copy & metrics
    setTextIfChanged(pipeIntro, t.pipeline.intro);
    setTextIfChanged(stepsTitle, t.pipeline.stepsHeading);
    t.pipeline.steps.forEach((step, idx) => {
      const item = stepItems[idx];
      if (item) setTextIfChanged(item, step);
    });

    setTextIfChanged(assetsTitle, t.pipeline.assetsHeading);
    setTextIfChanged(thAsset, t.pipeline.colAsset);
    setTextIfChanged(thSpec, t.pipeline.colSpec);
    setTextIfChanged(thSize, t.pipeline.colSize);

    setTextIfChanged(rowAlbedo[0], t.pipeline.assetAlbedo);
    setTextIfChanged(rowAlbedo[1], t.pipeline.assetAlbedoSpec);
    setTextIfChanged(rowAlbedo[2], t.pipeline.assetAlbedoSize);

    setTextIfChanged(rowNormal[0], t.pipeline.assetNormal);
    setTextIfChanged(rowNormal[1], t.pipeline.assetNormalSpec);
    setTextIfChanged(rowNormal[2], t.pipeline.assetNormalSize);

    const tangramBytes = snap ? snap.lutBytes.tangram : DEFAULT_TANGRAM_LUT_BYTES;
    const farBytes = snap ? snap.lutBytes.far : DEFAULT_FAR_LUT_BYTES;
    const sourceTris = snap ? snap.sourceTriangleCount : 5274;

    setTextIfChanged(rowLut[0], t.pipeline.assetTangramLut);
    setTextIfChanged(rowLut[1], t.pipeline.assetTangramLutSpec);
    setTextIfChanged(rowLut[2], t.pipeline.assetTangramLutSize(tangramBytes, farBytes));

    setTextIfChanged(rowMeshes[0], t.pipeline.assetMeshes);
    setTextIfChanged(rowMeshes[1], t.pipeline.assetMeshesSpec(sourceTris));
    setTextIfChanged(rowMeshes[2], t.pipeline.assetMeshesSize);

    setTextIfChanged(coverageTitle, t.pipeline.coverageHeading);
    const cov = snap?.coverage;
    const quality = snap?.cutoutQuality ?? snap?.tangramQuality;
    const tangram6Cut = cov?.tangram6CutoffPx ?? 0;
    const far1Cut = cov?.tangramFar1CutoffPx ?? 0;
    setTextIfChanged(
      coverageLead,
      t.pipeline.coverageLead(
        cov?.testedViews ?? 64,
        cov?.blendedOnly ?? false,
        tangram6Cut,
        far1Cut,
        cov?.totalOpaqueReferencePx ?? 0,
        quality?.certifiedModes,
      ),
    );
    cutoffTangram.classList.toggle('is-accent', tangram6Cut === 0);
    setTextIfChanged(
      cutoffTangram,
      t.pipeline.cutoffRow(t.pipeline.cutoffTangramLabel, tangram6Cut),
    );
    setTextIfChanged(
      cutoffFar,
      t.pipeline.cutoffRow(t.singleBarName('far1', sourceTris), far1Cut),
    );
    setTextIfChanged(
      cutoffStar,
      t.pipeline.cutoffRow(t.singleBarName('star', sourceTris), cov?.star16CutoffPx ?? 0),
    );
    setTextIfChanged(
      cutoffStrips,
      t.pipeline.cutoffRow(t.singleBarName('strips', sourceTris), cov?.strips16CutoffPx ?? 0),
    );

    if (snap?.tangramFallbackActive) {
      qualityMarginEl.hidden = false;
      qualityMarginEl.classList.remove('is-accent');
      setTextIfChanged(
        qualityMarginEl,
        t.pipeline.qualityFallback(snap.tangramFallbackReason),
      );
    } else {
      const hasQuality = Boolean(quality && quality.totalRows > 0);
      qualityMarginEl.hidden = !hasQuality;
      if (quality && hasQuality) {
        qualityMarginEl.classList.toggle('is-accent', quality.sliverCount === 0);
        setTextIfChanged(qualityMarginEl, t.pipeline.qualityMargin(quality));
      }
    }

    setTextIfChanged(limitsTitle, t.pipeline.limitsHeading);
    t.pipeline.limits.forEach((line, idx) => {
      const item = limitItems[idx];
      if (item) setTextIfChanged(item, line);
    });

    // Diagnostics sheet copy & live method-aware readout
    const methodKey = snap?.state.singleMethod ?? 'tangram';
    const isTangram = methodKey === 'tangram';
    const methodActiveTris = isTangram
      ? (snap?.tangramActiveTriangles ?? snap?.activeTriangles)
      : snap?.activeTriangles;
    const methodFallback = isTangram
      ? Boolean(snap?.tangramFallbackActive)
      : Boolean(snap?.cutoutFallback);
    const tangramReason = isTangram ? snap?.tangramFallbackReason : undefined;

    setTextIfChanged(diagAtlasRow.title, t.diagnostics.atlas);
    setTextIfChanged(diagCutoutRow.title, t.diagnostics.cutout);
    setTextIfChanged(diagWasteRow.title, t.diagnostics.waste);

    setTextIfChanged(diagAtlasRow.desc, t.diagnostics.atlasDesc);
    if (snap) {
      diagAtlasStat.hidden = false;
      setTextIfChanged(
        diagAtlasStat,
        t.steps.atlasStat(snap.view.azimuthDeg, snap.view.elevationDeg),
      );
    } else {
      diagAtlasStat.hidden = true;
    }
    setTextIfChanged(
      diagCutoutRow.desc,
      t.diagnostics.cutoutDesc(
        methodKey,
        sourceTris,
        methodActiveTris,
        methodFallback,
        tangramReason,
      ),
    );
    setTextIfChanged(diagWasteRow.desc, t.diagnostics.wasteDesc(methodKey));

    if (snap) {
      const activePct =
        methodKey === 'tangram'
          ? snap.currentShadedPct.tangram6
          : methodKey === 'far1'
            ? snap.currentShadedPct.far1
            : methodKey === 'star'
              ? snap.currentShadedPct.star16
              : methodKey === 'strips'
                ? snap.currentShadedPct.strips16
                : methodKey === 'card'
                  ? snap.currentShadedPct.card2
                  : snap.currentShadedPct.treeFill;
      setTextIfChanged(
        diagReadout,
        t.diagnostics.cameraReadout(
          snap.view.elevationDeg,
          methodActiveTris ?? snap.activeTriangles,
          activePct,
          snap.currentShadedPct.treeFill,
          isTangram,
          methodFallback,
        ),
      );
    } else {
      setTextIfChanged(diagReadout, formatInt(0, lastLang));
    }
  }

  function setOpen(next: ActiveSheet): void {
    const prev = activeSheet;
    activeSheet = next;
    background.inert = next !== 'none';

    if (next === 'none') {
      if (prev === 'diagnostics') {
        parkDiagnosticsInHome();
      }
      dialog.classList.remove('is-pipeline');
      backdrop.hidden = true;
      pipelinePanel.hidden = true;
      diagPanel.hidden = true;
      return;
    }

    dialog.classList.toggle('is-pipeline', next === 'pipeline');

    if (next === 'diagnostics') {
      mountDiagnosticsInSheet();
      pipelinePanel.hidden = true;
      diagPanel.hidden = false;
    } else {
      if (prev === 'diagnostics') {
        parkDiagnosticsInHome();
      }
      pipelinePanel.hidden = false;
      diagPanel.hidden = true;
    }

    backdrop.hidden = false;
    body.scrollTop = 0;
    render();
    closeBtn.focus({ preventScroll: true });
  }

  function update(snapshot: EngineSnapshot, lang: LanguageId): void {
    lastSnapshot = snapshot;
    lastLang = lang;
    render();
  }

  function dispose(): void {
    if (activeSheet === 'diagnostics') {
      parkDiagnosticsInHome();
    }
    background.inert = false;
    closeBtn.removeEventListener('click', onClose);
    backdrop.removeEventListener('click', onBackdropClick);
    window.removeEventListener('keydown', onKeyDown);
  }

  return {
    root: backdrop,
    setOpen,
    update,
    getOpen: () => activeSheet,
    dispose,
  };
}
