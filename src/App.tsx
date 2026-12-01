// Copyright (C) 2026 huangdihd
// SPDX-License-Identifier: GPL-3.0-or-later
// Part of Differentiable. Full terms in LICENSE at the repository root.
import { Suspense, lazy, useEffect, useMemo, useRef, useState, type CSSProperties } from 'react';
import {
  computationIdentity,
  expandComponentSubgraph,
  type GraphEndpoint,
  type GraphJSON,
  type GraphNode,
} from './engine/graph';
import {
  applyResult,
  acknowledgeObservation,
  type CircuitLevel,
  levelOutputShapes,
  type Level,
  type LevelResult,
  type Progress,
} from './engine/levels';
import { componentOperators, parseExpression } from './engine/expression';
import { levelTracker } from './analytics';
import { buildPlayerRegistry, availableComponents } from './levels/registry';
import {
  CHAPTERS,
  SANDBOX_CHAPTER,
  catalog,
  entryFor,
  gameLevels,
  resumeEntry,
} from './levels/catalog';
import {
  connectionError,
  createEditorState,
  editorReducer,
  type EditorCommand,
} from './editor/state';
import {
  createTranslator,
  translate,
  translateDiagnostic,
  translateValueName,
  formatNumber,
  locales,
  localeNames,
  type Locale,
} from './i18n';
import { WorkerClient, WorkerClientError } from './worker/client';
import type { WorkerError } from './worker/protocol';
import type { TrainingReport, TrainingStepTrace } from './engine/training';
import Canvas, {
  nonfiniteKind,
  position,
  shapeText,
  signal,
  type CanvasHandle,
  type NodeValue,
} from './ui/Canvas';
import { Random } from './engine/random';
import Properties, { defaults } from './ui/Properties';
import LossChart from './ui/LossChart';
import DataPlot, { type PlotData } from './ui/DataPlot';
import SequenceTry from './ui/SequenceTry';
import { sequenceProbe } from './levels/sequence-probe';
import DatasetCard from './ui/DatasetCard';
import { VOCAB } from './levels/corpus';
import { caseInputs, fullValues } from './ui/tensor-values';
import { diagnosticNode, graphDiagnostic } from './ui/diagnostic';
import { formatValue } from './ui/format-value';
import TensorGrid from './ui/TensorGrid';
import { FixedWindowLimitLesson } from './ui/FixedWindowLimitLesson';
import { PrimerLesson, isPrimerLesson } from './ui/primer/PrimerLesson';
import { PlayerRnnComparison } from './ui/PlayerRnnComparison';
import GradientView from './ui/GradientView';
import type { BackwardGraph, BackwardTrace } from './engine/backward-graph';
import {
  expectedOutputs,
  matchesExpected,
  offIndices,
  type ExpectedValue,
} from './ui/expected-output';
import FunctionPlot from './ui/FunctionPlot';
import SecantPlot from './ui/SecantPlot';
import GradientSurfacePlot from './ui/GradientSurfacePlot';
import LossLandscapePlot from './ui/LossLandscapePlot';
import SelectedNodeIO, { selectedNodePorts, type SelectedPortProbe } from './ui/SelectedNodeIO';
import { gradientSurfaceInputs, plottedInput } from './ui/function-plot';
import {
  NODE_W,
  SYMBOLS,
  nodePorts,
  symbolOf,
  categoryOf,
  freeSpot,
  layoutGraph,
  nodeHeight,
} from './ui/graph-geometry';
import { TrainingLoop } from './ui/TrainingLoop';
import { ComponentPalette } from './ui/ComponentPalette';
import TensorTransformView, { tensorTransformKind } from './ui/TensorTransformView';
import { Coach } from './ui/Coach';
import {
  STORAGE_VERSION,
  collectProgressSaveExport,
  createInitialProgress,
  downloadProgressSaveExport,
  isAutodiffUnlocked,
  isExpressionUnlocked,
  loadProgressWithMigration,
  loadLanguage,
  progressSaveExportFilename,
  saveSave,
  serializeProgressSaveExport,
  createThrottledSave,
  isGraphJSON,
} from './storage';
import {
  dismissBackendFallbackDialog,
  isBackendFallbackDialogDismissed,
} from './backend-fallback-dialog';
import './ui/theme.css';
import { MusicToggle } from './ui/MusicToggle';
import { SfxToggle } from './ui/SfxToggle';
import { ReportProblemButton, reportingEnabled } from './ui/ReportProblem';
import { sfx, type SfxName } from './audio/sfx';
import { MathText } from './ui/MathText';
import { TemporalBenchmarkEvidence } from './ui/TemporalBenchmarkEvidence';
import { LevelFigure } from './ui/LevelFigure';
import { levelPapers } from './levels/papers';
import { levelLearningResources } from './levels/learning-resources';
import { testCaseLocation } from './ui/test-case-location';
import {
  componentSeenKey,
  initializeSeenComponents,
  isNewComponent,
  newlyIntroducedComponents,
} from './ui/new-components';
import './ui/layout.css';
import { SandboxScreen, download, readFile, type SandboxEditorSlot } from './ui/Sandbox';
import { MyComponents } from './ui/MyComponents';
import FloatingInspector from './ui/FloatingInspector';
import { PackageDialog, type PackageChoice } from './ui/PackageDialog';
import SelectHint, { readSelectHintSeen, writeSelectHintSeen } from './ui/SelectHint';
import {
  addComponent,
  applyPackage,
  componentUsage,
  exportComponents,
  findComponent,
  importComponents,
  isCustomComponent,
  libraryOf,
  parseComponentsFile,
  planPackage,
  removeComponent,
  renameComponent,
  ungroupInstance,
  uniqueComponentName,
  type PackagePlan,
} from './sandbox/components';
import {
  SandboxCharts,
  SandboxSettings,
  SandboxTransport,
  type SandboxTrainProps,
} from './ui/SandboxTrain';
import { isSandboxUnlocked, sandboxSlots } from './sandbox/slots';

type T = ReturnType<typeof createTranslator>;
type HomeReturn = { chapter: number; levelId?: string };

// Dev server only: the condition is a build-time constant, so production drops the import.
const DevMenu = import.meta.env.DEV ? lazy(() => import('./dev/DevMenu')) : undefined;

export default function App() {
  const [save, setSave] = useState(() => ({
    progress: createInitialProgress(),
    settings: { language: loadLanguage() },
  }));
  const storageReady = useRef(false);
  const [saveFailed, setSaveFailed] = useState(false);
  const saver = useMemo(
    () =>
      createThrottledSave((value: { progress: Progress; settings: { language: Locale } }) => {
        if (!storageReady.current) return false;
        const saved = saveSave({ version: STORAGE_VERSION, ...value });
        setSaveFailed(!saved);
        return saved;
      }, 400),
    [],
  );
  const [loaded, setLoaded] = useState(false);
  const [level, setLevel] = useState<Level>();
  const [showPlayerComparison, setShowPlayerComparison] = useState(false);
  const [sandboxOpen, setSandboxOpen] = useState(false);
  /** Where the player was when they last left for the level list, so Home reopens there. */
  const [returnTo, setReturnTo] = useState<HomeReturn>();
  const openLevel = (next?: Level) => {
    if (!next) {
      if (sandboxOpen) setReturnTo({ chapter: SANDBOX_CHAPTER });
      else if (level) setReturnTo({ chapter: entryFor(level).chapter, levelId: level.id });
    }
    setShowPlayerComparison(false);
    setSandboxOpen(false);
    setLevel(next);
  };
  const [backend, setBackend] = useState<'pending' | 'cpu' | 'webgpu'>('pending');
  const [failure, setFailure] = useState<WorkerError>();
  const [progressLoadError, setProgressLoadError] = useState<unknown>();
  const [saveExportNotice, setSaveExportNotice] = useState<'copied' | 'copy_failed' | null>(null);
  const [fallback, setFallback] = useState(false);
  const [fallbackDialog, setFallbackDialog] = useState(false);
  const [revoked, setRevoked] = useState<string[]>([]);
  const client = useRef<WorkerClient>(null);
  /** Back to the level list from anywhere; leaving the sandbox also clears its worker state. */
  const goHome = () => {
    if (sandboxOpen) void client.current?.setSandbox(null).catch(() => undefined);
    openLevel();
  };
  const revision = useRef(0);
  const t = createTranslator(save.settings.language);
  useEffect(() => {
    const c = new WorkerClient();
    client.current = c;
    let active = true;
    storageReady.current = false;
    setLoaded(false);
    saver.cancel();
    loadProgressWithMigration(gameLevels, undefined, setRevoked, () => active)
      .catch((error: unknown) => {
        if (active) {
          saver.cancel();
          setProgressLoadError(error);
          setFailure({ key: 'storage.progress_load_failed', params: {} });
        }
        return undefined;
      })
      .then(async (progress) => {
        if (!active || !progress) return undefined;
        setSave((s) => ({ ...s, progress }));
        storageReady.current = true;
        setLoaded(true);
        return c.init();
      })
      .then((r) => {
        if (!active || !r) return;
        setBackend(r.backend);
        const fellBack = !!r.fallback;
        setFallback(fellBack);
        if (fellBack && !isBackendFallbackDialogDismissed()) setFallbackDialog(true);
      })
      .catch((e) => setFailure(e.detail ?? { key: 'worker.transport_error', params: {} }));
    return () => {
      active = false;
      saver.flush();
      storageReady.current = false;
      saver.cancel();
      c.dispose();
    };
  }, [saver]);
  useEffect(() => {
    document.documentElement.lang = save.settings.language;
    document.title = level ? `${t(level.titleKey)} · ${t('app.title')}` : t('app.title');
    if (loaded) saver.schedule(save);
  }, [save, saver, level, loaded]);
  useEffect(() => {
    const flush = () => saver.flush();
    const beforeUnload = (event: BeforeUnloadEvent) => {
      if (saver.flush()) return;
      event.preventDefault();
      event.returnValue = '';
    };
    window.addEventListener('beforeunload', beforeUnload);
    window.addEventListener('pagehide', flush);
    return () => {
      flush();
      window.removeEventListener('beforeunload', beforeUnload);
      window.removeEventListener('pagehide', flush);
    };
  }, [saver]);
  const [phone, setPhone] = useState(isPhone);
  const progress = (p: Progress) => setSave((s) => ({ ...s, progress: p }));
  const entry = level && entryFor(level);
  const exportRawProgress = () => {
    const payload = collectProgressSaveExport(undefined, progressLoadError, {
      commit: __BUILD_SHA__,
    });
    downloadProgressSaveExport(payload, progressSaveExportFilename());
  };
  const copyRawProgress = async () => {
    try {
      const payload = collectProgressSaveExport(undefined, progressLoadError, {
        commit: __BUILD_SHA__,
      });
      await navigator.clipboard.writeText(serializeProgressSaveExport(payload));
      setSaveExportNotice('copied');
    } catch {
      setSaveExportNotice('copy_failed');
    }
  };
  if (phone)
    return (
      <main className="phone-gate blueprint-bg">
        <div className="phone-gate-card">
          <span className="brand-mark">∂</span>
          <h1>{t('phone.title')}</h1>
          <p>{t('phone.body')}</p>
          <p className="phone-gate-url">{window.location.host}</p>
          <button onClick={() => setPhone(false)}>{t('phone.anyway')}</button>
        </div>
      </main>
    );
  return (
    <div className="app">
      <header className="topbar">
        <button className="brand" onClick={goHome}>
          <span className="brand-mark">∂</span>
          {t('app.title')}
        </button>
        <span className="tag demo-tag" title={t('home.demoNote')}>
          DEMO
        </span>
        {(level || sandboxOpen) && (
          <button
            type="button"
            className="btn btn-small topbar-back"
            onClick={goHome}
            title={t('ui.levels')}
          >
            ← {t('ui.back')}
          </button>
        )}
        <span className="crumb">
          {sandboxOpen ? (
            <b>{t('sandbox.title')}</b>
          ) : entry ? (
            <>
              {t('ui.chapterNamed', { n: entry.chapter, name: t(`chapter.${entry.chapter}`) })} /{' '}
              <b>
                {entry.code} {t(entry.level.titleKey)}
              </b>
            </>
          ) : (
            t('ui.levels')
          )}
        </span>
        <span className="spacer" />
        <span
          className={`tag ${backend === 'webgpu' ? 'tag-accent' : ''}`}
          title={fallback ? t('ui.backendFallback') : undefined}
        >
          {t(`backend.${backend}`)}
        </span>
        {reportingEnabled() && (
          <ReportProblemButton
            t={t}
            backend={backend}
            level={entry ? { id: entry.level.id, code: entry.code } : undefined}
          />
        )}
        <SfxToggle t={t} />
        <MusicToggle t={t} chapter={entry?.chapter ?? 0} />
        <select
          className="field lang-select"
          aria-label={t('ui.language')}
          value={save.settings.language}
          onChange={(e) =>
            setSave((s) => ({ ...s, settings: { language: e.target.value as Locale } }))
          }
        >
          {Object.keys(locales).map((l) => (
            <option key={l} value={l}>
              {localeNames[l as Locale]}
            </option>
          ))}
        </select>
      </header>
      {(failure || saveFailed) && (
        <div className="status status-fail banner" role="alert">
          {failure && <p>{translateDiagnostic(save.settings.language, failure)}</p>}
          {saveFailed && (
            <p>
              {t('storage.progress_save_failed')}{' '}
              <button type="button" className="btn" onClick={() => saver.flush()}>
                {t('storage.retry_save')}
              </button>
            </p>
          )}
        </div>
      )}
      {fallbackDialog && (
        <BackendFallbackDialog
          t={t}
          onContinue={() => setFallbackDialog(false)}
          onDontShowAgain={() => {
            dismissBackendFallbackDialog();
            setFallbackDialog(false);
          }}
        />
      )}
      {!loaded ? (
        <main className="home blueprint-bg">
          {failure?.key === 'storage.progress_load_failed' ? (
            <div className="home-inner">
              <div className="status status-fail progress-load-failed" role="alert">
                <p>{t('storage.progress_load_failed')}</p>
                <p className="progress-load-failed-hint">{t('storage.export_raw_save_hint')}</p>
                <div className="btn-row">
                  <button type="button" className="btn btn-primary" onClick={exportRawProgress}>
                    {t('storage.export_raw_save')}
                  </button>
                  <button type="button" className="btn" onClick={() => void copyRawProgress()}>
                    {t('storage.copy_raw_save')}
                  </button>
                </div>
                {saveExportNotice && (
                  <p className="progress-load-failed-hint">
                    {t(
                      saveExportNotice === 'copied'
                        ? 'storage.export_raw_save_copied'
                        : 'storage.copy_raw_save_failed',
                    )}
                  </p>
                )}
              </div>
            </div>
          ) : (
            <div className="home-inner" role="status">
              {t('storage.progress_loading')}
            </div>
          )}
        </main>
      ) : showPlayerComparison &&
        level?.id === 'time-rnn' &&
        (backend === 'cpu' || backend === 'webgpu') ? (
        <PlayerRnnComparison
          locale={save.settings.language}
          code={entry!.code}
          t={t}
          progress={save.progress}
          backend={backend}
          onBack={() => setShowPlayerComparison(false)}
          onContinue={() => openLevel(nextOf(level))}
        />
      ) : level?.kind === 'observation' && isPrimerLesson(level.id) ? (
        <PrimerLesson
          levelId={level.id}
          code={entry!.code}
          t={t}
          onContinue={() => {
            sfx.play('pass');
            setSave((current) => ({
              ...current,
              progress: acknowledgeObservation(current.progress, level),
            }));
            const next = nextOf(level);
            if (next) openLevel(next);
          }}
        />
      ) : level?.kind === 'observation' ? (
        <FixedWindowLimitLesson
          code={entry!.code}
          t={t}
          backend={backend === 'cpu' || backend === 'webgpu' ? backend : undefined}
          onContinue={() => {
            sfx.play('pass');
            setSave((current) => ({
              ...current,
              progress: acknowledgeObservation(current.progress, level),
            }));
            const next = nextOf(level);
            if (next) openLevel(next);
          }}
          progress={save.progress}
        />
      ) : sandboxOpen ? (
        <SandboxScreen
          t={t}
          locale={save.settings.language}
          progress={save.progress}
          onProgress={(update) => setSave((s) => ({ ...s, progress: update(s.progress) }))}
          ready={backend !== 'pending'}
          client={client}
          onExit={() => {
            void client.current?.setSandbox(null).catch(() => undefined);
            openLevel();
          }}
          renderEditor={({ key, level: sandboxLevel, progress: virtual, onProgress, sandbox }) => (
            <Editor
              key={key}
              level={sandboxLevel}
              progress={virtual}
              onProgress={onProgress}
              onExit={() => {
                void client.current?.setSandbox(null).catch(() => undefined);
                openLevel();
              }}
              locale={save.settings.language}
              backend={backend}
              client={client}
              revision={revision}
              sandbox={sandbox}
            />
          )}
        />
      ) : level ? (
        <Editor
          key={level.id}
          level={level}
          progress={save.progress}
          onProgress={progress}
          onExit={() => openLevel()}
          onNext={
            nextOf(level)
              ? () => {
                  if (level.id === 'time-rnn') setShowPlayerComparison(true);
                  else openLevel(nextOf(level));
                }
              : undefined
          }
          locale={save.settings.language}
          backend={backend}
          client={client}
          revision={revision}
        />
      ) : (
        <Home
          t={t}
          progress={save.progress}
          ready={backend !== 'pending'}
          onOpen={openLevel}
          onOpenSandbox={() => {
            openLevel();
            setSandboxOpen(true);
          }}
          revoked={revoked}
          onDismissRevoked={() => setRevoked([])}
          returnTo={returnTo}
        />
      )}
      {DevMenu && loaded && (
        <Suspense fallback={null}>
          <DevMenu
            entries={catalog}
            progress={save.progress}
            level={level}
            translate={t}
            onProgress={(progress) => setSave((current) => ({ ...current, progress }))}
            onOpen={openLevel}
          />
        </Suspense>
      )}
    </div>
  );
}

/** Phones get a notice instead of the editor: wiring needs a pointer and room for three panels. */
function isPhone() {
  if (typeof navigator === 'undefined') return false;
  if (/iPhone|iPod|Android.*Mobile|Windows Phone|Mobile.*Firefox/i.test(navigator.userAgent))
    return true;
  return (
    typeof window.matchMedia === 'function' &&
    window.matchMedia('(pointer: coarse) and (max-width: 760px)').matches
  );
}

/** Tools earned mid-game wear a NEW badge until first used (a per-browser nicety). */
const SEEN_FEATURES_KEY = 'differentiable.seenFeatures';
function readSeenFeatures(): string[] {
  try {
    const value: unknown = JSON.parse(localStorage.getItem(SEEN_FEATURES_KEY) ?? '[]');
    return Array.isArray(value) ? value.filter((v) => typeof v === 'string') : [];
  } catch {
    return [];
  }
}
const FEATURE_SYMBOLS: Record<string, string> = {
  'levels.features.autodiff': '∂',
  'levels.features.expression': 'f(x)',
};

function Home({
  t,
  progress,
  ready,
  onOpen,
  onOpenSandbox,
  revoked,
  onDismissRevoked,
  returnTo,
}: {
  t: T;
  progress: Progress;
  ready: boolean;
  onOpen: (level: Level) => void;
  onOpenSandbox: () => void;
  revoked: string[];
  onDismissRevoked: () => void;
  /** The chapter (and level) the player just came back from. */
  returnTo?: HomeReturn;
}) {
  const fresh = progress.passed.length === 0;
  // Where the player left off: the first unlocked, unpassed level in road order.
  const next = resumeEntry(catalog, progress);
  const sandboxUnlocked = isSandboxUnlocked(
    progress,
    catalog.map((e) => e.level),
  );
  const sandboxCount = sandboxSlots(progress).length;
  // All-clear lands on the sandbox chapter; otherwise resume or the last story chapter.
  // Coming back from a level reopens its chapter; otherwise resume, or the sandbox after an
  // all-clear, or the last story chapter.
  const [chapter, setChapter] = useState<number>(
    returnTo?.chapter ??
      next?.chapter ??
      (sandboxUnlocked ? SANDBOX_CHAPTER : catalog.at(-1)!.chapter),
  );
  const returnCard = useRef<HTMLButtonElement>(null);
  // Bring the card the player came back from into view once, without stealing a later scroll.
  useEffect(() => {
    returnCard.current?.scrollIntoView({ block: 'center' });
    returnCard.current?.focus({ preventScroll: true });
  }, []);
  const entries = catalog.filter((e) => e.chapter === chapter);
  return (
    <main className="home blueprint-bg">
      <div className="home-inner">
        <section className={`hero ${fresh ? '' : 'is-compact'}`}>
          <h1>
            {t('home.titleA')}
            <span className="hero-accent">a + b</span>
            {t('home.titleB')}
            {fresh && <br />}
            {t('home.titleC')}
          </h1>
          {fresh && <p className="muted">{t('home.lead')}</p>}
          {next ? (
            <button className="continue" disabled={!ready} onClick={() => onOpen(next.level)}>
              <span className="continue-label">{t(fresh ? 'home.start' : 'home.continue')}</span>
              <span className="continue-level">
                <span className="level-id">{next.code}</span> {t(next.level.titleKey)}
              </span>
              <span aria-hidden="true">→</span>
            </button>
          ) : (
            <button
              className="continue"
              disabled={!ready || !sandboxUnlocked}
              onClick={onOpenSandbox}
            >
              <span className="continue-label">{t('home.sandboxMode')}</span>
              <span className="continue-level">
                <span className="level-id">∞</span> {t('sandbox.hero')}
              </span>
              <span aria-hidden="true">→</span>
            </button>
          )}
        </section>
        {revoked.length > 0 && (
          <section className="revoked" role="status">
            <div>
              <b>{t('home.revokedTitle')}</b>
              <p>{t('home.revokedBody')}</p>
              <p className="revoked-levels">
                {catalog
                  .filter((e) => revoked.includes(e.level.id))
                  .map((e) => (
                    <button key={e.level.id} disabled={!ready} onClick={() => onOpen(e.level)}>
                      <span className="level-id">{e.code}</span> {t(e.level.titleKey)} →
                    </button>
                  ))}
              </p>
            </div>
            <button
              className="revoked-close"
              aria-label={t('home.revokedDismiss')}
              onClick={onDismissRevoked}
            >
              ×
            </button>
          </section>
        )}
        <ol className="road">
          {CHAPTERS.map((n) => {
            const isSandbox = n === SANDBOX_CHAPTER;
            const levels = isSandbox ? null : catalog.filter((e) => e.chapter === n);
            const passed = isSandbox
              ? 0
              : levels!.filter((e) => progress.passed.includes(e.level.id)).length;
            const total = isSandbox ? 0 : levels!.length;
            const open = isSandbox
              ? sandboxUnlocked
              : levels!.some((e) => progress.unlocked.includes(e.level.id));
            return (
              <li key={n}>
                <button
                  className={`road-chapter ${open ? 'is-open' : ''} ${n === chapter ? 'is-selected' : ''} ${!isSandbox && passed > 0 && passed === total ? 'is-done' : ''} ${isSandbox ? 'is-sandbox' : ''}`}
                  aria-pressed={n === chapter}
                  onClick={() => setChapter(n)}
                >
                  <span
                    className="road-track"
                    style={{ '--done': total ? passed / total : 0 } as CSSProperties}
                  />
                  <span className="road-n">{isSandbox ? '∞' : `CH ${n}`}</span>
                  <span className="road-name">{t(`chapter.${n}`)}</span>
                  <span className="road-count">
                    {isSandbox ? null : total ? `${passed}/${total}` : t('ui.comingSoon')}
                  </span>
                </button>
              </li>
            );
          })}
        </ol>
        <section className="chapter">
          <header className="chapter-head">
            <span className="road-n">{chapter === SANDBOX_CHAPTER ? '∞' : `CH ${chapter}`}</span>
            <h2>{t(`chapter.${chapter}`)}</h2>
            <p className="muted">{t(`chapter.${chapter}.desc`)}</p>
          </header>
          {chapter === SANDBOX_CHAPTER ? (
            <div className="chapter-levels">
              <button
                ref={returnTo?.chapter === SANDBOX_CHAPTER ? returnCard : undefined}
                className={`level-card${sandboxUnlocked ? ' is-playable' : ''}`}
                disabled={!ready || !sandboxUnlocked}
                onClick={onOpenSandbox}
              >
                <span className="level-id">∞</span>
                <span className="level-card-title">{t('sandbox.title')}</span>
                <span className="level-state">
                  {sandboxUnlocked
                    ? sandboxCount
                      ? t('sandbox.slotCount', { n: sandboxCount, count: sandboxCount })
                      : t('sandbox.open')
                    : t('sandbox.lockedHint')}
                </span>
              </button>
            </div>
          ) : entries.length === 0 ? (
            <p className="road-soon">{t('ui.comingSoon')}</p>
          ) : (
            <div className="chapter-levels">
              {entries.map(({ level, code }) => {
                const passed = progress.passed.includes(level.id);
                const unlocked = progress.unlocked.includes(level.id);
                const best = progress.bestScores[level.id];
                return (
                  <button
                    key={level.id}
                    ref={level.id === returnTo?.levelId ? returnCard : undefined}
                    className={`level-card ${passed ? 'is-passed' : unlocked ? 'is-playable' : ''}${level.id === returnTo?.levelId ? ' is-returned' : ''}`}
                    disabled={!ready || !unlocked}
                    onClick={() => onOpen(level)}
                  >
                    <span className="level-id">{code}</span>
                    <span className="level-card-title">{t(level.titleKey)}</span>
                    <span className="level-state">
                      {passed
                        ? best
                          ? t('ui.bestCompact', {
                              nodes: best.expandedPrimitives,
                              params: best.parameterCount,
                            })
                          : '✓'
                        : t(unlocked ? 'ui.playable' : 'ui.locked')}
                    </span>
                  </button>
                );
              })}
            </div>
          )}
        </section>
        <footer className="home-foot">
          <p>
            <span className="tag demo-tag">DEMO</span> {t('home.demoNote')}
          </p>
          <p className="home-community">
            <a href="https://www.bilibili.com/video/BV13BJt6SEVx" target="_blank" rel="noreferrer">
              {t('home.promoVideo')}
            </a>
            <span>{t('home.qqGroup', { number: '1130870192' })}</span>
          </p>
          <p>{t('home.credit')}</p>
          <p className="home-license">
            <span>{t('home.licenseNotice')}</span>
            <a href="https://github.com/huangdihd/Differentiable" target="_blank" rel="noreferrer">
              {t('home.licenseSource')}
            </a>
            <a
              href="https://github.com/huangdihd/Differentiable/blob/main/LICENSE"
              target="_blank"
              rel="noreferrer"
            >
              {t('home.licenseText')}
            </a>
          </p>
        </footer>
      </div>
    </main>
  );
}

const CHARTS_OPEN_KEY = 'differentiable.sandbox.chartsOpen';
const LEVEL_STRIP_OPEN_KEY = 'differentiable.level.stripOpen';
const readChartsOpen = (key: string) => {
  try {
    return localStorage.getItem(key) !== '0';
  } catch {
    return true;
  }
};
const writeChartsOpen = (open: boolean, key: string) => {
  try {
    localStorage.setItem(key, open ? '1' : '0');
  } catch {
    // Just a view preference: the strip opens again next time.
  }
};

/** A fresh, never-reused id for a packaged sandbox component. */
const newComponentId = () => {
  try {
    return crypto.randomUUID();
  } catch {
    return Math.random().toString(36).slice(2) + Date.now().toString(36);
  }
};

/** The level a pass leads to: the first one it unlocks. */
const nextOf = (level: Level) =>
  level.unlock.map((id) => gameLevels.find((l) => l.id === id)).find(Boolean);

type EditorProps = {
  level: CircuitLevel;
  progress: Progress;
  onProgress: (p: Progress) => void;
  onExit: () => void;
  /** Opens the level this one unlocks; absent after the last level. */
  onNext?: () => void;
  locale: Locale;
  backend: string;
  client: React.RefObject<WorkerClient | null>;
  revision: React.RefObject<number>;
  /** Free play: the sandbox screen supplies the panels around the canvas. */
  sandbox?: SandboxEditorSlot;
};

/** Time each test case stays on the canvas during step-through verification. */
const STEP_MS = 420;
/** Editor commands that make a sound when they change the graph. */
const COMMAND_SOUNDS: Partial<Record<EditorCommand['type'], SfxName>> = {
  addNode: 'place',
  paste: 'place',
  insertExpression: 'place',
  connect: 'connect',
  rewire: 'connect',
  disconnect: 'disconnect',
  removeNodes: 'remove',
};

function compact(locale: Locale, n: number) {
  if (!Number.isFinite(n)) return Number.isNaN(n) ? 'NaN' : n > 0 ? '∞' : '−∞';
  if (n !== 0 && (Math.abs(n) >= 1e5 || Math.abs(n) < 1e-3)) return n.toExponential(2);
  // -0 (e.g. 0 · −1.5) is the same number; showing a sign there only invites questions.
  return formatNumber(locale, n === 0 ? 0 : n, { maximumSignificantDigits: 4 });
}
function listText(locale: Locale, values: number[], max = 5) {
  return (
    values
      .slice(0, max)
      .map((n) => formatValue(locale, n))
      .join(', ') + (values.length > max ? ', …' : '')
  );
}
function nodeValue(
  locale: Locale,
  result: { shape: readonly number[]; values: number[] },
): NodeValue {
  return {
    text:
      result.values.length === 1
        ? formatValue(locale, result.values[0])
        : listText(locale, result.values, 2),
    title: `${result.shape.length ? `[${result.shape.join('×')}]` : translate(locale, 'ui.scalar')} ${fullValues(result.values)}`,
    ok: result.values.every(Number.isFinite),
    nonfinite: nonfiniteKind(result.values),
    shape: result.shape,
    values: result.values,
    signal: signal(result.values),
  };
}

function Editor({
  level,
  progress,
  onProgress,
  onExit,
  onNext,
  locale,
  backend,
  client,
  revision,
  sandbox,
}: EditorProps) {
  const entry = entryFor(level);
  const tracker = useRef<ReturnType<typeof levelTracker>>(null);
  useEffect(() => {
    // Sandbox slots are private free play, not curriculum levels: no analytics.
    if (sandbox) return;
    const t = levelTracker(level.id, entry.chapter);
    tracker.current = t;
    return () => t.dispose();
  }, [level.id]);
  const registry = useMemo(
    () => buildPlayerRegistry(gameLevels, progress),
    [progress.passedSolutions, progress.unlockedComponents, progress.sandbox?.components],
  );
  const available = availableComponents(level, progress);
  const [state, setState] = useState(() =>
    createEditorState(level, progress.savedGraphs[level.id], available),
  );
  // Sandbox: packaging, importing or deleting a component changes what can be placed.
  const library = sandbox ? libraryOf(progress) : [];
  const availableKey = available.join('\u0000');
  useEffect(() => {
    setState((s) => editorReducer(s, { type: 'setAvailable', available }, registry));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [availableKey]);
  const [diagnostics, setDiagnostics] = useState<WorkerError[]>([]);
  // The 0-1 walkthrough, until the level is passed or skipped. Storage may be unavailable.
  const [coachSkipped, setCoachSkipped] = useState(() => {
    try {
      return localStorage.getItem('differentiable.coach') === 'skipped';
    } catch {
      return false;
    }
  });
  // Errors the live probes hit on their own nodes. The whole-graph compile stops at its first
  // error (usually an unwired output), so a bad multiply upstream would otherwise stay hidden.
  const [probeErrors, setProbeErrors] = useState<WorkerError[]>([]);
  const [error, setError] = useState<WorkerError>();
  const [result, setResult] = useState<LevelResult>();
  const [running, setRunning] = useState(false);
  const [modal, setModal] = useState(false);
  const [gradView, setGradView] = useState<{
    graph: GraphJSON;
    backward: BackwardGraph;
    trace?: BackwardTrace;
    intro?: string;
    wrt: string[];
    output: string;
    playerBackwardStart?: string;
    playerBackwardLabelKey?: string;
    engineBackwardLabelKey?: string;
    parameterState?: 'initial' | 'current';
    attachedLoss?: boolean;
  }>();
  const [previousBest, setPreviousBest] = useState<LevelResult['metrics']>();
  const [training, setTraining] = useState<'idle' | 'running' | 'paused'>('idle');
  // Sandbox node previews run on the trained parameters: bump whenever those change.
  const [paramsRevision, setParamsRevision] = useState(0);
  const [report, setReport] = useState<TrainingReport>();
  const [losses, setLosses] = useState<number[]>([]);
  // Single-step training, replayed on the canvas: forward, then backward, then the update.
  const [stepFlow, setStepFlow] = useState<{
    trace: TrainingStepTrace;
    phase: 'forward' | 'backward' | 'update';
  }>();
  const stepToken = useRef(0);
  const stepGraph = useRef<string | undefined>(undefined);
  const tunable = level.kind === 'train' ? level.tunable?.learningRate : undefined;
  const learningRate = tunable
    ? (progress.trainingSettings?.[level.id]?.learningRate ?? tunable.default)
    : undefined;
  const optimizers = level.kind === 'train' ? level.tunable?.optimizer : undefined;
  const savedOptimizer = progress.trainingSettings?.[level.id]?.optimizer;
  const optimizer = optimizers
    ? savedOptimizer && optimizers.includes(savedOptimizer)
      ? savedOptimizer
      : optimizers[0]
    : undefined;
  const stepsTunable = level.kind === 'train' ? level.tunable?.steps : undefined;
  const trainSteps = stepsTunable
    ? (progress.trainingSettings?.[level.id]?.steps ?? stepsTunable.default)
    : level.kind === 'train'
      ? level.steps
      : undefined;
  // Language-model levels can write: a prompt, a temperature and what came out.
  const [gen, setGen] = useState<{
    prompt: string;
    temperature: number;
    text?: string;
    /** Leading characters of `text` that echo the prompt (always shown in the prompt colour). */
    kept?: number;
    /** How many characters of `text` are visible; grows for a typewriter reveal. */
    visible?: number;
    seed: number;
  }>({ prompt: 'the ', temperature: 1, seed: 1 });
  const [writing, setWriting] = useState(false);
  const typewriter = useRef<ReturnType<typeof setInterval> | undefined>(undefined);
  useEffect(
    () => () => {
      if (typewriter.current) clearInterval(typewriter.current);
    },
    [],
  );
  const write = async () => {
    const c = client.current;
    if (!c || level.kind !== 'train') return;
    if (typewriter.current) clearInterval(typewriter.current);
    setError(undefined);
    setWriting(true);
    try {
      const r = await c.generate(level.id, state.graph, gen.prompt, 200, gen.seed, gen.temperature);
      // A fresh seed each time: the same prompt can continue differently.
      // The reply starts with the prompt minus characters outside the vocabulary.
      const keptText = [...gen.prompt].filter((ch) => VOCAB.includes(ch)).join('');
      const kept = r.text.startsWith(keptText) ? keptText.length : 0;
      setGen((g) => ({ ...g, text: r.text, kept, visible: kept, seed: g.seed + 1 }));
      // Reveal the continuation one character at a time; a new click cancels via the ref above.
      if (kept < r.text.length) {
        typewriter.current = setInterval(() => {
          setGen((g) => {
            const next = (g.visible ?? 0) + 1;
            if (next >= (g.text?.length ?? 0)) {
              if (typewriter.current) clearInterval(typewriter.current);
              typewriter.current = undefined;
              return { ...g, visible: g.text?.length };
            }
            return { ...g, visible: next };
          });
        }, 40);
      }
    } catch (e) {
      fail(e);
    } finally {
      setWriting(false);
    }
  };
  // The training data, for the plot beside the loss chart.
  const [plotBase, setPlotBase] = useState<PlotData>();
  const [trainingPlot, setTrainingPlot] = useState<PlotData>();
  useEffect(() => {
    setPlotBase(undefined);
    if (level.kind === 'train' && level.sequenceProbe && level.interface.inputs.x?.length === 2) {
      const probe = sequenceProbe(level.sequenceProbe, level.interface.inputs.x[1]);
      setPlotBase({
        kind: 'regression',
        x: probe.curve.x,
        t: probe.curve.t,
        targetLine: probe.targetLine,
      });
      return;
    }
    // Text datasets are token ids, not coordinates: their card shows the text instead.
    const modality = level.kind === 'train' ? level.data?.dataset.modality : undefined;
    if (level.kind !== 'train' || !modality || modality === 'text') return;
    let cancelled = false;
    const batch = level.dataset(new Random(level.seed));
    const x = batch.inputs.x,
      t = batch.inputs.t ?? batch.targets;
    void (async () => {
      try {
        if (!x || !t) return;
        const xs = Array.from(await x.read()),
          ts = Array.from(await t.read());
        if (cancelled) return;
        if (modality === 'line') setPlotBase({ kind: 'regression', x: xs, t: ts });
        else {
          const classes = t.shape[1];
          setPlotBase({
            kind: 'classes',
            points: Array.from({ length: x.shape[0] }, (_, i) => [xs[2 * i], xs[2 * i + 1]]),
            label: Array.from({ length: t.shape[0] }, (_, i) =>
              argmax(ts.slice(i * classes, (i + 1) * classes)),
            ),
          });
        }
      } finally {
        Object.values(batch.inputs).forEach((v) => v.dispose());
        batch.targets?.dispose();
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [level]);
  const [values, setValues] = useState<Record<string, NodeValue>>({});
  const [expression, setExpression] = useState('');
  const [seenFeatures, setSeenFeatures] = useState(() => {
    const stored = readSeenFeatures();
    const initialized = initializeSeenComponents(stored, [
      ...available,
      ...progress.unlockedComponents,
    ]);
    if (initialized.length !== stored.length)
      try {
        localStorage.setItem(SEEN_FEATURES_KEY, JSON.stringify(initialized));
      } catch {
        // Private mode: badges are kept for this tab only.
      }
    return initialized;
  });
  const markSeen = (...features: string[]) => {
    setSeenFeatures((current) => {
      const next = [...new Set([...current, ...features])];
      if (next.length === current.length) return current;
      try {
        localStorage.setItem(SEEN_FEATURES_KEY, JSON.stringify(next));
      } catch {
        // Private mode: the badge just comes back next visit.
      }
      return next;
    });
  };
  const [inside, setInside] = useState<{ name: string; graph: GraphJSON }[]>([]);
  const [shake, setShake] = useState<{ node: string; tick: number }>();
  const [ghost, setGhost] = useState<{ component: string; x: number; y: number }>();
  const canvas = useRef<CanvasHandle>(null);
  // A fresh sandbox canvas only holds the data ports, laid out wider than the view: frame them.
  useEffect(() => {
    if (!sandbox || state.graph.edges.length) return;
    const id = requestAnimationFrame(() => canvas.current?.fit());
    return () => cancelAnimationFrame(id);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [level.id]);
  // Every level probes values: training levels show what the initial (seeded) network computes.
  const probing = true;
  // Step-through verification, Turing Complete style: one test case at a time on the canvas.
  const [hintsShown, setHintsShown] = useState(0);
  const [verify, setVerify] = useState<{ index: number; result: LevelResult } | null>(null);
  const skip = useRef(false);
  // Shape groups: the main shapes, then each shape variant the judge also tries.
  const shapeGroups = useMemo(
    () =>
      level.kind === 'train'
        ? []
        : [
            { inputs: level.interface.inputs, fixed: level.fixed, generated: level.generated },
            ...(level.shapeVariants ?? []),
          ].map((group) => {
            const generated = group.generated;
            const random = generated ? new Random(generated.seed) : undefined;
            return {
              inputs: group.inputs,
              cases: [
                ...group.fixed,
                ...(generated
                  ? Array.from({ length: generated.count }, (_, i) =>
                      generated.generate(random!, i),
                    )
                  : []),
              ],
            };
          }),
    [level],
  );
  const [shapeGroup, setShapeGroup] = useState(0);
  const inputShapes = shapeGroups[shapeGroup]?.inputs ?? level.interface.inputs;
  const testCases = shapeGroups[shapeGroup]?.cases ?? [];
  const [inputCase, setInputCase] = useState('0');
  const hasTensorInputs = Object.values(level.interface.inputs).some((shape) => shape.length > 0);
  const selectInputCase = (index: string) => {
    setInputCase(index);
    if (index !== '') setInputs(caseInputs(testCases[Number(index)].inputs));
  };
  const selectCase = (group: number, index: number) => {
    const c = shapeGroups[group]?.cases[index];
    if (!c) return;
    setShapeGroup(group);
    setInputCase(String(index));
    setInputs(caseInputs(c.inputs));
  };
  const [inputs, setInputs] = useState(() =>
    Object.fromEntries(
      Object.entries(level.interface.inputs).map(([name, shape]) => [
        name,
        (level.kind !== 'train'
          ? (level.fixed[0]?.inputs[name] ?? Array(shape.reduce((a, b) => a * b, 1)).fill(0))
          : Array(shape.reduce((a, b) => a * b, 1)).fill(0)
        ).join(', '),
      ]),
    ),
  );
  useEffect(() => {
    if (level.kind !== 'train') return;
    let alive = true;
    const batch = level.dataset(new Random(level.seed));
    void Promise.all(
      Object.entries(batch.inputs).map(async ([k, v]) => [k, Array.from(await v.read())] as const),
    )
      .then((entries) => {
        if (alive) setInputs(Object.fromEntries(entries.map(([k, v]) => [k, v.join(', ')])));
      })
      .finally(() => {
        Object.values(batch.inputs).forEach((v) => v.dispose());
        batch.targets?.dispose();
      });
    return () => {
      alive = false;
    };
  }, [level]);
  const baseT = createTranslator(locale);
  // Sandbox components carry the player's own name rather than a dictionary entry.
  const t = (key: string, params?: Parameters<typeof baseT>[1]) => {
    if (key.startsWith('components.')) {
      const label = registry.get(key.slice('components.'.length))?.label;
      if (label !== undefined) return label;
    }
    return baseT(key, params);
  };
  const latest = useRef({ progress, onProgress, graph: state.graph });
  latest.current = { progress, onProgress, graph: state.graph };
  const busy = training !== 'idle';
  const command = (cmd: EditorCommand) => {
    if (busy || inside.length) return;
    const sound = COMMAND_SOUNDS[cmd.type];
    if (sound) {
      // Preview the edit (the reducer is pure) so a refused wire buzzes instead of clicking.
      const next = editorReducer(state, cmd, registry);
      const removedNothing =
        cmd.type === 'removeNodes' && next.graph.nodes.length === state.graph.nodes.length;
      if (!next.error && !removedNothing) sfx.play(sound);
      else if (cmd.type === 'connect' || cmd.type === 'rewire') sfx.play('reject');
    }
    setState((s) => editorReducer(s, cmd, registry));
  };
  const fail = (e: unknown) => {
    const detail =
      e instanceof WorkerClientError
        ? e.detail
        : typeof e === 'object' && e && 'key' in e
          ? (e as WorkerError)
          : { key: 'errors.unknown', params: {} };
    if (detail.key !== 'worker.stale_revision') setError(detail);
  };
  const submittedGraph = useRef(state.graph);
  const finish = (r: LevelResult) => {
    setResult(r);
    setTraining('idle');
    if (r.passed || r.tests.length) tracker.current?.attempt(r.passed);
    // Stopping a training run is not a failure, so only graded checks play the miss.
    if (r.passed) sfx.play('win');
    else if (level.kind !== 'train' && r.tests.length) sfx.play('fail');
    if (r.passed) {
      setPreviousBest(latest.current.progress.bestScores[level.id]);
      latest.current.onProgress(
        applyResult(latest.current.progress, level, r, submittedGraph.current),
      );
      setModal(true);
    }
    if (r.errorKey) setError(r.error ?? { key: r.errorKey, params: {} });
  };
  useEffect(() => {
    const c = client.current;
    if (!c) return;
    return c.subscribe((event) => {
      if (event.type === 'progress') {
        setReport(event.report);
        if (event.plot) setTrainingPlot(event.plot);
        setLosses((a) => [...a, event.report.loss]);
      } else finish(event.result);
    });
  }, [level, client]);
  // Dragging only writes `ui`. That must not recompile or probe the graph.
  const computationKey = JSON.stringify(computationIdentity(state.graph));
  // Passing a level refreshes the registry, which reruns the effect below. Only a real
  // change to the computation may clear the result, or the win modal closes on arrival.
  const lastKey = useRef(computationKey);
  useEffect(() => {
    latest.current.onProgress({
      ...latest.current.progress,
      savedGraphs: { ...latest.current.progress.savedGraphs, [level.id]: state.graph },
    });
  }, [state.graph]);
  useEffect(() => {
    const c = client.current;
    if (lastKey.current !== computationKey) {
      setResult(undefined);
      setModal(false);
      stepToken.current++;
      setStepFlow(undefined);
      setTrainingPlot(undefined);
    }
    lastKey.current = computationKey;
    revision.current++;
    void c?.syncProgress(latest.current.progress, revision.current).catch(fail);
    setDiagnostics([]);
    setError(undefined);
    const timer = setTimeout(
      () =>
        c
          ?.compile(level.id, state.graph)
          .then((r) => setDiagnostics(r.diagnostics))
          .catch(fail),
      250,
    );
    return () => clearTimeout(timer);
  }, [computationKey, registry]);
  useEffect(
    () => () => {
      void client.current?.stop().catch(() => {});
      revision.current++;
      client.current?.setRevision(revision.current);
    },
    [],
  );
  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      if ((e.target as HTMLElement).closest('input,textarea,select') || inside.length) return;
      const dialogOpen = !!document.querySelector('[aria-modal="true"]');
      if (e.key === 'Escape') {
        setModal(false);
        // Esc also drops the canvas selection, unless it is closing a dialog.
        if (!dialogOpen && !busy)
          setState((s) =>
            s.selection.length
              ? editorReducer(s, { type: 'select', ids: [], shift: false }, registry)
              : s,
          );
        return;
      }
      const mod = e.metaKey || e.ctrlKey;
      // Ctrl/Cmd+A selects every node on the canvas.
      if (mod && e.key.toLowerCase() === 'a' && !e.shiftKey && !e.altKey) {
        if (dialogOpen || busy) return;
        e.preventDefault();
        setState((s) =>
          editorReducer(
            s,
            { type: 'select', ids: s.graph.nodes.map((n) => n.id), shift: false },
            registry,
          ),
        );
        return;
      }
      // Let the browser copy selected text (descriptions, hints); only copy nodes otherwise.
      if (mod && e.key.toLowerCase() === 'c' && window.getSelection()?.toString()) return;
      if (e.key === 'Delete' || e.key === 'Backspace') {
        e.preventDefault();
        command({ type: 'removeNodes' });
      }
      // Ctrl/Cmd+G packages the selection; with Shift it ungroups a selected component.
      if (sandbox && mod && e.key.toLowerCase() === 'g' && !busy) {
        e.preventDefault();
        const keys = componentKeys.current;
        if (e.shiftKey) {
          if (keys.selectedInstance) keys.ungroup(keys.selectedInstance.id);
        } else keys.startPackage();
      }
      if (mod && ['z', 'c', 'v'].includes(e.key.toLowerCase())) {
        e.preventDefault();
        command({
          type:
            e.key.toLowerCase() === 'z'
              ? e.shiftKey
                ? 'redo'
                : 'undo'
              : e.key.toLowerCase() === 'c'
                ? 'copy'
                : 'paste',
        });
      }
    };
    window.addEventListener('keydown', key);
    return () => window.removeEventListener('keydown', key);
  }, [busy, inside.length]);

  const parsedInputs = useMemo(() => {
    try {
      return Object.fromEntries(
        Object.entries(inputs).map(([key, text]) => {
          const a = text
            .split(/[\s,]+/)
            .filter(Boolean)
            .map(Number);
          const size = (inputShapes[key] ?? []).reduce((x, y) => x * y, 1);
          if (a.length !== size || !a.every(Number.isFinite)) throw new Error(key);
          return [key, a];
        }),
      ) as Record<string, number[]>;
    } catch (e) {
      return { invalid: (e as Error).message };
    }
  }, [inputs, level, inputShapes]);

  // The answer for the same inputs, so the player can compare without running the tests.
  const [expected, setExpected] = useState<Record<string, ExpectedValue>>();
  useEffect(() => {
    setExpected(undefined);
    if (level.kind === 'train' || 'invalid' in parsedInputs) return;
    let cancelled = false;
    expectedOutputs(level, parsedInputs as Record<string, number[]>, inputShapes).then(
      (result) => !cancelled && setExpected(result),
      () => {},
    );
    return () => {
      cancelled = true;
    };
  }, [level, parsedInputs]);
  const primaryExpected = expected?.[level.interface.output];
  const outputAxes =
    primaryExpected && !('invalid' in parsedInputs)
      ? level.outputAxes?.(parsedInputs as Record<string, number[]>)
      : undefined;
  // Scalar lessons use a curve; two-input gradient lessons use a surface and vector field.
  const plotInput = level.kind === 'train' ? undefined : plottedInput(level);
  const surfaceInputs = level.kind === 'train' ? undefined : gradientSurfaceInputs(level);
  const transformKind = level.kind === 'train' ? undefined : tensorTransformKind(level.id);
  const transformInputName =
    transformKind === 'mse' || transformKind === 'cross_entropy' ? 'p' : 'x';
  const transformInput =
    transformKind && !('invalid' in parsedInputs) ? parsedInputs[transformInputName] : undefined;
  const transformTargets =
    (transformKind === 'mse' || transformKind === 'cross_entropy') && !('invalid' in parsedInputs)
      ? parsedInputs.t
      : undefined;
  const lossLandscape = level.kind !== 'train' && ['loss-intro', '3-1'].includes(level.id);
  const secantPlot = level.id === 'calc-numeric';
  const visualPlot =
    secantPlot ||
    plotInput !== undefined ||
    surfaceInputs !== undefined ||
    transformKind !== undefined ||
    lossLandscape;

  // Live probe: every node shows its output for the probe inputs, refreshed as the graph changes.
  // A paused sandbox run can still be inspected: previews read its live parameters.
  const previewBlocked = busy && !(sandbox && training === 'paused');
  const previewKey = sandbox ? `${training}|${paramsRevision}` : '';
  useEffect(() => {
    if (!probing || previewBlocked || 'invalid' in parsedInputs) {
      setValues({});
      setProbeErrors([]);
      return;
    }
    const probeRevision = revision.current;
    let cancelled = false;
    const timer = setTimeout(
      async () => {
        const c = client.current;
        if (!c) return;
        const next: Record<string, NodeValue> = {};
        const found: WorkerError[] = [];
        // Function plots evaluate their output first and publish it immediately; the remaining node
        // labels can catch up without holding the player tangent back while the graph is scrubbed.
        const nodes = plotInput
          ? [...state.graph.nodes].sort(
              (a, b) => Number(b.component === 'output') - Number(a.component === 'output'),
            )
          : state.graph.nodes;
        for (const node of nodes) {
          const port =
            node.component === 'output'
              ? null
              : node.component === 'input'
                ? 'out'
                : registry.get(node.component)?.outputs[0];
          const source =
            node.component === 'output'
              ? state.graph.edges.find((e) => e.to.node === node.id)?.from
              : port
                ? { node: node.id, port }
                : undefined;
          if (!source) continue;
          if (diagnostics.some((d) => d.node === source.node)) continue;
          try {
            const r = await c.probe(
              level.id,
              state.graph,
              source,
              parsedInputs as Record<string, number[]>,
              shapeGroup ? (inputShapes as Record<string, number[]>) : undefined,
            );
            if (cancelled || revision.current !== probeRevision) return;
            next[node.id] = nodeValue(locale, r);
            if (visualPlot && node.component === 'output')
              setValues((current) => ({ ...current, [node.id]: next[node.id] }));
          } catch (e) {
            if (cancelled || revision.current !== probeRevision) return;
            const d = e instanceof WorkerClientError ? e.detail : undefined;
            if (
              d?.node &&
              !['missing_port', 'missing_input'].includes(d.key) &&
              !found.some((f) => f.node === d.node && f.key === d.key)
            )
              found.push(d);
          }
        }
        setValues(next);
        setProbeErrors(found);
      },
      verify ? 10 : visualPlot ? 0 : 300,
    );
    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
  }, [computationKey, parsedInputs, diagnostics, previewBlocked, previewKey, locale, visualPlot]);

  const PHASE_MS = 1100;
  const stepOnce = async () => {
    const c = client.current;
    if (!c) return;
    setError(undefined);
    setResult(undefined);
    const token = ++stepToken.current;
    setTrainingPlot(undefined);
    try {
      const trace = await c.trainStep(level.id, state.graph, learningRate, optimizer);
      if (token !== stepToken.current) return;
      // The worker restarts the session when the computation changes; so does the chart.
      const fresh = stepGraph.current !== computationKey || trace.step === 1;
      stepGraph.current = computationKey;
      setLosses((a) => (fresh ? [trace.loss] : [...a, trace.loss]));
      setReport({ step: trace.step, loss: trace.loss, accuracy: trace.accuracy });
      for (const phase of ['forward', 'backward', 'update'] as const) {
        if (token !== stepToken.current) return;
        setStepFlow({ trace, phase });
        if (phase !== 'update') await new Promise((done) => setTimeout(done, PHASE_MS));
      }
      if (sandbox) {
        // The step's trace is the model before its update; let the previews show the result.
        await new Promise((done) => setTimeout(done, PHASE_MS));
        if (token !== stepToken.current) return;
        setStepFlow(undefined);
        setParamsRevision((n) => n + 1);
      }
    } catch (e) {
      fail(e);
    }
  };
  const resetSteps = () => {
    setTrainingPlot(undefined);
    stepToken.current++;
    setStepFlow(undefined);
    setLosses([]);
    setReport(undefined);
    stepGraph.current = undefined;
    void client.current
      ?.trainReset()
      .then(() => setParamsRevision((n) => n + 1))
      .catch(fail);
  };
  const saveTraining = (settings: {
    learningRate?: number;
    optimizer?: 'sgd' | 'adam';
    steps?: number;
  }) =>
    latest.current.onProgress({
      ...latest.current.progress,
      trainingSettings: {
        ...latest.current.progress.trainingSettings,
        [level.id]: {
          learningRate: learningRate ?? 0.01,
          ...(optimizer ? { optimizer } : {}),
          ...(trainSteps !== undefined ? { steps: trainSteps } : {}),
          ...settings,
        },
      },
    });
  const setLearningRate = (lr: number) => saveTraining({ learningRate: lr });
  const setTrainSteps = (steps: number) => {
    if (!stepsTunable) return;
    const next = Math.min(
      stepsTunable.max,
      Math.max(stepsTunable.min, Math.round(steps) || stepsTunable.default),
    );
    if (next === trainSteps) return;
    saveTraining({ steps: next });
  };
  // A different optimizer starts a fresh session in the worker; start the chart over too.
  const setOptimizer = (kind: 'sgd' | 'adam') => {
    if (kind === optimizer) return;
    saveTraining({ optimizer: kind });
    resetSteps();
  };
  const traceText = (v: { values: number[]; size: number }) =>
    v.size === 1 ? formatValue(locale, v.values[0]) : listText(locale, v.values, 2);
  const flowValues = useMemo(() => {
    if (!stepFlow) return undefined;
    const next: Record<string, NodeValue> = {};
    const { forward } = stepFlow.trace;
    for (const node of state.graph.nodes) {
      const id =
        node.component === 'output'
          ? state.graph.edges.find((e) => e.to.node === node.id)?.from.node
          : node.id;
      const v = id ? (forward[node.id] ?? forward[id]) : undefined;
      if (!v) continue;
      next[node.id] = {
        text: traceText(v),
        title: `${v.shape.length ? `[${v.shape.join('×')}]` : t('ui.scalar')} ${fullValues(v.values)}${v.size > v.values.length ? ' …' : ''}`,
        ok: v.values.every(Number.isFinite),
        nonfinite: nonfiniteKind(v.values),
        shape: v.shape,
        values: v.values,
        signal: signal(v.values),
      };
    }
    return next;
  }, [stepFlow?.trace, state.graph, locale]);
  const plot = useMemo((): PlotData | undefined => {
    if (trainingPlot) return trainingPlot;
    if (!plotBase || !stepFlow) return plotBase;
    const { forward } = stepFlow.trace;
    if (plotBase.kind === 'regression') {
      // The prediction is whatever feeds the loss's p port.
      const edge = state.graph.edges.find(
        (e) =>
          e.to.port === 'p' &&
          state.graph.nodes.find((n) => n.id === e.to.node)?.component === 'mse',
      );
      const p = edge && forward[edge.from.node];
      return p && p.size === plotBase.x.length ? { ...plotBase, p: p.values } : plotBase;
    }
    // Curriculum outputs [N,C] probs; sandbox wires those into cross_entropy → loss.
    const out = state.graph.nodes.find((n) => n.component === 'output');
    const source = out && state.graph.edges.find((e) => e.to.node === out.id)?.from.node;
    const ce = state.graph.edges.find(
      (e) =>
        e.to.port === 'p' &&
        state.graph.nodes.find((n) => n.id === e.to.node)?.component === 'cross_entropy',
    );
    const direct = (out && forward[out.id]) ?? (source ? forward[source] : undefined);
    const y = direct && direct.shape.length === 2 ? direct : ce ? forward[ce.from.node] : undefined;
    const n = plotBase.points.length;
    if (!y || y.size !== y.values.length || y.shape.length !== 2 || y.shape[0] !== n)
      return plotBase;
    const c = y.shape[1];
    return {
      ...plotBase,
      predicted: Array.from({ length: n }, (_, i) => argmax(y.values.slice(i * c, (i + 1) * c))),
    };
  }, [plotBase, trainingPlot, stepFlow?.trace, state.graph]);
  const flow = stepFlow && {
    phase: stepFlow.phase,
    // Data and constants are not learned; their gradients would only be noise here.
    gradient: Object.fromEntries(
      Object.entries(stepFlow.trace.gradient)
        .filter(([id]) => {
          const c = state.graph.nodes.find((n) => n.id === id)?.component;
          return c !== 'input' && c !== 'const';
        })
        .map(([id, v]) => [id, traceText(v)]),
    ),
    update: Object.fromEntries(
      Object.entries(stepFlow.trace.parameters).map(([id, v]) => [
        id,
        v.before.length === 1
          ? `${formatValue(locale, v.before[0])} → ${formatValue(locale, v.after[0])}`
          : `${listText(locale, v.before, 2)} → ${listText(locale, v.after, 2)}`,
      ]),
    ),
  };

  const gradientWrt =
    level.kind === 'train'
      ? state.graph.nodes.filter((n) => n.component === 'param').map((n) => n.id)
      : level.kind === 'derivative'
        ? [level.derivativeInput ?? 'x']
        : Object.keys(level.interface.inputs);
  /** The engine's backward graph for `graph`, traced on the inputs in the live panel. */
  const openGradientView = async (
    graph: GraphJSON,
    intro?: string,
    reveal?: NonNullable<CircuitLevel['revealGraph']>,
  ) => {
    const c = client.current;
    if (!c) return;
    const inputs = reveal
      ? reveal.inputs
      : level.kind === 'train'
        ? undefined
        : 'invalid' in parsedInputs || shapeGroup
          ? level.fixed[0]?.inputs
          : (parsedInputs as Record<string, number[]>);
    const contract = reveal
      ? { inputShapes: reveal.inputShapes, output: reveal.output, wrt: [...reveal.wrt] }
      : undefined;
    try {
      const r = await c.backward(level.id, graph, inputs, contract);
      setGradView({
        graph: r.graph ?? graph,
        backward: r.backward,
        trace: r.trace,
        intro,
        wrt: reveal
          ? [...reveal.wrt]
          : level.kind === 'train'
            ? (r.wrt ?? graph.nodes.filter((n) => n.component === 'param').map((n) => n.id))
            : gradientWrt,
        output: reveal?.output ?? (level.kind === 'train' ? 'loss' : level.interface.output),
        playerBackwardStart: reveal?.playerBackwardStart,
        playerBackwardLabelKey: reveal?.playerBackwardLabelKey,
        engineBackwardLabelKey: reveal?.engineBackwardLabelKey,
        parameterState: r.parameterState,
        attachedLoss: r.attachedLoss,
      });
    } catch (e) {
      fail(e);
    }
  };

  const selected = state.graph.nodes.find((n) => n.id === state.selection[0]);
  const selectedPorts = useMemo(
    () => (selected ? selectedNodePorts(state.graph, selected, registry) : []),
    [selected, state.graph, registry],
  );
  const [selectedProbes, setSelectedProbes] = useState<Record<string, SelectedPortProbe>>({});
  // Port identity ignores canvas coordinates, so a position commit must not probe again.
  const selectedProbeKey = `${selected?.id ?? ''}:${JSON.stringify(selectedPorts)}`;
  useEffect(() => {
    const endpoints = selectedPorts.filter((port) => port.endpoint);
    if (!selected || !endpoints.length) {
      setSelectedProbes({});
      return;
    }
    if (busy || 'invalid' in parsedInputs) {
      setSelectedProbes(
        Object.fromEntries(endpoints.map((port) => [port.key, { status: 'unavailable' }])),
      );
      return;
    }
    const c = client.current;
    if (!c) return;
    let cancelled = false;
    setSelectedProbes(
      Object.fromEntries(endpoints.map((port) => [port.key, { status: 'loading' }])),
    );
    const byEndpoint = new Map<string, typeof endpoints>();
    for (const port of endpoints) {
      const key = JSON.stringify([port.endpoint!.node, port.endpoint!.port]);
      byEndpoint.set(key, [...(byEndpoint.get(key) ?? []), port]);
    }
    for (const ports of byEndpoint.values()) {
      const endpoint = ports[0].endpoint!;
      void c
        .probe(
          level.id,
          state.graph,
          endpoint,
          parsedInputs as Record<string, number[]>,
          shapeGroup ? (inputShapes as Record<string, number[]>) : undefined,
        )
        .then((result) => {
          if (cancelled) return;
          const value = nodeValue(locale, result);
          setSelectedProbes((current) => ({
            ...current,
            ...Object.fromEntries(
              ports.map((port) => [port.key, { status: 'value' as const, value }]),
            ),
          }));
        })
        .catch((caught) => {
          if (cancelled) return;
          const detail = caught instanceof WorkerClientError ? caught.detail : undefined;
          const probe: SelectedPortProbe = {
            status: 'error',
            message: detail
              ? graphDiagnostic(locale, state.graph, detail, registry, false)
              : t('ui.valueUnavailable'),
          };
          setSelectedProbes((current) => ({
            ...current,
            ...Object.fromEntries(ports.map((port) => [port.key, probe])),
          }));
        });
    }
    return () => {
      cancelled = true;
    };
  }, [selectedProbeKey, computationKey, parsedInputs, shapeGroup, busy, locale]);
  const reshapeWiredDimValues = useMemo(() => {
    if (!selected || selected.component !== 'reshape') return undefined;
    const values: Record<string, number> = {};
    for (const port of ['d0', 'd1', 'd2', 'd3'] as const) {
      const probe = selectedProbes[`input:${port}`];
      if (probe?.status !== 'value' || !probe.value.ok || !probe.value.values) continue;
      if ((probe.value.shape?.length ?? 0) !== 0 || probe.value.values.length !== 1) continue;
      const raw = probe.value.values[0];
      const integer = Math.round(raw);
      if (!Number.isFinite(raw) || Math.abs(raw - integer) > 1e-3) continue;
      if (!Number.isSafeInteger(integer) || integer < 0) continue;
      values[port] = integer;
    }
    return values;
  }, [selected, selectedProbes]);
  const display = inside.at(-1)?.graph ?? state.graph;
  // "Not wired yet" is unfinished work, not a mistake: shown as a quiet note instead of in red.
  const SOFT = new Set(['missing_port', 'missing_input']);
  const errors = [
    ...(error?.node && !diagnostics.some((d) => d.node === error.node && d.key === error.key)
      ? [error]
      : []),
    ...diagnostics,
    ...probeErrors.filter((p) => !diagnostics.some((d) => d.node === p.node && d.key === p.key)),
  ].map((e) => ({
    ...e,
    soft: SOFT.has(e.key),
    node: diagnosticNode(state.graph, e),
    // Shown on the node itself, so no component-name prefix.
    message: graphDiagnostic(locale, state.graph, e, registry, false),
  }));
  // Component internals get their own framing; leaving restores the player's view.
  const outerView = useRef(state.viewport);
  useEffect(() => {
    if (inside.length) requestAnimationFrame(() => canvas.current?.fit());
  }, [inside.length]);
  const leaveInside = () => {
    const next = inside.slice(0, -1);
    setInside(next);
    if (!next.length)
      setState((st) =>
        editorReducer(st, { type: 'setViewport', viewport: outerView.current }, registry),
      );
  };
  // Packaging: selected parts become one reusable component in "My components".
  const [packaging, setPackaging] = useState<{ plan: PackagePlan; name: string }>();
  const packable = state.graph.nodes.filter(
    (n) => state.selection.includes(n.id) && !['input', 'output'].includes(n.component),
  );
  const selectedInstance =
    sandbox && state.selection.length === 1
      ? state.graph.nodes.find(
          (n) => n.id === state.selection[0] && findComponent(library, n.component),
        )
      : undefined;
  const portShape = (endpoint: GraphEndpoint) => {
    const node = state.graph.nodes.find((n) => n.id === endpoint.node);
    // Canvas previews carry each node's first output; other ports stay unknown here.
    if (!node || nodePorts(node, registry, 'outputs')[0] !== endpoint.port) return undefined;
    return values[endpoint.node]?.shape;
  };
  const startPackage = () => {
    if (!sandbox || busy || inside.length || !packable.length) return;
    const plan = planPackage(state.graph, state.selection);
    if (typeof plan === 'string') {
      sfx.play('reject');
      setError({ key: plan, params: {} });
      return;
    }
    setError(undefined);
    setPackaging({
      plan,
      name: uniqueComponentName(t('sandbox.components.defaultName'), library),
    });
  };
  const confirmPackage = (choice: PackageChoice) => {
    if (!packaging) return;
    const { plan } = packaging;
    const shapes: Record<string, number[]> = {};
    plan.inputs.forEach((port, i) => {
      const shape = portShape(port.source);
      if (shape) shapes[choice.inputs[i]] = [...shape];
    });
    plan.outputs.forEach((port, i) => {
      const shape = portShape(port.source);
      if (shape) shapes[choice.outputs[i]] = [...shape];
    });
    const result = applyPackage(state.graph, plan, {
      id: newComponentId(),
      name: choice.name,
      now: Date.now(),
      inputNames: choice.inputs,
      outputNames: choice.outputs,
      shapes,
    });
    setPackaging(undefined);
    latest.current.onProgress(addComponent(latest.current.progress, result.component));
    command({ type: 'replaceGraph', graph: result.graph, selection: [result.instance] });
    sfx.play('place');
  };
  const ungroup = (id: string) => {
    if (busy || inside.length) return;
    const result = ungroupInstance(state.graph, id, library);
    if (!result) return;
    command({ type: 'replaceGraph', graph: result.graph, selection: result.ids });
    sfx.play('place');
  };
  const changeLibrary = (change: (p: Progress) => Progress) =>
    latest.current.onProgress(change(latest.current.progress));
  const exportLibrary = (ids: string[]) => {
    const file = exportComponents(library, ids);
    const single = ids.length === 1 ? library.find((c) => c.id === ids[0])?.name : undefined;
    download(
      `${(single ?? t('sandbox.components.fileName')).trim() || 'components'}.components.json`,
      file,
    );
  };
  const importLibrary = async (file: File) => {
    const parsed = parseComponentsFile(await readFile(file), isGraphJSON);
    const result = importComponents(latest.current.progress, parsed, {
      newId: newComponentId,
      now: Date.now(),
    });
    latest.current.onProgress(result.progress);
    return t('sandbox.components.imported', {
      added: result.added,
      reused: result.reused,
      count: result.added,
    });
  };
  // The canvas hint steps back once the player has box- or Shift-selected several parts.
  const [selectHintSeen, setSelectHintSeen] = useState(readSelectHintSeen);
  useEffect(() => {
    if (sandbox && !selectHintSeen && state.selection.length > 1) {
      setSelectHintSeen(true);
      writeSelectHintSeen();
    }
  }, [sandbox, selectHintSeen, state.selection.length]);
  // Sandbox: the chart strip under the canvas remembers whether it was folded away.
  const [sbChartsOpen, setSbChartsOpen] = useState(() => readChartsOpen(CHARTS_OPEN_KEY));
  const toggleCharts = () =>
    setSbChartsOpen((open) => {
      writeChartsOpen(!open, CHARTS_OPEN_KEY);
      return !open;
    });
  // Levels: the task card on the left and the tests/training strip under the canvas can fold away.
  const [taskOpen, setTaskOpen] = useState(true);
  const [lvStripOpen, setLvStripOpen] = useState(() => readChartsOpen(LEVEL_STRIP_OPEN_KEY));
  const toggleLevelStrip = () =>
    setLvStripOpen((open) => {
      writeChartsOpen(!open, LEVEL_STRIP_OPEN_KEY);
      return !open;
    });
  // Errors the player closed the floating inspector on stay hidden until they change.
  const [dismissedErrors, setDismissedErrors] = useState<string>();
  const componentKeys = useRef({ startPackage, ungroup, selectedInstance });
  componentKeys.current = { startPackage, ungroup, selectedInstance };
  const inspect = (node: GraphNode) => {
    if (!inside.length) outerView.current = state.viewport;
    const def = registry.get(node.component);
    if (!def?.subgraph) return;
    try {
      const graph = expandComponentSubgraph(def, node.attrs ?? {})!;
      setInside((s) => [...s, { name: node.component, graph }]);
    } catch (e) {
      fail(e);
    }
  };
  const run = async () => {
    submittedGraph.current = structuredClone(state.graph);
    setError(undefined);
    setResult(undefined);
    try {
      if (level.kind === 'train') {
        setTrainingPlot(undefined);
        setLosses([]);
        setReport(undefined);
        stepToken.current++;
        setStepFlow(undefined);
        setTraining('running');
        await client.current?.start(level.id, state.graph, learningRate, optimizer, trainSteps);
      } else {
        setRunning(true);
        const r = await client.current?.evaluate(level.id, state.graph);
        if (!r) return;
        if (r.errorKey || !r.tests.length) {
          finish(r);
          return;
        }
        skip.current = false;
        for (let i = 0; i < r.tests.length; i++) {
          setVerify({ index: i, result: r });
          const at = testCaseLocation(r.tests, i, shapeGroups);
          if (at) selectCase(at.group, at.index);
          // Stop on the first failing case and leave its values on the canvas to debug.
          if (!r.tests[i].passed) break;
          if (!skip.current) sfx.play('pass', i);
          if (!skip.current) await new Promise((done) => setTimeout(done, STEP_MS));
        }
        setVerify(null);
        finish(r);
      }
    } catch (e) {
      setTraining('idle');
      fail(e);
    } finally {
      setRunning(false);
    }
  };

  const addPaletteComponent = (
    component: string,
    at: { x: number; y: number },
    findRoom: boolean,
  ) => {
    const attrs = defaults(
      component,
      registry.get(component),
      level.componentDefaults?.[component],
    );
    let position = { x: at.x - NODE_W / 2, y: at.y - 13 };
    if (findRoom) {
      // A drag drops exactly where the player let go; a click or keypress looks for room nearby.
      const placed = layoutGraph(state.graph, registry);
      const rects = state.graph.nodes.flatMap((n) => {
        const p = placed.get(n.id);
        return p ? [{ ...p, w: NODE_W, h: nodeHeight(n, registry) }] : [];
      });
      const h = nodeHeight({ id: '', component, attrs }, registry);
      position = freeSpot(position, NODE_W, h, rects);
    }
    command({ type: 'addNode', component, attrs, position });
    markSeen(componentSeenKey(component));
  };
  const activatePaletteComponent = (component: string) => {
    if (busy || inside.length) return;
    const rect = document.querySelector('.canvas')?.getBoundingClientRect();
    const at = rect
      ? canvas.current?.toGraph(rect.left + rect.width * 0.45, rect.top + rect.height * 0.45)
      : null;
    if (at) addPaletteComponent(component, at, true);
  };
  // Palette: press on an item and drag it onto the canvas; a plain click drops it near the middle.
  const startPaletteDrag = (component: string, e: React.PointerEvent) => {
    if (busy || inside.length || e.button !== 0) return;
    e.preventDefault();
    const pointerId = e.pointerId,
      sx = e.clientX,
      sy = e.clientY;
    let moved = false;
    setGhost({ component, x: sx, y: sy });
    const cleanup = () => {
      window.removeEventListener('pointermove', move);
      window.removeEventListener('pointerup', up);
      window.removeEventListener('pointercancel', cancel);
      window.removeEventListener('blur', cancel);
    };
    const cancel = () => {
      cleanup();
      setGhost(undefined);
    };
    const move = (ev: PointerEvent) => {
      if (ev.pointerId !== pointerId) return;
      if (Math.hypot(ev.clientX - sx, ev.clientY - sy) > 3) moved = true;
      setGhost({ component, x: ev.clientX, y: ev.clientY });
    };
    const up = (ev: PointerEvent) => {
      if (ev.pointerId !== pointerId) return;
      cancel();
      if (!moved) {
        activatePaletteComponent(component);
        return;
      }
      const at = canvas.current?.toGraph(ev.clientX, ev.clientY);
      if (at) addPaletteComponent(component, at, false);
    };
    window.addEventListener('pointermove', move);
    window.addEventListener('pointerup', up);
    window.addEventListener('pointercancel', cancel);
    window.addEventListener('blur', cancel);
  };

  const insertExpression = () => {
    try {
      const variables = Object.fromEntries(
        state.graph.nodes
          .filter((n) => n.component === 'input')
          .map((n) => [String(n.attrs?.name), { node: n.id, port: 'out' }]),
      );
      // Every available single-output component can be called by name, e.g. exp(x).
      const functions = Object.fromEntries(
        available.flatMap((name) => {
          const def = registry.get(name);
          return def && def.inputs.length > 0 && def.outputs.length === 1
            ? [[name, { component: name, inputs: def.inputs, output: def.outputs[0] }]]
            : [];
        }),
      );
      const fragment = parseExpression(expression, {
        variables,
        functions,
        // a - b / a / b become one sub / div node once the player has built them.
        operators: componentOperators(available),
        availableComponents: available,
      });
      const y = Math.max(...state.graph.nodes.map((n) => position(n).y), 0) + 160;
      const target =
        state.graph.nodes.find(
          (node) =>
            node.component === 'output' &&
            !state.graph.edges.some((edge) => edge.to.node === node.id),
        ) ?? state.graph.nodes.find((node) => node.component === 'output')!;
      command({
        type: 'insertExpression',
        expression: fragment,
        position: { x: 60, y },
        to: { node: target.id, port: 'x' },
      });
      markSeen(
        ...fragment.nodes
          .map((node) => node.component)
          .filter((component) => available.includes(component))
          .map(componentSeenKey),
      );
      setExpression('');
    } catch (e) {
      fail(e);
    }
  };

  const playerComponents = available.filter((name) => progress.unlockedComponents.includes(name));
  const presets = available.filter(
    (name) => !playerComponents.includes(name) && (level.presets ?? []).includes(name),
  );
  const primitives = available.filter(
    (name) =>
      !playerComponents.includes(name) && !presets.includes(name) && !isCustomComponent(name),
  );
  const outputNodes = state.graph.nodes.filter((node) => node.component === 'output');
  const outputValues = Object.fromEntries(
    outputNodes.map((node) => [String(node.attrs?.name), values[node.id]]),
  );
  const outputActuals = Object.fromEntries(
    Object.entries(outputValues).flatMap(([name, value]) =>
      value?.shape && value.values
        ? [[name, { shape: [...value.shape], values: [...value.values] }]]
        : [],
    ),
  ) as Record<string, ExpectedValue>;
  const outputActual = outputActuals[level.interface.output];
  const changeScalarInputs = (changes: Readonly<Record<string, string>>) => {
    setInputCase('');
    setValues((current) => {
      const next = { ...current };
      outputNodes.forEach((node) => delete next[node.id]);
      return next;
    });
    setInputs((current) => ({ ...current, ...changes }));
  };
  const changeScalarInput = (name: string, value: string) => changeScalarInputs({ [name]: value });
  const canEdit = !busy && !inside.length;
  const coaching =
    level.id === '0-1' && !progress.passed.includes('0-1') && !coachSkipped && !inside.length;
  // The empty-canvas hint is for the very first look only: any edit (even wiring x straight to y)
  // or any history at all hides it for good.
  const untouched =
    !state.graph.edges.length &&
    !state.past.length &&
    state.graph.nodes.every((n) => ['input', 'output'].includes(n.component));
  // Sandbox: nothing wired yet (history or not), so the starter offer stays until the first wire.
  const bare =
    !state.graph.edges.length &&
    state.graph.nodes.every((n) => ['input', 'output'].includes(n.component));
  const threshold = level.kind === 'train' && !sandbox ? level.threshold.loss : undefined;
  // The expression box is a tool you earn at the end of chapter 1; early levels are about wiring.
  const expressionUnlocked = isExpressionUnlocked(progress, gameLevels);
  // Not on levels up to and including the one that teaches backprop by hand: no spoilers.
  const autodiffLevel = gameLevels.findIndex((l) =>
    l.unlockFeatures?.includes('levels.features.autodiff'),
  );
  const gradientViewShown =
    !('derivativeInputs' in level && level.derivativeInputs?.length) &&
    isAutodiffUnlocked(progress, gameLevels) &&
    gameLevels.findIndex((l) => l.id === level.id) > autodiffLevel;
  const ioShapes = Object.fromEntries(
    state.graph.nodes.flatMap((n) =>
      n.component === 'input'
        ? [[n.id, inputShapes[String(n.attrs?.name)] ?? []]]
        : n.component === 'output'
          ? [
              [
                n.id,
                shapeGroup
                  ? (expected?.[String(n.attrs?.name)]?.shape ?? [])
                  : (levelOutputShapes(level)[String(n.attrs?.name)] ?? []),
              ],
            ]
          : [],
    ),
  );
  const shown = verify ? verify.result : result;
  const shownTests = verify ? verify.result.tests.slice(0, verify.index + 1) : result?.tests;
  const sbTrain: SandboxTrainProps | undefined =
    sandbox && level.kind === 'train'
      ? {
          t,
          locale,
          backend,
          training,
          locked: running || !!inside.length,
          losses,
          report,
          steps: trainSteps ?? level.steps,
          stepsRange: stepsTunable ?? { min: 1, max: level.steps },
          learningRate: learningRate ?? level.optimizer.learningRate,
          learningRateRange: tunable ?? { min: 0.0001, max: 1 },
          optimizer: optimizer ?? level.optimizer.kind,
          plot,
          view: sandbox.view,
          stepPhase: stepFlow
            ? t(`ui.stepPhase.${stepFlow.phase}`, {
                loss: compact(locale, stepFlow.trace.loss),
              })
            : undefined,
          format: (v) => compact(locale, v),
          onRun: () => void run(),
          onPauseResume: () => {
            const next = training === 'running' ? 'paused' : 'running';
            void (next === 'paused' ? client.current?.pause() : client.current?.resume())
              ?.then(() => setTraining(next))
              .catch(fail);
          },
          onStop: () =>
            void client.current
              ?.stop()
              .then(() => setTraining('idle'))
              .catch(fail),
          onStep: () => void stepOnce(),
          onReset: resetSteps,
          onSteps: setTrainSteps,
          onLearningRate: setLearningRate,
          onOptimizer: setOptimizer,
        }
      : undefined;
  const hardErrors = errors.filter((e) => !e.node && !e.soft);
  const hasErrors = !!(error || state.error || hardErrors.length);
  const errorKey = hasErrors
    ? JSON.stringify([error ?? null, state.error ?? null, hardErrors.map((e) => e.message)])
    : '';
  // Levels always list errors; the sandbox inspector can be closed on them.
  const showErrors = hasErrors && errorKey !== dismissedErrors;
  const inspector = (
    <>
      {showErrors && (error || state.error) && (
        <p role="alert" className="status status-fail">
          {graphDiagnostic(locale, state.graph, error ?? { key: state.error! }, registry)}
        </p>
      )}
      {showErrors &&
        hardErrors.map((e, i) => (
          <p className="status status-fail" key={i}>
            {e.message}
          </p>
        ))}
      {selected && !inside.length && (
        <SelectedNodeIO
          t={t}
          locale={locale}
          node={selected}
          ports={selectedPorts}
          probes={selectedProbes}
          errors={errors}
        />
      )}
      {selected && canEdit && (
        <Properties
          key={selected.id}
          node={selected}
          connectedInputs={state.graph.edges
            .filter((edge) => edge.to.node === selected.id)
            .map((edge) => edge.to.port)}
          wiredDimValues={reshapeWiredDimValues}
          definition={registry.get(selected.component)}
          t={t}
          onChange={(attrs) => command({ type: 'setAttrs', id: selected.id, attrs, replace: true })}
        />
      )}
    </>
  );
  const inspectorOpen = !!(selected && !inside.length) || showErrors;
  const levelPassed = progress.passed.includes(level.id);
  const lvTrainCols =
    level.kind === 'train'
      ? 2 + (level.data || plot || level.sequenceProbe ? 1 : 0) + (level.generates ? 1 : 0)
      : 1;
  const closeInspector = () => {
    setDismissedErrors(errorKey);
    if (state.selection.length) command({ type: 'select', ids: [], shift: false });
  };

  return (
    <main className={`workspace ws-a${sandbox ? ' is-sandbox' : ''}`}>
      {sandbox && sbTrain && (
        <div className="sb-bar" role="toolbar" aria-label={t('sandbox.title')}>
          {sandbox.barHead}
          <span className="spacer" />
          <SandboxTransport {...sbTrain} />
          <span className="sb-bar-sep" aria-hidden="true" />
          <button
            className="btn btn-small sb-bar-btn"
            aria-haspopup="dialog"
            onClick={() => sandbox.openDialog('data')}
          >
            ▦ {t('sandbox.tab.data')}
            <span className="tag">{sandbox.taskLabel}</span>
          </button>
          <button
            className="btn btn-small sb-bar-btn"
            aria-haspopup="dialog"
            onClick={() => sandbox.openDialog('saves')}
          >
            ⛁ {t('sandbox.tab.saves')}
          </button>
        </div>
      )}
      {!sandbox && (
        <div className="sb-bar lv-bar" role="toolbar" aria-label={t(level.titleKey)}>
          <div className="sb-bar-head">
            <span className="level-id lv-bar-code">{entry.code}</span>
            <h1 className="lv-bar-title">{t(level.titleKey)}</h1>
            {levelPassed && <span className="tag lv-bar-passed">✓ {t('ui.passed')}</span>}
          </div>
          <span className="spacer" />
          {level.kind !== 'train' && (
            <span className="label lv-bar-parts">
              {t('ui.partCount', {
                count: state.graph.nodes.filter((n) => !['input', 'output'].includes(n.component))
                  .length,
              })}
            </span>
          )}

          <div className="sb-bar-train">
            <div
              className="sb-transport lv-transport"
              role="group"
              aria-label={t(level.kind === 'train' ? 'ui.training' : 'ui.tests')}
            >
              {verify ? (
                <button className="btn btn-primary sb-run" onClick={() => (skip.current = true)}>
                  ⏭ {t('ui.skip')}
                </button>
              ) : (
                <button
                  className="btn btn-primary sb-run ws-run"
                  disabled={busy || running || !!inside.length}
                  onClick={() => void run()}
                >
                  ▶ {t(level.kind === 'train' ? 'ui.start' : 'ui.runTests')}
                </button>
              )}
              {level.kind === 'train' && !busy && (
                <>
                  <button
                    className="btn"
                    title={t('ui.stepHelp')}
                    disabled={running || !!inside.length}
                    onClick={() => void stepOnce()}
                  >
                    ⏯ {t('ui.stepOnce')}
                  </button>
                  {losses.length > 0 && (
                    <button className="btn" onClick={resetSteps}>
                      ↺ {t('ui.resetParams')}
                    </button>
                  )}
                </>
              )}
              {busy && (
                <>
                  <button
                    className="btn"
                    onClick={() => {
                      const next = training === 'running' ? 'paused' : 'running';
                      void (next === 'paused' ? client.current?.pause() : client.current?.resume())
                        ?.then(() => setTraining(next))
                        .catch(fail);
                    }}
                  >
                    {t(training === 'running' ? 'ui.pause' : 'ui.resume')}
                  </button>
                  <button
                    className="btn btn-danger"
                    onClick={() =>
                      void client.current
                        ?.stop()
                        .then(() => setTraining('idle'))
                        .catch(fail)
                    }
                  >
                    {t('ui.stop')}
                  </button>
                </>
              )}
            </div>

            {level.kind === 'train' && (
              <div className="sb-progress" aria-hidden={!report}>
                <div className="sb-progress-bar">
                  <span
                    style={{
                      width: `${report ? Math.min(100, (100 * report.step) / (trainSteps ?? level.steps)) : 0}%`,
                    }}
                  />
                </div>
                <span className="sb-progress-text">
                  {report
                    ? t('sandbox.train.progress', {
                        step: formatNumber(locale, report.step),
                        total: formatNumber(locale, trainSteps ?? level.steps),
                      })
                    : t('sandbox.train.idle')}
                </span>
              </div>
            )}
          </div>
          {levelPassed && onNext && (
            <>
              <span className="sb-bar-sep" aria-hidden="true" />
              <button className="btn btn-small lv-next" onClick={onNext}>
                {t('ui.nextLevel')} →
              </button>
            </>
          )}
        </div>
      )}
      <aside className="panel panel-left">
        {sandbox ? null : (
          <section className={`lv-task${taskOpen ? '' : ' is-closed'}`}>
            <button
              className="lv-task-head"
              aria-expanded={taskOpen}
              onClick={() => setTaskOpen((o) => !o)}
            >
              <span className="sb-strip-caret" aria-hidden="true">
                {taskOpen ? '▾' : '▸'}
              </span>
              <span className="lv-task-title">{t('ui.task')}</span>
              <span className="level-id">{`LEVEL ${entry.code}`}</span>
            </button>
            {taskOpen && (
              <div className="section lv-task-body">
                <div className="level-desc">
                  <MathText text={t(level.descriptionKey)} />
                </div>
                <LevelFigure levelId={level.id} t={t} />
                <TemporalBenchmarkEvidence levelId={level.id} locale={locale} t={t} />
                {level.par !== undefined && <p className="hint">{t('ui.par', { n: level.par })}</p>}
                {lossLandscape && (
                  <LossLandscapePlot
                    key={level.id}
                    t={t}
                    levelId={level.id}
                    inputs={'invalid' in parsedInputs ? {} : parsedInputs}
                    actual={outputActual}
                    onPick={(changes) =>
                      changeScalarInputs(
                        Object.fromEntries(
                          Object.entries(changes).map(([name, value]) => [name, String(value)]),
                        ),
                      )
                    }
                  />
                )}
                {plotInput && level.kind !== 'train' && (
                  <FunctionPlot
                    key={level.id}
                    t={t}
                    level={level}
                    input={plotInput}
                    x={'invalid' in parsedInputs ? undefined : parsedInputs[plotInput]?.[0]}
                    inputs={'invalid' in parsedInputs ? {} : parsedInputs}
                    actual={outputActual?.values[0]}
                    onPick={(x) => changeScalarInput(plotInput, String(x))}
                  />
                )}
                {secantPlot && !('invalid' in parsedInputs) && (
                  <SecantPlot
                    key={level.id}
                    t={t}
                    x={parsedInputs.x?.[0]}
                    h={parsedInputs.h?.[0]}
                    actual={outputActual?.values[0]}
                    onChange={(changes) =>
                      changeScalarInputs(
                        Object.fromEntries(
                          Object.entries(changes).map(([name, value]) => [name, String(value)]),
                        ),
                      )
                    }
                  />
                )}
                {surfaceInputs && level.kind !== 'train' && (
                  <GradientSurfacePlot
                    key={level.id}
                    t={t}
                    level={level}
                    names={surfaceInputs}
                    inputs={'invalid' in parsedInputs ? {} : parsedInputs}
                    actual={outputActuals}
                    onPick={(next) =>
                      changeScalarInputs(
                        Object.fromEntries(
                          Object.entries(next).map(([name, value]) => [name, String(value)]),
                        ),
                      )
                    }
                  />
                )}
                {transformKind && transformInput && (
                  <TensorTransformView
                    kind={transformKind}
                    values={transformInput}
                    targets={transformTargets}
                    shape={inputShapes[transformInputName] ?? []}
                    t={t}
                    format={(value) => compact(locale, value)}
                  />
                )}
                {level.hintsKeys?.slice(0, hintsShown).map((key, i) => (
                  <div className="hint hint-open" key={key}>
                    <span className="hint-n">{i + 1}</span>
                    <div className="hint-text">
                      <MathText text={t(key)} />
                    </div>
                  </div>
                ))}
                {hintsShown < (level.hintsKeys?.length ?? 0) && (
                  <button className="hint-toggle" onClick={() => setHintsShown((n) => n + 1)}>
                    {t('ui.showHint', { n: hintsShown + 1 })}
                  </button>
                )}
                {(levelPapers[level.id] || levelLearningResources[level.id]) && (
                  <div className="further-reading">
                    {levelPapers[level.id] && (
                      <div className="papers">
                        <h2 className="label">{t('ui.papers')}</h2>
                        <ul>
                          {levelPapers[level.id].map((paper) => (
                            <li key={paper.url}>
                              <a href={paper.url} target="_blank" rel="noreferrer">
                                {paper.title}
                              </a>
                              <span className="paper-meta">
                                {paper.authors} · {paper.year}
                              </span>
                            </li>
                          ))}
                        </ul>
                      </div>
                    )}
                    {levelLearningResources[level.id] && (
                      <div className="learning-resources">
                        <h2 className="label">{t('ui.learnMore')}</h2>
                        <ul>
                          {levelLearningResources[level.id].map((resource) => (
                            <li key={resource.titleKey}>
                              <a href={resource.url[locale]} target="_blank" rel="noreferrer">
                                {t(resource.titleKey)}
                              </a>
                              <span className="paper-meta">{t(resource.descriptionKey)}</span>
                            </li>
                          ))}
                        </ul>
                      </div>
                    )}
                  </div>
                )}
              </div>
            )}
          </section>
        )}
        <section className="section component-library">
          <h2 className="label">{t('ui.components')}</h2>
          {sandbox && (
            <MyComponents
              t={t}
              library={library}
              disabled={!canEdit}
              usage={(id) => componentUsage(progress, id)}
              onPress={startPaletteDrag}
              onActivate={activatePaletteComponent}
              onRename={(id, name) =>
                changeLibrary((p) => renameComponent(p, id, name, Date.now()))
              }
              onDelete={(id) => changeLibrary((p) => removeComponent(p, id))}
              onExport={exportLibrary}
              onImport={importLibrary}
            />
          )}
          <ComponentPalette
            entries={[
              ...primitives.map((name) => ({
                name,
                isNew: isNewComponent(seenFeatures, name),
              })),
              ...playerComponents.map((name) => ({
                name,
                player: true,
                isNew: isNewComponent(seenFeatures, name),
              })),
              ...(level.unlockComponents ?? []).map((name) => ({ name, locked: true })),
              ...presets.map((name) => ({
                name,
                isNew: isNewComponent(seenFeatures, name),
              })),
            ]}
            t={t}
            disabled={!canEdit}
            onPress={startPaletteDrag}
            onActivate={activatePaletteComponent}
          />
        </section>
        {expressionUnlocked && (
          <form
            className="section expression"
            onSubmit={(e) => {
              e.preventDefault();
              insertExpression();
            }}
          >
            <label className="label" htmlFor="expression">
              {t('ui.expression')}
              {!seenFeatures.includes('expression') && <span className="new-badge">NEW</span>}
            </label>
            <div className="expression-row">
              <input
                id="expression"
                className="field"
                value={expression}
                placeholder={t('ui.expressionPlaceholder')}
                disabled={!canEdit}
                autoComplete="off"
                spellCheck={false}
                onFocus={() => markSeen('expression')}
                onChange={(e) => setExpression(e.target.value)}
              />
              <button className="btn" disabled={!canEdit || !expression.trim()}>
                ↵
              </button>
            </div>
            <p className="hint">{t('ui.expressionHelp')}</p>
          </form>
        )}
        <p className="hint help">{t(sandbox ? 'sandbox.help' : 'ui.help')}</p>
      </aside>

      <section className="canvas-wrap">
        <Canvas
          ref={canvas}
          registry={registry}
          viewport={state.viewport}
          onViewport={(viewport) =>
            setState((s) => editorReducer(s, { type: 'setViewport', viewport }, registry))
          }
          graph={display}
          selected={inside.length ? [] : state.selection}
          marqueeOnDrag={!!sandbox && !inside.length}
          readonly={!canEdit}
          t={t}
          errors={inside.length ? [] : errors}
          values={inside.length ? null : (flowValues ?? values)}
          flow={inside.length ? undefined : flow}
          ioShapes={inside.length ? undefined : ioShapes}
          onSelect={(ids, shift) => command({ type: 'select', ids, shift })}
          onMove={(positions) => command({ type: 'moveNodes', positions })}
          onDeleteEdge={(index) => command({ type: 'disconnect', edge: state.graph.edges[index] })}
          onDeleteNode={(id) => {
            command({ type: 'select', ids: [id], shift: false });
            command({ type: 'removeNodes', ids: [id] });
          }}
          onConnect={(from, to, previous) => {
            const base = {
              ...state.graph,
              edges: state.graph.edges.filter(
                (e) =>
                  !(e.to.node === to.node && e.to.port === to.port) &&
                  !(previous && e.to.node === previous.node && e.to.port === previous.port),
              ),
            };
            if (connectionError(base, { from, to }, registry) === 'cycle') {
              sfx.play('reject');
              setShake((s) => ({ node: to.node, tick: (s?.tick ?? 0) + 1 }));
              setError({ key: 'cycle', params: {} });
              return;
            }
            if (previous) {
              const edge = state.graph.edges.find(
                (e) => e.to.node === previous.node && e.to.port === previous.port,
              );
              if (edge) command({ type: 'rewire', edge, from, to });
            } else command({ type: 'connect', from, to });
          }}
          onInspect={inspect}
          shake={shake}
        />
        <div className="canvas-toolbar">
          <button
            className="tool-btn"
            title={t('ui.undo')}
            aria-label={t('ui.undo')}
            disabled={!canEdit || !state.past.length}
            onClick={() => command({ type: 'undo' })}
          >
            ↶
          </button>
          <button
            className="tool-btn"
            title={t('ui.redo')}
            aria-label={t('ui.redo')}
            disabled={!canEdit || !state.future.length}
            onClick={() => command({ type: 'redo' })}
          >
            ↷
          </button>
          <span className="tool-sep" />
          <button
            className="tool-btn"
            title={t('ui.zoomOut')}
            aria-label={t('ui.zoomOut')}
            onClick={() =>
              setState((s) =>
                editorReducer(
                  s,
                  {
                    type: 'setViewport',
                    viewport: { ...s.viewport, zoom: Math.max(0.25, s.viewport.zoom / 1.2) },
                  },
                  registry,
                ),
              )
            }
          >
            −
          </button>
          <span className="tool-zoom">{Math.round(state.viewport.zoom * 100)}%</span>
          <button
            className="tool-btn"
            title={t('ui.zoomIn')}
            aria-label={t('ui.zoomIn')}
            onClick={() =>
              setState((s) =>
                editorReducer(
                  s,
                  {
                    type: 'setViewport',
                    viewport: { ...s.viewport, zoom: Math.min(2, s.viewport.zoom * 1.2) },
                  },
                  registry,
                ),
              )
            }
          >
            +
          </button>
          <button
            className="tool-btn tool-wide"
            title={t('ui.fit')}
            onClick={() => canvas.current?.fit()}
          >
            {t('ui.fit')}
          </button>
          {gradientViewShown && (
            <>
              <span className="tool-sep" />
              <button
                className={`tool-btn tool-wide tool-grad ${seenFeatures.includes('autodiff') ? '' : 'is-new'}`}
                title={t(
                  level.kind === 'train' && level.chapter !== '3' && level.id !== 'xor'
                    ? 'worker.training_gradient_unavailable'
                    : 'gradView.openHint',
                )}
                disabled={
                  busy ||
                  !!inside.length ||
                  errors.some((e) => !e.soft) ||
                  (level.kind === 'train' && level.chapter !== '3' && level.id !== 'xor')
                }
                onClick={() => {
                  markSeen('autodiff');
                  openGradientView(state.graph);
                }}
              >
                ∂ {t('gradView.open')}
                {!seenFeatures.includes('autodiff') && <span className="new-badge">NEW</span>}
              </button>
            </>
          )}
        </div>
        {sandbox && canEdit && state.selection.length === 0 && (
          <SelectHint t={t} quiet={selectHintSeen} />
        )}
        {sandbox && canEdit && state.selection.length > 0 && (
          <div
            className="canvas-actions"
            role="toolbar"
            aria-label={t('sandbox.components.actions')}
          >
            <span className="canvas-actions-count">
              {t('sandbox.components.selected', {
                count: state.selection.length,
                n: state.selection.length,
              })}
            </span>
            <span className="tool-sep" />
            <button
              className="tool-btn tool-wide tool-package"
              title={
                packable.length
                  ? t('sandbox.components.packageHelp')
                  : t('sandbox.select.packageIoOnly')
              }
              disabled={!packable.length}
              onClick={startPackage}
            >
              ⊞ {t('sandbox.components.package')}
            </button>
            {selectedInstance && (
              <>
                <span className="tool-sep" />
                <button
                  className="tool-btn tool-wide"
                  title={t('sandbox.components.openHelp')}
                  onClick={() => inspect(selectedInstance)}
                >
                  {t('sandbox.components.open')}
                </button>
                <button
                  className="tool-btn tool-wide"
                  title={t('sandbox.components.ungroupHelp')}
                  onClick={() => ungroup(selectedInstance.id)}
                >
                  ⇱ {t('sandbox.components.ungroup')}
                </button>
              </>
            )}
            <span className="tool-sep" />
            <button
              className="tool-btn tool-wide tool-clear"
              title={t('sandbox.select.clearHelp')}
              onClick={() => command({ type: 'select', ids: [], shift: false })}
            >
              {t('sandbox.select.clear')}
            </button>
          </div>
        )}
        {inside.length > 0 && (
          <div className="canvas-crumb">
            <button className="btn" onClick={leaveInside}>
              ← {t('ui.back')}
            </button>
            <span>
              {inside.map((v) => t(`components.${v.name}`)).join(' / ')} · {t('ui.readonly')}
            </span>
          </div>
        )}
        {coaching ? (
          <Coach
            t={t}
            graph={state.graph}
            onSkip={() => {
              setCoachSkipped(true);
              try {
                localStorage.setItem('differentiable.coach', 'skipped');
              } catch {
                // The walkthrough just comes back next visit.
              }
            }}
          />
        ) : sandbox ? (
          bare &&
          !inside.length &&
          !busy && (
            <div className="sb-canvas-empty" role="note">
              <h2>{t('sandbox.canvas.title')}</h2>
              <p>{t('sandbox.canvas.body')}</p>
              <div className="btn-row">
                <button
                  className="btn btn-primary"
                  onClick={() => {
                    command({ type: 'replaceGraph', graph: sandbox.starter() });
                    requestAnimationFrame(() => canvas.current?.fit());
                  }}
                >
                  ✦ {t('sandbox.canvas.starter')}
                </button>
              </div>
              <p className="hint">{t('sandbox.canvas.starterHint')}</p>
            </div>
          )
        ) : (
          untouched && !inside.length && <div className="canvas-hint">{t('ui.emptyCanvas')}</div>
        )}
        {inspectorOpen && (
          <FloatingInspector t={t} onClose={closeInspector}>
            {inspector}
          </FloatingInspector>
        )}
      </section>

      {sbTrain && (
        <section className={`sb-strip${sbChartsOpen ? '' : ' is-closed'}`}>
          <button className="sb-strip-head" aria-expanded={sbChartsOpen} onClick={toggleCharts}>
            <span className="sb-strip-caret" aria-hidden="true">
              {sbChartsOpen ? '▾' : '▸'}
            </span>
            <span className="sb-strip-title">{t('sandbox.charts.title')}</span>
            <span className="sb-strip-meta">
              {t('ui.loss')} <b>{report ? compact(locale, report.loss) : '—'}</b>
            </span>
            {sbTrain.stepPhase && <span className="sb-strip-phase">{sbTrain.stepPhase}</span>}
            <span className="spacer" />
            <span className="sb-strip-toggle">
              {t(sbChartsOpen ? 'sandbox.charts.collapse' : 'sandbox.charts.expand')}
            </span>
          </button>
          {sbChartsOpen && (
            <div className="sb-strip-body">
              <SandboxCharts {...sbTrain} />
              <div className="sb-card sb-card-settings">
                <SandboxSettings {...sbTrain} />
              </div>
            </div>
          )}
        </section>
      )}
      {!sandbox && (
        <section
          className={`sb-strip lv-strip${lvStripOpen ? '' : ' is-closed'}`}
          style={
            { '--lv-cols': level.kind === 'train' ? lvTrainCols : probing ? 2 : 1 } as CSSProperties
          }
        >
          <button className="sb-strip-head" aria-expanded={lvStripOpen} onClick={toggleLevelStrip}>
            <span className="sb-strip-caret" aria-hidden="true">
              {lvStripOpen ? '▾' : '▸'}
            </span>
            <span className="sb-strip-title">
              {t(
                level.kind === 'train' ? 'ui.training' : probing ? 'ui.valuesAndTests' : 'ui.tests',
              )}
            </span>
            {level.kind === 'train' ? (
              <span className="sb-strip-meta">
                {t('ui.loss')} <b>{report ? compact(locale, report.loss) : '—'}</b>
              </span>
            ) : (
              shown &&
              shown.tests.length > 0 &&
              !verify && (
                <span className={`sb-strip-meta ${shown.passed ? 'is-pass' : 'is-fail'}`}>
                  {shown.passed ? '✓ ' : '✗ '}
                  {t(shown.passed ? 'ui.passedCount' : 'ui.failedCount', {
                    passed: shown.tests.filter((r) => r.passed).length,
                    count: shown.tests.length,
                  })}
                </span>
              )
            )}
            <span className="spacer" />
            <span className="sb-strip-toggle">
              {t(lvStripOpen ? 'sandbox.charts.collapse' : 'sandbox.charts.expand')}
            </span>
          </button>
          {lvStripOpen && (
            <div className="lv-strip-body">
              {level.kind === 'train' ? (
                <>
                  {(level.data || plot || level.sequenceProbe) && (
                    <div className="sb-card lv-card lv-card-data">
                      {level.data ? (
                        <DatasetCard
                          t={t}
                          data={level.data}
                          inputs={level.interface.inputs}
                          plot={plot}
                        />
                      ) : (
                        plot && (
                          <DataPlot
                            data={plot}
                            label={t(
                              level.sequenceProbe
                                ? `ui.probe.${level.sequenceProbe}.label`
                                : 'ui.data',
                            )}
                            axisLabels={
                              level.sequenceProbe
                                ? {
                                    x: t(`ui.probe.${level.sequenceProbe}.x`),
                                    y: t(`ui.probe.${level.sequenceProbe}.y`),
                                  }
                                : undefined
                            }
                          />
                        )
                      )}
                      {level.sequenceProbe && (
                        <>
                          <p className="hint">{t(`ui.probe.${level.sequenceProbe}.help`)}</p>
                          <SequenceTry
                            key={level.id}
                            t={t}
                            kind={level.sequenceProbe}
                            length={level.interface.inputs.x?.[1] ?? 1}
                            refreshKey={[
                              computationKey,
                              report ? Math.floor(report.step / 25) : -1,
                              training,
                            ]}
                            predict={(rows) => {
                              const c = client.current;
                              if (!c) return Promise.reject(new Error('no worker'));
                              return c.predict(level.id, state.graph, rows);
                            }}
                          />
                        </>
                      )}
                    </div>
                  )}
                  <div className="sb-card lv-card lv-card-loss">
                    <LossChart
                      losses={losses}
                      threshold={threshold}
                      label={t('ui.loss')}
                      thresholdLabel={t('ui.threshold')}
                    />
                    <dl className="kv train-stats">
                      <dt>{t('ui.steps')}</dt>
                      <dd>{report ? formatNumber(locale, report.step) : '—'}</dd>
                      <dt>{t('ui.loss')}</dt>
                      <dd>{report ? compact(locale, report.loss) : '—'}</dd>
                      <dt>{t('ui.accuracy')}</dt>
                      <dd>
                        {report?.accuracy !== undefined
                          ? formatNumber(locale, report.accuracy, {
                              style: 'percent',
                              maximumFractionDigits: 1,
                            })
                          : '—'}
                      </dd>
                      <dt>{t('ui.backend')}</dt>
                      <dd>{t(`backend.${backend}`)}</dd>
                    </dl>
                    {stepFlow && (
                      <p className="step-phase">
                        <span
                          className={`is-${stepFlow.phase === 'backward' ? 'backward' : 'forward'}`}
                        >
                          {t(`ui.stepPhase.${stepFlow.phase}`, {
                            loss: compact(locale, stepFlow.trace.loss),
                          })}
                        </span>
                      </p>
                    )}
                    {shown && shownTests && (
                      <div className="results">
                        {verify ? (
                          <p className="status">
                            {t('ui.verifying', {
                              n: verify.index + 1,
                              count: verify.result.tests.length,
                            })}
                          </p>
                        ) : sandbox || shown.tests.length === 0 ? null : (
                          <p className={`status ${shown.passed ? 'status-pass' : 'status-fail'}`}>
                            {shown.passed ? '✓ ' : '✗ '}
                            {t(shown.passed ? 'ui.passedCount' : 'ui.failedCount', {
                              passed: shown.tests.filter((r) => r.passed).length,
                              count: shown.tests.length,
                            })}
                          </p>
                        )}
                        {level.kind !== 'train' && (
                          <div className="table-scroll">
                            <table className="table">
                              <thead>
                                <tr>
                                  <th>#</th>
                                  <th>{t('ui.expected')}</th>
                                  <th>{t('ui.actual')}</th>
                                  <th />
                                </tr>
                              </thead>
                              <tbody>
                                {shownTests.map((r, i) => (
                                  <tr
                                    // Fixed and generated cases can share an id; the row index keeps keys unique.
                                    key={`${i}:${r.id}`}
                                    className={
                                      verify && i === verify.index
                                        ? 'is-current'
                                        : !verify && testCaseLocation(shown.tests, i, shapeGroups)
                                          ? 'is-pickable'
                                          : undefined
                                    }
                                    title={
                                      !verify && testCaseLocation(shown.tests, i, shapeGroups)
                                        ? t('ui.showCase')
                                        : undefined
                                    }
                                    onClick={() => {
                                      const at =
                                        !verify && testCaseLocation(shown.tests, i, shapeGroups);
                                      if (at) selectCase(at.group, at.index);
                                    }}
                                  >
                                    <td>{i + 1}</td>
                                    <td title={fullValues(r.expected)}>
                                      {listText(locale, r.expected, 2)}
                                    </td>
                                    <td
                                      title={fullValues(r.actual)}
                                      className={r.errorKey ? 'cell-error' : undefined}
                                    >
                                      {r.errorKey
                                        ? graphDiagnostic(locale, state.graph, {
                                            key: r.errorKey,
                                            params: r.errorParams,
                                          })
                                        : listText(locale, r.actual, 2)}
                                    </td>
                                    <td className={r.passed ? 'ok' : 'err'}>
                                      {verify && i === verify.index && r.passed
                                        ? '·'
                                        : r.passed
                                          ? '✓'
                                          : '✗'}
                                    </td>
                                  </tr>
                                ))}
                              </tbody>
                            </table>
                          </div>
                        )}
                      </div>
                    )}
                  </div>
                  <div className="sb-card lv-card lv-card-settings">
                    {optimizers && optimizers.length > 1 && (
                      <div className="opt-switch" role="radiogroup" aria-label={t('ui.optimizer')}>
                        <span className="label">{t('ui.optimizer')}</span>
                        <div className="seg">
                          {optimizers.map((kind) => (
                            <button
                              key={kind}
                              role="radio"
                              aria-checked={kind === optimizer}
                              className={`seg-btn${kind === optimizer ? ' is-on' : ''}`}
                              disabled={busy}
                              onClick={() => setOptimizer(kind)}
                            >
                              {t(`ui.optimizer.${kind}`)}
                            </button>
                          ))}
                        </div>
                      </div>
                    )}
                    {tunable && learningRate !== undefined && (
                      <label className="lr-control">
                        <span className="lr-control-head">
                          <span className="label">{t('ui.learningRate')}</span>
                          <output>η = {compact(locale, learningRate)}</output>
                        </span>
                        <input
                          type="range"
                          min={Math.log10(tunable.min)}
                          max={Math.log10(tunable.max)}
                          step={0.01}
                          value={Math.log10(learningRate)}
                          disabled={busy}
                          onChange={(e) =>
                            setLearningRate(
                              Number(Number(10 ** Number(e.target.value)).toPrecision(2)),
                            )
                          }
                        />
                        <span className="lr-scale">
                          <span>{compact(locale, tunable.min)}</span>
                          <span>{compact(locale, tunable.max)}</span>
                        </span>
                      </label>
                    )}
                    {stepsTunable && trainSteps !== undefined && (
                      <label className="steps-control">
                        <span className="lr-control-head">
                          <span className="label">{t('ui.trainSteps')}</span>
                          <output>{formatNumber(locale, trainSteps)}</output>
                        </span>
                        <input
                          className="field"
                          type="number"
                          min={stepsTunable.min}
                          max={stepsTunable.max}
                          step={1}
                          value={trainSteps}
                          disabled={busy}
                          onChange={(e) => setTrainSteps(Number(e.target.value))}
                        />
                        <span className="lr-scale">
                          <span>{formatNumber(locale, stepsTunable.min)}</span>
                          <span>{formatNumber(locale, stepsTunable.max)}</span>
                        </span>
                      </label>
                    )}
                    <TrainingLoop
                      t={t}
                      optimizer={optimizer ?? level.optimizer.kind}
                      learningRate={compact(locale, learningRate ?? level.optimizer.learningRate)}
                      steps={formatNumber(locale, trainSteps ?? level.steps)}
                      resample={!!level.resample}
                      running={training === 'running'}
                    />
                  </div>
                  {level.generates && (
                    <div className="sb-card lv-card lv-card-gen">
                      <div className="gen">
                        <div className="gen-row">
                          <label className="gen-prompt">
                            <span className="label">{t('ui.prompt')}</span>
                            <input
                              className="field"
                              value={gen.prompt}
                              maxLength={40}
                              spellCheck={false}
                              onChange={(e) => setGen((g) => ({ ...g, prompt: e.target.value }))}
                            />
                          </label>
                          <label className="gen-temp">
                            <span className="label">
                              {t('ui.temperature')} <output>{gen.temperature.toFixed(1)}</output>
                            </span>
                            <input
                              type="range"
                              min={0.2}
                              max={2}
                              step={0.1}
                              value={gen.temperature}
                              onChange={(e) =>
                                setGen((g) => ({ ...g, temperature: Number(e.target.value) }))
                              }
                            />
                          </label>
                        </div>
                        <button
                          className="btn"
                          disabled={busy || writing || !!inside.length}
                          onClick={() => void write()}
                        >
                          ✎ {t('ui.generate')}
                        </button>
                        {gen.text !== undefined && (
                          <pre className="gen-out" aria-live="polite">
                            {/* Prompt echo stays tinted; the rest types out character by character. */}
                            <span className="gen-out-prompt">
                              {gen.text.slice(0, Math.min(gen.kept ?? 0, gen.visible ?? 0))}
                            </span>
                            {gen.text.slice(gen.kept ?? 0, gen.visible ?? 0)}
                          </pre>
                        )}
                        <p className="hint">{t('ui.generateHelp')}</p>
                      </div>
                    </div>
                  )}
                </>
              ) : (
                <>
                  {probing && (
                    <div className="sb-card lv-card lv-card-probe">
                      {probing && (
                        <section className="section">
                          <h2 className="label">{t('ui.liveValues')}</h2>
                          {shapeGroups.length > 1 && (
                            <div className="case-switch">
                              <span className="label-inline">{t('ui.shapeGroup')}</span>
                              <div
                                className="seg shape-switch"
                                role="group"
                                aria-label={t('ui.shapeGroup')}
                              >
                                {shapeGroups.map((g, i) => (
                                  <button
                                    key={i}
                                    className={`seg-btn${i === shapeGroup ? ' is-on' : ''}`}
                                    aria-pressed={i === shapeGroup}
                                    disabled={running || busy || !!verify}
                                    title={Object.entries(g.inputs)
                                      .map(([name, shape]) => `${name} ${shapeText(shape, t)}`)
                                      .join(', ')}
                                    onClick={() =>
                                      // The all-zero case says little about shapes; start on a lively one.
                                      selectCase(
                                        i,
                                        Math.max(
                                          0,
                                          g.cases.findIndex((c) =>
                                            Object.values(c.inputs).some((v) =>
                                              v.some((x) => x !== 0),
                                            ),
                                          ),
                                        ),
                                      )
                                    }
                                  >
                                    {Object.values(g.inputs)
                                      .map((shape) =>
                                        shape.length ? shape.join('×') : t('ui.scalar'),
                                      )
                                      .join(' · ')}
                                  </button>
                                ))}
                              </div>
                            </div>
                          )}
                          {testCases.length > 0 && (
                            <div className="case-switch">
                              <span className="label-inline">{t('ui.inputCase')}</span>
                              {hasTensorInputs && (
                                <button
                                  className="btn case-step"
                                  aria-label={t('ui.previousCase')}
                                  title={t('ui.previousCase')}
                                  disabled={running || busy || Number(inputCase) <= 0}
                                  onClick={() => selectInputCase(String(Number(inputCase) - 1))}
                                >
                                  ‹
                                </button>
                              )}
                              <select
                                className="field"
                                aria-label={t('ui.inputCase')}
                                value={inputCase}
                                disabled={running || busy}
                                onChange={(e) => selectInputCase(e.target.value)}
                              >
                                {!hasTensorInputs && (
                                  <option value="">{t('ui.customInputs')}</option>
                                )}
                                {testCases.map((c, i) => (
                                  <option key={`${i}:${c.id}`} value={i}>
                                    {t('ui.inputCaseNumber', { n: i + 1 })}
                                  </option>
                                ))}
                              </select>
                              {hasTensorInputs && (
                                <button
                                  className="btn case-step"
                                  aria-label={t('ui.nextCase')}
                                  title={t('ui.nextCase')}
                                  disabled={
                                    running || busy || Number(inputCase) >= testCases.length - 1
                                  }
                                  onClick={() => selectInputCase(String(Number(inputCase) + 1))}
                                >
                                  ›
                                </button>
                              )}
                            </div>
                          )}
                          {Object.entries(inputs).map(([name, value]) => (
                            <div
                              className={`probe-field${inputShapes[name].length > 0 ? ' is-tensor' : ''}`}
                              key={name}
                            >
                              <label htmlFor={`probe-${name}`} className="probe-name">
                                {name} =
                              </label>
                              {inputShapes[name].length > 0 ? (
                                <TensorGrid
                                  label={name}
                                  shape={inputShapes[name]}
                                  values={value.split(',').map(Number)}
                                  format={(n) => formatValue(locale, n)}
                                />
                              ) : (
                                <input
                                  id={`probe-${name}`}
                                  className="field"
                                  value={value}
                                  aria-invalid={
                                    'invalid' in parsedInputs && parsedInputs.invalid === name
                                  }
                                  spellCheck={false}
                                  disabled={!!verify}
                                  onChange={(e) => changeScalarInput(name, e.target.value)}
                                />
                              )}
                              {inputShapes[name].length > 0 && (
                                <span className="probe-shape">
                                  {shapeText(inputShapes[name], t)}
                                </span>
                              )}
                              {inputShapes[name].length === 0 && (
                                <input
                                  type="range"
                                  className="probe-slider"
                                  aria-label={name}
                                  min={-5}
                                  max={5}
                                  step={0.05}
                                  disabled={!!verify}
                                  value={Number(value) || 0}
                                  onChange={(e) => changeScalarInput(name, e.target.value)}
                                />
                              )}
                            </div>
                          ))}
                          {Object.keys(levelOutputShapes(level)).map((name) => {
                            const outputValue = outputValues[name];
                            const actual = outputActuals[name];
                            const target = expected?.[name];
                            const displayName = translateValueName(t, name);
                            return (
                              <div className="probe-output-group" key={name}>
                                <div
                                  className={`probe-out${outputValue?.shape?.length ? ' is-tensor' : ''}`}
                                >
                                  <span className="probe-name">{displayName} =</span>
                                  {outputValue?.shape?.length ? (
                                    <TensorGrid
                                      label={displayName}
                                      shape={outputValue.shape}
                                      values={actual!.values}
                                      rows={
                                        name === level.interface.output
                                          ? outputAxes?.rows
                                          : undefined
                                      }
                                      cols={
                                        name === level.interface.output
                                          ? outputAxes?.cols
                                          : undefined
                                      }
                                      off={
                                        target && actual
                                          ? offIndices(level, actual, target)
                                          : undefined
                                      }
                                      format={(n) => formatValue(locale, n)}
                                    />
                                  ) : (
                                    <span className="mono">{outputValue?.text ?? '—'}</span>
                                  )}
                                </div>
                                {target && (
                                  <div
                                    className={`probe-out probe-expected${target.shape.length ? ' is-tensor' : ''}`}
                                  >
                                    <span className="probe-name">
                                      {t('ui.expected')} {displayName} =
                                    </span>
                                    {target.shape.length ? (
                                      <TensorGrid
                                        label={t('ui.expected')}
                                        shape={target.shape}
                                        values={target.values}
                                        rows={
                                          name === level.interface.output
                                            ? outputAxes?.rows
                                            : undefined
                                        }
                                        cols={
                                          name === level.interface.output
                                            ? outputAxes?.cols
                                            : undefined
                                        }
                                        format={(n) => formatValue(locale, n)}
                                      />
                                    ) : (
                                      <span className="mono" title={fullValues(target.values)}>
                                        {formatValue(locale, target.values[0])}
                                      </span>
                                    )}
                                    {actual && (
                                      <span
                                        className={`probe-verdict ${matchesExpected(level, actual, target) ? 'ok' : 'off'}`}
                                      >
                                        {matchesExpected(level, actual, target) ? '✓' : '≠'}
                                      </span>
                                    )}
                                  </div>
                                )}
                              </div>
                            );
                          })}
                          {level.outputNoteKey && (
                            <div className="probe-note">
                              <MathText text={t(level.outputNoteKey)} />
                            </div>
                          )}
                          <p className="hint">
                            {t(hasTensorInputs ? 'ui.tensorProbeHelp' : 'ui.probeHelp')}
                          </p>
                        </section>
                      )}
                    </div>
                  )}
                  <div className="sb-card lv-card lv-card-tests">
                    <h2 className="label">{t('ui.tests')}</h2>
                    {shown && shownTests ? (
                      <div className="results">
                        {verify ? (
                          <p className="status">
                            {t('ui.verifying', {
                              n: verify.index + 1,
                              count: verify.result.tests.length,
                            })}
                          </p>
                        ) : sandbox || shown.tests.length === 0 ? null : (
                          <p className={`status ${shown.passed ? 'status-pass' : 'status-fail'}`}>
                            {shown.passed ? '✓ ' : '✗ '}
                            {t(shown.passed ? 'ui.passedCount' : 'ui.failedCount', {
                              passed: shown.tests.filter((r) => r.passed).length,
                              count: shown.tests.length,
                            })}
                          </p>
                        )}
                        {
                          <div className="table-scroll">
                            <table className="table">
                              <thead>
                                <tr>
                                  <th>#</th>
                                  <th>{t('ui.expected')}</th>
                                  <th>{t('ui.actual')}</th>
                                  <th />
                                </tr>
                              </thead>
                              <tbody>
                                {shownTests.map((r, i) => (
                                  <tr
                                    // Fixed and generated cases can share an id; the row index keeps keys unique.
                                    key={`${i}:${r.id}`}
                                    className={
                                      verify && i === verify.index
                                        ? 'is-current'
                                        : !verify && testCaseLocation(shown.tests, i, shapeGroups)
                                          ? 'is-pickable'
                                          : undefined
                                    }
                                    title={
                                      !verify && testCaseLocation(shown.tests, i, shapeGroups)
                                        ? t('ui.showCase')
                                        : undefined
                                    }
                                    onClick={() => {
                                      const at =
                                        !verify && testCaseLocation(shown.tests, i, shapeGroups);
                                      if (at) selectCase(at.group, at.index);
                                    }}
                                  >
                                    <td>{i + 1}</td>
                                    <td title={fullValues(r.expected)}>
                                      {listText(locale, r.expected, 2)}
                                    </td>
                                    <td
                                      title={fullValues(r.actual)}
                                      className={r.errorKey ? 'cell-error' : undefined}
                                    >
                                      {r.errorKey
                                        ? graphDiagnostic(locale, state.graph, {
                                            key: r.errorKey,
                                            params: r.errorParams,
                                          })
                                        : listText(locale, r.actual, 2)}
                                    </td>
                                    <td className={r.passed ? 'ok' : 'err'}>
                                      {verify && i === verify.index && r.passed
                                        ? '·'
                                        : r.passed
                                          ? '✓'
                                          : '✗'}
                                    </td>
                                  </tr>
                                ))}
                              </tbody>
                            </table>
                          </div>
                        }
                      </div>
                    ) : (
                      <p className="lv-empty">{t('ui.testsEmpty')}</p>
                    )}
                  </div>
                </>
              )}
            </div>
          )}
        </section>
      )}

      {ghost && (
        <div className="palette-ghost" style={{ left: ghost.x, top: ghost.y }}>
          <span className="sym">{symbolOf(ghost.component) ?? ''}</span>
          {t(`components.${ghost.component}`)}
        </div>
      )}

      {packaging && (
        <PackageDialog
          t={t}
          graph={state.graph}
          plan={packaging.plan}
          defaultName={packaging.name}
          shapeOf={portShape}
          onCancel={() => setPackaging(undefined)}
          onConfirm={confirmPackage}
        />
      )}

      {modal && result && (
        <WinModal
          t={t}
          locale={locale}
          code={entry.code}
          title={t(level.titleKey)}
          unlocked={level.unlockComponents ?? []}
          introduced={newlyIntroducedComponents(gameLevels, level)}
          par={level.par}
          features={level.unlockFeatures ?? []}
          metrics={result.metrics}
          previous={previousBest}
          ioNodes={
            state.graph.nodes.filter((n) => ['input', 'output'].includes(n.component)).length
          }
          onClose={() => setModal(false)}
          onExit={onExit}
          onNext={onNext}
          nextLabel={level.id === 'time-rnn' ? t('levels.time-player-comparison.start') : undefined}
          onReveal={
            level.revealGraph
              ? () => {
                  setModal(false);
                  openGradientView(
                    level.revealGraph!.graph,
                    t(level.revealGraph!.introKey ?? 'gradView.revealIntro'),
                    level.revealGraph,
                  );
                }
              : undefined
          }
        />
      )}
      {gradView && (
        <GradientView
          t={t}
          graph={gradView.graph}
          backward={gradView.backward}
          trace={gradView.trace}
          wrt={gradView.wrt}
          output={gradView.output}
          playerBackwardStart={gradView.playerBackwardStart}
          playerBackwardLabelKey={gradView.playerBackwardLabelKey}
          engineBackwardLabelKey={gradView.engineBackwardLabelKey}
          parameterState={gradView.parameterState}
          attachedLoss={gradView.attachedLoss}
          composite={(component) => !registry.get(component)?.primitive}
          format={(n) => formatValue(locale, n)}
          intro={gradView.intro}
          onClose={() => setGradView(undefined)}
        />
      )}
    </main>
  );
}

function WinModal({
  t,
  locale,
  code,
  title,
  unlocked,
  introduced,
  par,
  features,
  metrics,
  previous,
  ioNodes,
  onClose,
  onExit,
  onNext,
  nextLabel,
  onReveal,
}: {
  t: T;
  locale: Locale;
  code: string;
  title: string;
  unlocked: readonly string[];
  introduced: readonly string[];
  par?: number;
  features: readonly string[];
  metrics: LevelResult['metrics'];
  previous?: LevelResult['metrics'];
  /** Input and output nodes come with the level, so the node count leaves them out. */
  ioNodes: number;
  onClose: () => void;
  onExit: () => void;
  onNext?: () => void;
  nextLabel?: string;
  onReveal?: () => void;
}) {
  const rows = ['topNodes', 'expandedPrimitives', 'parameterCount'] as const;
  const shown = (m: LevelResult['metrics'], k: (typeof rows)[number]) =>
    k === 'topNodes' ? Math.max(0, m[k] - ioNodes) : m[k];
  return (
    <div className="modal-back" onClick={(e) => e.target === e.currentTarget && onClose()}>
      <section className="modal is-win" role="dialog" aria-modal="true" aria-label={title}>
        <div className="level-id">
          LEVEL {code} · {t('ui.complete')}
        </div>
        <h2>{t('ui.levelComplete', { title })}</h2>
        {features.map((key) => (
          <div className="unlock" key={key}>
            <span
              className={`unlock-sym ${(FEATURE_SYMBOLS[key] ?? '★').length > 3 ? 'is-long' : ''}`}
            >
              {FEATURE_SYMBOLS[key] ?? '★'}
            </span>
            <div>
              <b>{t(key)}</b>
              <p className="hint">{t(`${key}.body`)}</p>
            </div>
          </div>
        ))}
        {unlocked.map((c) => (
          <div className="unlock" data-category={categoryOf(c)} key={c}>
            <span className={`unlock-sym ${(SYMBOLS[c] ?? '?').length > 3 ? 'is-long' : ''}`}>
              {SYMBOLS[c] ?? '?'}
            </span>
            <div>
              <b>{t('ui.addedToLibrary', { name: t(`components.${c}`) })}</b>
              <p className="hint">{t('ui.addedHint')}</p>
            </div>
          </div>
        ))}
        {introduced.map((c) => (
          <div className="unlock" data-category={categoryOf(c)} key={c}>
            <span className={`unlock-sym ${(SYMBOLS[c] ?? '?').length > 3 ? 'is-long' : ''}`}>
              {SYMBOLS[c] ?? '?'}
            </span>
            <div>
              <b>{t('ui.unlockedForLibrary', { name: t(`components.${c}`) })}</b>
              <p className="hint">{t('ui.unlockedHint')}</p>
            </div>
          </div>
        ))}
        {!unlocked.length && !introduced.length && !features.length && (
          <p className="muted">{t('ui.noUnlock')}</p>
        )}
        {par !== undefined && (
          <p className="hint">
            {t('ui.par', { n: par })} ·{' '}
            {t(metrics.expandedPrimitives <= par ? 'ui.parMet' : 'ui.parNotMet')}
          </p>
        )}
        {onReveal && (
          <button className="btn btn-grad" onClick={onReveal}>
            ∂ {t('gradView.revealButton')} →
          </button>
        )}
        <table className="table score-table">
          <thead>
            <tr>
              <th />
              <th>{t('ui.thisRun')}</th>
              <th>{t('ui.best')}</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((k) => {
              const better = previous && metrics[k] < previous[k];
              return (
                <tr key={k}>
                  <td className="score-name">{t(`metrics.${k}`)}</td>
                  <td className={better ? 'ok' : ''}>
                    {formatNumber(locale, shown(metrics, k))}
                    {better ? ' ↓' : ''}
                  </td>
                  <td className="muted">
                    {previous ? formatNumber(locale, shown(previous, k)) : '—'}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
        <p className="hint">{t('ui.scoreHint')}</p>
        <div className="btn-row modal-actions">
          <button className="btn" onClick={onClose}>
            {t('ui.keepImproving')}
          </button>
          <button
            className={`btn ${onNext ? '' : 'btn-primary'}`}
            onClick={onExit}
            autoFocus={!onNext}
          >
            {t('ui.backToLevels')}
          </button>
          {onNext && (
            <button className="btn btn-primary" onClick={onNext} autoFocus>
              {nextLabel ?? t('ui.nextLevel')} →
            </button>
          )}
        </div>
      </section>
    </div>
  );
}

function BackendFallbackDialog({
  t,
  onContinue,
  onDontShowAgain,
}: {
  t: T;
  onContinue: () => void;
  onDontShowAgain: () => void;
}) {
  return (
    <div className="modal-back" onClick={(e) => e.target === e.currentTarget && onContinue()}>
      <section
        className="modal backend-fallback-dialog"
        role="dialog"
        aria-modal="true"
        aria-label={t('ui.backendFallbackDialog.title')}
      >
        <h2>{t('ui.backendFallbackDialog.title')}</h2>
        <p>{t('ui.backendFallbackDialog.body')}</p>
        <div className="btn-row modal-actions">
          <button className="btn btn-primary" onClick={onContinue} autoFocus>
            {t('ui.backendFallbackDialog.continue')}
          </button>
          <button className="btn" onClick={onDontShowAgain}>
            {t('ui.backendFallbackDialog.dontShowAgain')}
          </button>
        </div>
      </section>
    </div>
  );
}

function argmax(values: readonly number[]): number {
  let best = 0;
  for (let i = 1; i < values.length; i++) if (values[i] > values[best]) best = i;
  return best;
}
