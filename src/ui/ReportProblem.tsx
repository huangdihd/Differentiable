// Copyright (C) 2026 huangdihd
// SPDX-License-Identifier: GPL-3.0-or-later
// Part of Differentiable. Full terms in LICENSE at the repository root.
import { useEffect, useState } from 'react';
import { buildReportPayload, submitReport, type ReportResult } from '../feedback-report';

type T = (key: string, params?: Readonly<Record<string, string | number>>) => string;
type Backend = 'pending' | 'cpu' | 'webgpu';

const MAX_DESCRIPTION = 5000;

/** The feedback service is optional: without a configured endpoint the button is not shown. */
export function reportingEnabled(): boolean {
  return !!import.meta.env.VITE_TRIAGE_URL?.trim();
}

/** Short build label shown to players and checked by testers against the deployed build. */
export function buildLabel(build: string = __BUILD_SHA__): string {
  return /^[0-9a-f]{40}$/i.test(build) ? build.slice(0, 7) : build;
}

/** Topbar button that opens the in-game problem report dialog. */
export function ReportProblemButton({
  t,
  backend,
  level,
}: {
  t: T;
  backend: Backend;
  level?: { id: string; code: string };
}) {
  const [open, setOpen] = useState(false);
  const label = t('report.open');
  return (
    <>
      <button
        type="button"
        className="music-btn report-btn"
        aria-label={label}
        title={label}
        onClick={() => setOpen(true)}
      >
        <svg width="14" height="14" viewBox="0 0 14 14" aria-hidden="true">
          <path
            d="M2 1.5h10v8H6.5L3.5 12.5V9.5H2z"
            fill="none"
            stroke="currentColor"
            strokeWidth="1.3"
            strokeLinejoin="round"
          />
          <path d="M7 3.5v3" stroke="currentColor" strokeWidth="1.4" />
          <rect x="6.3" y="7.4" width="1.4" height="1.4" fill="currentColor" />
        </svg>
      </button>
      {open && (
        <ReportProblemDialog t={t} backend={backend} level={level} onClose={() => setOpen(false)} />
      )}
    </>
  );
}

type Phase =
  | { kind: 'editing'; error?: Exclude<ReportResult, { ok: true }> }
  | { kind: 'sending' }
  | { kind: 'sent'; id: string; saveDropped: boolean };

function ReportProblemDialog({
  t,
  backend,
  level,
  onClose,
}: {
  t: T;
  backend: Backend;
  level?: { id: string; code: string };
  onClose: () => void;
}) {
  const [description, setDescription] = useState('');
  const [includeSave, setIncludeSave] = useState(true);
  const [phase, setPhase] = useState<Phase>({ kind: 'editing' });
  const sending = phase.kind === 'sending';
  const empty = description.trim().length === 0;

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.key === 'Escape' && !sending) onClose();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [onClose, sending]);

  const submit = async () => {
    if (empty || sending) return;
    setPhase({ kind: 'sending' });
    const { payload, saveDropped } = buildReportPayload({
      description: description.trim(),
      level: level?.id,
      backend,
      includeSave,
    });
    const result = await submitReport(payload);
    setPhase(
      result.ok ? { kind: 'sent', id: result.id, saveDropped } : { kind: 'editing', error: result },
    );
  };

  const meta = [
    t('report.meta.build', { build: buildLabel() }),
    t(`backend.${backend}`),
    ...(level ? [t('report.meta.level', { level: level.code })] : []),
  ].join(' · ');

  return (
    <div
      className="modal-back"
      onClick={(e) => e.target === e.currentTarget && !sending && onClose()}
    >
      <section
        className="modal report-dialog"
        role="dialog"
        aria-modal="true"
        aria-labelledby="report-dialog-title"
      >
        <h2 id="report-dialog-title">{t('report.title')}</h2>
        {phase.kind === 'sent' ? (
          <>
            <p className="report-done">{t('report.sent')}</p>
            {phase.saveDropped && <p className="report-hint">{t('report.saveDropped')}</p>}
            <p className="report-meta">{t('report.reference', { id: phase.id.slice(0, 8) })}</p>
            <div className="btn-row modal-actions">
              <button type="button" className="btn btn-primary" onClick={onClose} autoFocus>
                {t('report.close')}
              </button>
            </div>
          </>
        ) : (
          <form
            onSubmit={(event) => {
              event.preventDefault();
              void submit();
            }}
          >
            <p className="report-hint">{t('report.prompt')}</p>
            <textarea
              className="field report-text"
              value={description}
              maxLength={MAX_DESCRIPTION}
              rows={6}
              disabled={sending}
              aria-label={t('report.description')}
              placeholder={t('report.placeholder')}
              onChange={(event) => setDescription(event.target.value)}
              autoFocus
            />
            <label className="report-check">
              <input
                type="checkbox"
                checked={includeSave}
                disabled={sending}
                onChange={(event) => setIncludeSave(event.target.checked)}
              />
              <span>
                {t('report.includeSave')}
                <small>{t('report.includeSaveHint')}</small>
              </span>
            </label>
            <p className="report-meta">{meta}</p>
            {phase.kind === 'editing' && phase.error && (
              <p className="status status-fail report-error" role="alert">
                {t(`report.error.${phase.error.reason}`)}
              </p>
            )}
            <div className="btn-row modal-actions">
              <button type="submit" className="btn btn-primary" disabled={empty || sending}>
                {t(sending ? 'report.sending' : 'report.submit')}
              </button>
              <button type="button" className="btn" disabled={sending} onClick={onClose}>
                {t('report.cancel')}
              </button>
            </div>
          </form>
        )}
      </section>
    </div>
  );
}
