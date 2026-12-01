// Copyright (C) 2026 huangdihd
// SPDX-License-Identifier: GPL-3.0-or-later
// Part of Differentiable. Full terms in LICENSE at the repository root.
import { collectProgressSaveExport, type ProgressSaveExport } from './storage';

export interface ReportPayload {
  description: string;
  build: string;
  level?: string;
  env: {
    userAgent: string;
    language: string;
    backend: 'webgpu' | 'cpu' | 'pending';
    gpu?: string;
  };
  save?: ProgressSaveExport;
}

export interface ReportInput {
  description: string;
  level?: string;
  backend: ReportPayload['env']['backend'];
  gpu?: string;
  includeSave: boolean;
}

/** The size budget applies to encoded JSON, not JavaScript string length. */
export function buildReportPayload(input: ReportInput): {
  payload: ReportPayload;
  saveDropped: boolean;
} {
  const payload: ReportPayload = {
    description: input.description.slice(0, 5000),
    build: __BUILD_SHA__,
    env: {
      userAgent: (globalThis.navigator?.userAgent ?? '').slice(0, 512),
      language: (globalThis.navigator?.language ?? '').slice(0, 32),
      backend: input.backend,
    },
  };
  if (input.level !== undefined) payload.level = input.level.slice(0, 64);
  if (input.gpu !== undefined) payload.env.gpu = input.gpu.slice(0, 256);
  if (input.includeSave) {
    payload.save = collectProgressSaveExport(undefined, undefined, { commit: __BUILD_SHA__ });
  }
  const saveDropped =
    payload.save !== undefined &&
    new TextEncoder().encode(JSON.stringify(payload)).length > 480 * 1024;
  if (saveDropped) delete payload.save;
  return { payload, saveDropped };
}

export type ReportResult =
  | { ok: true; id: string }
  | {
      ok: false;
      reason:
        | 'not_configured'
        | 'invalid_request'
        | 'too_large'
        | 'rate_limited'
        | 'forbidden'
        | 'unavailable'
        | 'network_error'
        | 'timeout'
        | 'invalid_response';
    }
  | { ok: false; reason: 'http_error'; status: number };

function rememberReport(id: string): void {
  try {
    const storage = globalThis.localStorage;
    const stored: unknown = JSON.parse(storage.getItem('differentiable.reports') ?? '[]');
    const reports = Array.isArray(stored)
      ? stored.filter(
          (entry) =>
            entry !== null &&
            typeof entry === 'object' &&
            typeof entry.id === 'string' &&
            typeof entry.submittedAt === 'string',
        )
      : [];
    reports.push({ id, submittedAt: new Date().toISOString() });
    storage.setItem('differentiable.reports', JSON.stringify(reports.slice(-20)));
  } catch {
    // History is best-effort; a successfully accepted report must remain successful.
  }
}

/** Never rejects. The deadline covers both fetch and reading the response body. */
export async function submitReport(
  payload: ReportPayload,
  options: { url?: string; fetch?: typeof globalThis.fetch } = {},
): Promise<ReportResult> {
  let timer: ReturnType<typeof setTimeout> | undefined;
  try {
    const url = (options.url ?? import.meta.env.VITE_TRIAGE_URL)?.trim();
    if (!url) return { ok: false, reason: 'not_configured' };
    if (!payload.description.length) return { ok: false, reason: 'invalid_request' };
    const body = JSON.stringify(payload);
    const controller = new AbortController();
    const deadline = new Promise<ReportResult>((resolve) => {
      timer = setTimeout(() => {
        resolve({ ok: false, reason: 'timeout' });
        controller.abort();
      }, 15_000);
    });
    const request = async (): Promise<ReportResult> => {
      const response = await (options.fetch ?? globalThis.fetch)(
        `${url.replace(/\/+$/, '')}/api/report`,
        {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body,
          signal: controller.signal,
        },
      );
      if (response.status === 201) {
        try {
          const result: unknown = await response.json();
          if (
            result !== null &&
            typeof result === 'object' &&
            'id' in result &&
            typeof result.id === 'string' &&
            result.id.length > 0
          )
            return { ok: true, id: result.id };
        } catch {
          return { ok: false, reason: 'invalid_response' };
        }
        return { ok: false, reason: 'invalid_response' };
      }
      switch (response.status) {
        case 400:
          return { ok: false, reason: 'invalid_request' };
        case 413:
          return { ok: false, reason: 'too_large' };
        case 429:
          return { ok: false, reason: 'rate_limited' };
        case 403:
          return { ok: false, reason: 'forbidden' };
        case 503:
          return { ok: false, reason: 'unavailable' };
        default:
          return { ok: false, reason: 'http_error', status: response.status };
      }
    };
    const result = await Promise.race([request(), deadline]);
    if (result.ok) rememberReport(result.id);
    return result;
  } catch {
    return { ok: false, reason: 'network_error' };
  } finally {
    if (timer !== undefined) clearTimeout(timer);
  }
}
