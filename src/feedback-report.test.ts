// Copyright (C) 2026 huangdihd
// SPDX-License-Identifier: GPL-3.0-or-later
// Part of Differentiable. Full terms in LICENSE at the repository root.
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { buildReportPayload, submitReport } from './feedback-report';
import { STORAGE_KEY } from './storage';
import appSource from './App.tsx?raw';

const url = 'https://feedback.example';
const input = { description: 'Problem', backend: 'cpu' as const, includeSave: false };
let data: Map<string, string>;

beforeEach(() => {
  data = new Map();
  vi.stubGlobal('localStorage', {
    getItem: (key: string) => data.get(key) ?? null,
    setItem: (key: string, value: string) => data.set(key, value),
  });
  vi.stubGlobal('navigator', { userAgent: 'test browser', language: 'en' });
});
afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
  vi.unstubAllEnvs();
});

const payload = () => buildReportPayload(input).payload;
const success = () => new Response(JSON.stringify({ id: 'report-id' }), { status: 201 });

describe('buildReportPayload', () => {
  it('truncates fields and omits optional fields by default', () => {
    vi.stubGlobal('navigator', { userAgent: 'a'.repeat(600), language: 'b'.repeat(40) });
    const result = buildReportPayload({
      ...input,
      description: 'd'.repeat(5100),
      level: 'l'.repeat(80),
      gpu: 'g'.repeat(300),
    });
    expect(result.payload.description).toHaveLength(5000);
    expect(result.payload.level).toHaveLength(64);
    expect(result.payload.env.userAgent).toHaveLength(512);
    expect(result.payload.env.language).toHaveLength(32);
    expect(result.payload.env.gpu).toHaveLength(256);
    expect(result.saveDropped).toBe(false);
    expect(payload()).not.toHaveProperty('save');
    expect(payload()).not.toHaveProperty('level');
    expect(payload().env).not.toHaveProperty('gpu');
  });

  it('injects a string build into reports and save exports, including both App call sites', () => {
    expect(typeof __BUILD_SHA__).toBe('string');
    expect(__BUILD_SHA__).toMatch(/^([0-9a-f]{40}|dev)$/);
    const result = buildReportPayload({ ...input, includeSave: true });
    expect(result.payload.build).toBe(__BUILD_SHA__);
    expect(result.payload.save?.commit).toBe(__BUILD_SHA__);
    expect(
      appSource.match(
        /collectProgressSaveExport\(undefined, progressLoadError,\s*\{\s*commit: __BUILD_SHA__,?\s*\}\)/g,
      ),
    ).toHaveLength(2);
  });

  it('drops oversized saves based on UTF-8 bytes rather than string length', () => {
    data.set(STORAGE_KEY, '中'.repeat(170_000));
    const result = buildReportPayload({ ...input, includeSave: true });
    expect(result.saveDropped).toBe(true);
    expect(result.payload.save).toBeUndefined();
    expect(new TextEncoder().encode(JSON.stringify(result.payload)).length).toBeLessThan(
      480 * 1024,
    );
  });

  it('keeps a small save and does not collect one without consent', () => {
    data.set(STORAGE_KEY, '{}');
    expect(buildReportPayload({ ...input, includeSave: true }).payload.save?.raw).toBe('{}');
    const getItem = vi.fn();
    vi.stubGlobal('localStorage', { getItem });
    buildReportPayload(input);
    expect(getItem).not.toHaveBeenCalled();
  });
});

describe('submitReport', () => {
  it('does not fetch when the URL is not configured', async () => {
    vi.stubEnv('VITE_TRIAGE_URL', '');
    const fetch = vi.fn();
    expect(await submitReport(payload(), { fetch })).toEqual({
      ok: false,
      reason: 'not_configured',
    });
    expect(fetch).not.toHaveBeenCalled();
  });

  it('uses the configured URL and sends only the contract payload', async () => {
    vi.stubEnv('VITE_TRIAGE_URL', `${url}/`);
    const fetch = vi.fn<typeof globalThis.fetch>().mockResolvedValue(success());
    const report = payload();
    expect(await submitReport(report, { fetch })).toEqual({ ok: true, id: 'report-id' });
    expect(fetch).toHaveBeenCalledWith(
      `${url}/api/report`,
      expect.objectContaining({
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(report),
      }),
    );
    expect(JSON.parse(data.get('differentiable.reports')!)).toEqual([
      { id: 'report-id', submittedAt: expect.any(String) },
    ]);
  });

  it.each([
    [400, 'invalid_request'],
    [413, 'too_large'],
    [429, 'rate_limited'],
    [403, 'forbidden'],
    [503, 'unavailable'],
  ])('handles status %s without throwing', async (status, reason) => {
    const fetch = vi
      .fn<typeof globalThis.fetch>()
      .mockResolvedValue(new Response(null, { status: Number(status) }));
    expect(await submitReport(payload(), { url, fetch })).toEqual({ ok: false, reason });
    expect(data.has('differentiable.reports')).toBe(false);
  });

  it('handles unexpected statuses and invalid success bodies', async () => {
    for (const body of ['{}', 'null', '{', '{"id":42}', '{"id":""}']) {
      const fetch = vi
        .fn<typeof globalThis.fetch>()
        .mockResolvedValue(new Response(body, { status: 201 }));
      expect(await submitReport(payload(), { url, fetch })).toEqual({
        ok: false,
        reason: 'invalid_response',
      });
    }
    const fetch = vi
      .fn<typeof globalThis.fetch>()
      .mockResolvedValue(new Response(null, { status: 500 }));
    expect(await submitReport(payload(), { url, fetch })).toEqual({
      ok: false,
      reason: 'http_error',
      status: 500,
    });
  });

  it('handles network rejection and synchronous fetch errors', async () => {
    for (const fetch of [
      vi.fn().mockRejectedValue(new Error('offline')),
      vi.fn(() => {
        throw new Error('offline');
      }),
    ]) {
      expect(await submitReport(payload(), { url, fetch })).toEqual({
        ok: false,
        reason: 'network_error',
      });
    }
  });

  it.each(['fetch', 'body'])('times out a stalled %s at 15 seconds and aborts', async (stage) => {
    vi.useFakeTimers();
    const fetch = vi
      .fn<typeof globalThis.fetch>()
      .mockImplementation(() =>
        stage === 'fetch'
          ? new Promise(() => {})
          : Promise.resolve(new Response(new ReadableStream(), { status: 201 })),
      );
    const result = submitReport(payload(), { url, fetch });
    await vi.advanceTimersByTimeAsync(15_000);
    expect(await result).toEqual({ ok: false, reason: 'timeout' });
    expect(fetch.mock.calls[0][1]?.signal?.aborted).toBe(true);
    expect(data.has('differentiable.reports')).toBe(false);
  });

  it('rejects empty descriptions without fetching', async () => {
    const fetch = vi.fn();
    expect(await submitReport({ ...payload(), description: '' }, { url, fetch })).toEqual({
      ok: false,
      reason: 'invalid_request',
    });
    expect(fetch).not.toHaveBeenCalled();
  });

  it('keeps only the latest 20 entries', async () => {
    data.set(
      'differentiable.reports',
      JSON.stringify(
        Array.from({ length: 20 }, (_, index) => ({
          id: String(index),
          submittedAt: '2026-01-01T00:00:00.000Z',
        })),
      ),
    );
    await submitReport(payload(), { url, fetch: vi.fn().mockResolvedValue(success()) });
    const reports = JSON.parse(data.get('differentiable.reports')!);
    expect(reports).toHaveLength(20);
    expect(reports[0].id).toBe('1');
    expect(reports[19].id).toBe('report-id');
    expect(Number.isNaN(Date.parse(reports[19].submittedAt))).toBe(false);
  });

  it.each(['access', 'read', 'write', 'json'])('ignores storage %s failures', async (stage) => {
    const fail = () => {
      throw new Error('denied');
    };
    if (stage === 'access') {
      vi.stubGlobal('localStorage', undefined);
      Object.defineProperty(globalThis, 'localStorage', { configurable: true, get: fail });
    } else if (stage === 'json') data.set('differentiable.reports', '{');
    else
      vi.stubGlobal('localStorage', {
        getItem: stage === 'read' ? fail : () => null,
        setItem: fail,
      });
    expect(
      await submitReport(payload(), { url, fetch: vi.fn().mockResolvedValue(success()) }),
    ).toEqual({ ok: true, id: 'report-id' });
  });
});
