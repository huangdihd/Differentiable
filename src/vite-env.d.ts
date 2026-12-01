// Copyright (C) 2026 huangdihd
// SPDX-License-Identifier: GPL-3.0-or-later
// Part of Differentiable. Full terms in LICENSE at the repository root.
/// <reference types="vite/client" />

declare const __BUILD_SHA__: string;

interface ImportMetaEnv {
  readonly VITE_TRIAGE_URL?: string;
}
