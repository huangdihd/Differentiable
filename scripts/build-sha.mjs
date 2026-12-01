// Copyright (C) 2026 huangdihd
// SPDX-License-Identifier: GPL-3.0-or-later
// Part of Differentiable. Full terms in LICENSE at the repository root.
// Build identifier baked into the game as __BUILD_SHA__: CI commit, local HEAD, or "dev".
// Kept out of vite.config.ts so the root type-check does not need Node type declarations.
import { execFileSync } from 'node:child_process';

export function buildSha() {
  if (process.env.GITHUB_SHA) return process.env.GITHUB_SHA;
  try {
    return execFileSync('git', ['rev-parse', 'HEAD'], { encoding: 'utf8' }).trim();
  } catch {
    return 'dev';
  }
}
