#!/usr/bin/env node
import path from "node:path";
import { fileURLToPath } from "node:url";
import {
  TernaryDeltaMatmul,
  fullMatmulF64,
  freivaldsVerifyF64,
  seededMatrixF64,
} from "../src/ternary-delta-matmul.js";

const SIZES = [32, 64, 128, 256, 512];

export function runSuite(sizes = SIZES) {
  const results = [];

  for (const n of sizes) {
    const A = seededMatrixF64(n, n, 1000 + n);
    const B = seededMatrixF64(n, n, 2000 + n);
    const engine = new TernaryDeltaMatmul({ M: n, K: n, N: n, A, B });

    // Single-cell edit on A[0, 0]
    const targetNew = engine.A[0] + 3.25;
    const t0 = performance.now();
    const incReport = engine.updateCellA(0, 0, targetNew);
    const deltaMs = performance.now() - t0;

    // Freivalds O(N^2) Trust Gate
    const tf0 = performance.now();
    const trust = engine.verifyWithTrustGate();
    const freivaldsMs = performance.now() - tf0;

    // Full O(N^3) baseline for exact error & timing comparison
    const tb0 = performance.now();
    const baseline = fullMatmulF64(engine.A, engine.B, n, n, n);
    const fullMs = performance.now() - tb0;

    let maxAbsError = 0;
    for (let i = 0; i < baseline.C.length; i++) {
      const err = Math.abs(engine.C[i] - baseline.C[i]);
      if (err > maxAbsError) maxAbsError = err;
    }

    results.push({
      size: `${n}x${n}`,
      deltaFlops: incReport.deltaFlops,
      fullFlops: incReport.fullFlops,
      flopReductionX: Number((incReport.fullFlops / incReport.deltaFlops).toFixed(1)),
      flopsSavedPct: incReport.flopsSavedPct,
      deltaMs: Number(deltaMs.toFixed(4)),
      fullMs: Number(fullMs.toFixed(4)),
      wallSpeedupX: Number((fullMs / Math.max(deltaMs, 0.0005)).toFixed(1)),
      freivaldsMs: Number(freivaldsMs.toFixed(4)),
      freivaldsOk: trust.ok,
      maxAbsError,
    });
  }

  // 5-cell batch + dense crossover check at 128x128
  const nBatch = 128;
  const engBatch = new TernaryDeltaMatmul({
    M: nBatch,
    K: nBatch,
    N: nBatch,
    A: seededMatrixF64(nBatch, nBatch, 77),
    B: seededMatrixF64(nBatch, nBatch, 88),
  });
  const sparseBatch = engBatch.applyBatchUpdates(
    [
      { r: 0, k: 0, value: 9.5 },
      { r: 3, k: 7, value: -4.2 },
      { r: 12, k: 5, value: 1.75 },
    ],
    [
      { k: 0, c: 2, value: 6.1 },
      { k: 7, c: 9, value: -2.4 },
    ],
  );
  const sparseCheck = freivaldsVerifyF64(engBatch.A, engBatch.B, engBatch.C, nBatch, nBatch, nBatch);

  return {
    sizes: results,
    batch128: {
      mode: sparseBatch.mode,
      deltaFlops: sparseBatch.deltaFlops,
      fullFlops: sparseBatch.fullFlops,
      flopsSavedPct: sparseBatch.flopsSavedPct,
      reusedCells: sparseBatch.reusedCells,
      freivaldsOk: sparseCheck.ok,
    },
  };
}

if (process.argv[1] && path.resolve(fileURLToPath(import.meta.url)) === path.resolve(process.argv[1])) {
  console.log(JSON.stringify(runSuite(), null, 2));
}
