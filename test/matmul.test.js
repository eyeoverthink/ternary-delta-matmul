import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import {
  VERSION,
  TERNARY_STATE,
  TernaryDeltaMatmul,
  fullMatmulF64,
  fullMatmulBigInt,
  incrementalUpdateCellABigInt,
  freivaldsVerifyF64,
  seededMatrixF64,
} from "../src/ternary-delta-matmul.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));

test("Package parity: src/ternary-delta-matmul.js and docs/ternary-delta-matmul.js are byte-identical", (t) => {
  assert.equal(VERSION, "2.0.0");
  const docsPath = path.join(__dirname, "../docs/ternary-delta-matmul.js");
  if (!fs.existsSync(docsPath)) { t.skip("docs/ not included in published npm tarball"); return; }
  const a = fs.readFileSync(path.join(__dirname, "../src/ternary-delta-matmul.js"), "utf8");
  const b = fs.readFileSync(docsPath, "utf8");
  assert.equal(a, b);
});

test("Exact BigInt proof: incremental cell update achieves 0n error vs full O(N^3) matmul", () => {
  const M = 16, K = 16, N = 16;
  const A = Array.from({ length: M * K }, (_, i) => BigInt((i * 7) % 19) - 9n);
  const B = Array.from({ length: K * N }, (_, i) => BigInt((i * 11) % 17) - 8n);
  const C = fullMatmulBigInt(A, B, M, K, N);

  const report = incrementalUpdateCellABigInt(A, B, C, M, K, N, 5, 9, 42n);
  assert.equal(report.deltaFlops, N);
  assert.equal(report.reusedCells, (M - 1) * N);

  const refC = fullMatmulBigInt(A, B, M, K, N);
  for (let i = 0; i < C.length; i++) {
    assert.equal(C[i], refC[i], `BigInt mismatch at index ${i}`);
  }
});

test("Single-cell A and B updates at 64x64 match full matmul (< 1e-10 error) with exact ternary +1/0 counts", () => {
  const N = 64;
  const engine = new TernaryDeltaMatmul({
    M: N,
    K: N,
    N,
    A: seededMatrixF64(N, N, 11),
    B: seededMatrixF64(N, N, 22),
  });

  const repA = engine.updateCellA(10, 15, engine.A[10 * N + 15] + 4.5);
  assert.equal(repA.mode, "DELTA_UPDATE_A");
  assert.equal(repA.deltaFlops, N);
  assert.equal(repA.fullFlops, N * N * N);
  assert.equal(repA.reusedCells, (N - 1) * N);
  assert.deepEqual(repA.ternaryCounts, {
    reuse: (N - 1) * N,
    deltaUpdate: N,
    trustFallback: 0,
    totalCells: N * N,
  });

  const repB = engine.updateCellB(7, 21, engine.B[7 * N + 21] - 2.25);
  assert.equal(repB.mode, "DELTA_UPDATE_B");
  assert.equal(repB.deltaFlops, N);
  assert.equal(repB.ternaryCounts.deltaUpdate, N);

  const ref = fullMatmulF64(engine.A, engine.B, N, N, N);
  for (let i = 0; i < ref.C.length; i++) {
    assert.ok(Math.abs(engine.C[i] - ref.C[i]) < 1e-10, `Float64 drift exceeded at ${i}`);
  }
});

test("Sparse multi-cell batch (including dA*dB cross-term) matches full matmul & dense edit triggers TRUST_FALLBACK (-1)", () => {
  const N = 32;
  const engine = new TernaryDeltaMatmul({
    M: N,
    K: N,
    N,
    A: seededMatrixF64(N, N, 31),
    B: seededMatrixF64(N, N, 41),
    breakevenRatio: 0.45,
  });

  // Intentionally edit overlapping k=4 in BOTH A and B so dA*dB cross-term is tested
  const batch = engine.applyBatchUpdates(
    [
      { r: 2, k: 4, value: 12.0 },
      { r: 9, k: 1, value: -6.5 },
    ],
    [
      { k: 4, c: 5, value: 8.25 },
      { k: 11, c: 3, value: -1.75 },
    ],
  );
  assert.equal(batch.mode, "SPARSE_BATCH_DELTA");
  assert.ok(batch.flopsSavedPct > 98);

  const ref = fullMatmulF64(engine.A, engine.B, N, N, N);
  for (let i = 0; i < ref.C.length; i++) {
    assert.ok(Math.abs(engine.C[i] - ref.C[i]) < 1e-10);
  }

  // Now submit dense edits exceeding breakevenRatio (0.45 * 32^3 = 14745 -> >= 461 row updates)
  const denseEditsA = [];
  for (let r = 0; r < N; r++) {
    for (let k = 0; k < 16; k++) denseEditsA.push({ r, k, value: (r + k) * 0.25 });
  }
  const fallback = engine.applyBatchUpdates(denseEditsA, []);
  assert.equal(fallback.mode, "TRUST_FALLBACK_DENSITY");
  assert.equal(fallback.ternaryCounts.trustFallback, N * N);
  assert.equal(engine.ternaryGrid[0], TERNARY_STATE.TRUST_FALLBACK);
});

test("Fail-closed NaN/Infinity gate, Freivalds O(N^2) corruption detection + auto-heal, and Ed25519 receipt", async () => {
  const N = 24;
  const engine = new TernaryDeltaMatmul({
    M: N,
    K: N,
    N,
    A: seededMatrixF64(N, N, 55),
    B: seededMatrixF64(N, N, 66),
  });

  assert.throws(() => engine.updateCellA(0, 0, NaN), /NON_FINITE_INPUT/);
  assert.throws(() => engine.applyBatchUpdates([], [{ k: 0, c: 0, value: Infinity }]), /NON_FINITE_INPUT/);

  // Clean Freivalds Trust Gate check passes
  const okGate = engine.verifyWithTrustGate();
  assert.equal(okGate.ok, true);
  assert.equal(okGate.healed, false);

  // Corrupt 1 cell in C -> Freivalds catches it and auto-heals via TRUST_FALLBACK (-1)
  engine.corruptCacheCellForTest(5, 7, 1.5);
  const brokenDirect = freivaldsVerifyF64(engine.A, engine.B, engine.C, N, N, N);
  assert.equal(brokenDirect.ok, false);

  const healedGate = engine.verifyWithTrustGate({ autoHeal: true });
  assert.equal(healedGate.ok, false);
  assert.equal(healedGate.healed, true);
  assert.equal(healedGate.freivaldsAfter.ok, true);
  assert.equal(healedGate.ternaryCounts.trustFallback, N * N);

  // WebCrypto Ed25519 receipt signing & verification + tamper reject
  const receipt = await engine.sealReceipt({ op: "post-heal-verify" });
  const verified = await TernaryDeltaMatmul.verifyReceipt(receipt, { expectedPublicKeys: receipt.publicKeyHex });
  assert.equal(verified.ok, true);
  assert.equal(verified.signatureValid, true);

  const tampered = structuredClone(receipt);
  tampered.payload.freivaldsOk = false;
  const bad = await TernaryDeltaMatmul.verifyReceipt(tampered, { expectedPublicKeys: receipt.publicKeyHex });
  assert.equal(bad.ok, false);
});
