/**
 * ternary-delta-matmul.js
 * Incremental Matrix Multiplication C = A * B Uniting:
 * - Cellular Grid Differential Propagation (C'[r,j] = C[r,j] + dA * B[k,j])
 * - Ternary Gating (-1 TRUST_FALLBACK, 0 REUSE, +1 DELTA_UPDATE)
 * - Freivalds' O(N^2) Randomized Verification Trust Gate
 * - Exact BigInt 0-Error Algebraic Proof Mode
 * - WebCrypto SHA-256 + Ed25519 Signed Computation Receipts
 *
 * SPDX-License-Identifier: Apache-2.0
 */

const textEncoder = new TextEncoder();

export const VERSION = "2.0.0";

export const TERNARY_STATE = Object.freeze({
  TRUST_FALLBACK: -1,
  REUSE: 0,
  DELTA_UPDATE: 1,
});

function bytesToHex(bytes) {
  let out = "";
  for (let i = 0; i < bytes.length; i++) out += bytes[i].toString(16).padStart(2, "0");
  return out;
}

function bytesToBase64(bytes) {
  if (typeof Buffer !== "undefined") return Buffer.from(bytes).toString("base64");
  let bin = "";
  for (let i = 0; i < bytes.length; i++) bin += String.fromCharCode(bytes[i]);
  return btoa(bin);
}

function base64ToBytes(b64) {
  if (typeof Buffer !== "undefined") return new Uint8Array(Buffer.from(b64, "base64"));
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

export function createMulberry32(seed = 0x51a7f00d) {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Fresh, unpredictable bits from the platform CSPRNG (crypto.getRandomValues).
 * Returns a function with the same shape as createMulberry32: () => number in [0, 1).
 * Each call consumes 32 random bits, so `rng() < 0.5` is one fair, unpredictable bit.
 */
export function createSecureRandom() {
  const buf = new Uint32Array(256);
  let pos = buf.length;
  return () => {
    if (pos >= buf.length) {
      globalThis.crypto.getRandomValues(buf);
      pos = 0;
    }
    return buf[pos++] / 4294967296;
  };
}

/**
 * Throws a RangeError unless `value` is an integer in [0, limit).
 * Fractional indices used to be accepted and wrote the wrong cell or NaN while reporting success.
 */
function assertIndex(value, limit, label) {
  if (!Number.isInteger(value) || value < 0 || value >= limit) {
    throw new RangeError(`INDEX_OUT_OF_RANGE: ${label}=${value} must be an integer in [0, ${limit})`);
  }
}

// The 8 small-order Ed25519 points (and the two non-canonical encodings of 0 and 1), as in libsodium's blocklist,
// compared with the sign bit cleared (copied from @eyeoverthink/sva-gate src/receipt.js isSmallOrderKey).
// With such a public key, R = identity and S = 0 verify for ANY message, and WebCrypto does not refuse it,
// so a "signature" can be made with no private key at all.
const SMALL_ORDER_HEX = [
  "0000000000000000000000000000000000000000000000000000000000000000",
  "0100000000000000000000000000000000000000000000000000000000000000",
  "26e8958fc2b227b045c3f489f2ef98f0d5dfac05d3c63339b13802886d53fc05",
  "c7176a703d4dd84fba3c0b760d10670f2a2053fa2c39ccc64ec7fd7792ac037a",
  "ecffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff7f",
  "edffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff7f",
  "eeffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff7f",
];
const HEX64 = /^[0-9a-f]{64}$/i;
const ED25519_SPKI_PREFIX = "302a300506032b6570032100";

/** True when `pubHex` (32-byte raw Ed25519 key as hex) is not 64 hex chars or is a small-order point. */
export function isSmallOrderKey(pubHex) {
  if (!HEX64.test(String(pubHex || ""))) return true;
  const b = hexToBytes(pubHex);
  b[31] &= 0x7f;
  const h = bytesToHex(b);
  return SMALL_ORDER_HEX.includes(h);
}

function hexToBytes(hex) {
  const out = new Uint8Array(hex.length / 2);
  for (let i = 0; i < out.length; i++) out[i] = parseInt(hex.slice(i * 2, i * 2 + 2), 16);
  return out;
}

function trustedKeySet(expectedPublicKeys) {
  if (expectedPublicKeys == null) return null;
  const list = Array.isArray(expectedPublicKeys) ? expectedPublicKeys : [expectedPublicKeys];
  return new Set(
    list.map((k) => String(k).toLowerCase()).filter((k) => HEX64.test(k) && !isSmallOrderKey(k)),
  );
}

function assertFiniteArray(arr, expectedLen, name) {
  if (!arr || arr.length !== expectedLen) {
    throw new Error(`${name}_LENGTH_MISMATCH: expected ${expectedLen}, got ${arr ? arr.length : 0}`);
  }
  for (let i = 0; i < expectedLen; i++) {
    if (!Number.isFinite(arr[i])) {
      throw new Error(`NON_FINITE_${name}: index ${i} = ${arr[i]}`);
    }
  }
}

/**
 * Standard exact row-major matrix multiplication C = A(M x K) * B(K x N).
 */
export function fullMatmulF64(A, B, M, K, N) {
  assertFiniteArray(A, M * K, "A");
  assertFiniteArray(B, K * N, "B");
  const C = new Float64Array(M * N);
  for (let i = 0; i < M; i++) {
    const aRow = i * K;
    const cRow = i * N;
    for (let k = 0; k < K; k++) {
      const aik = A[aRow + k];
      if (aik === 0) continue;
      const bRow = k * N;
      for (let j = 0; j < N; j++) {
        C[cRow + j] += aik * B[bRow + j];
      }
    }
  }
  return { C, flops: M * K * N };
}

/**
 * Arbitrary-precision BigInt matmul proving exact 0-error algebraic equivalence.
 */
export function fullMatmulBigInt(A, B, M, K, N) {
  if (A.length !== M * K || B.length !== K * N) {
    throw new Error("BIGINT_SHAPE_MISMATCH");
  }
  const C = new Array(M * N).fill(0n);
  for (let i = 0; i < M; i++) {
    const aRow = i * K;
    const cRow = i * N;
    for (let k = 0; k < K; k++) {
      const aik = BigInt(A[aRow + k]);
      if (aik === 0n) continue;
      const bRow = k * N;
      for (let j = 0; j < N; j++) {
        C[cRow + j] += aik * BigInt(B[bRow + j]);
      }
    }
  }
  return C;
}

export function incrementalUpdateCellABigInt(A, B, C, M, K, N, r, k, newValue) {
  assertIndex(r, M, "r");
  assertIndex(k, K, "k");
  const newBig = BigInt(newValue);
  const delta = newBig - BigInt(A[r * K + k]);
  A[r * K + k] = newBig;
  const cRow = r * N;
  const bRow = k * N;
  if (delta !== 0n) {
    for (let j = 0; j < N; j++) {
      C[cRow + j] += delta * BigInt(B[bRow + j]);
    }
  }
  return { affectedCells: N, reusedCells: (M - 1) * N, deltaFlops: N, fullFlops: M * K * N };
}

/**
 * Freivalds' O(N^2) randomized verification algorithm:
 * Tests P = A(Br) vs Q = Cr over `rounds` binary vectors r in {0,1}^N.
 * Per-round error probability <= 2^-1 => `rounds = 20` gives <= 2^-20 < 10^-6 false acceptance in O(N^2) work.
 *
 * That bound only holds when the r vectors are unknown to whoever produced C. By default each call draws
 * fresh vectors from crypto.getRandomValues (`trusted: true`). Passing `options.seed` makes the vectors
 * reproducible (for tests); anyone who knows the seed can build a wrong C that passes, so the result is
 * labelled `seeded: true, trusted: false`.
 *
 * Tolerance: a row passes when |A(Br) - Cr| <= tolerance + relativeTolerance * scale, where scale is
 * sum_k |A_ik| sum_j r_j|B_kj| + sum_j r_j|C_ij| (the size of the numbers that were added). The default
 * relativeTolerance (1e-9) is far above Float64 rounding (about K * 2^-53) and far below a real error; the
 * default absolute tolerance is 0, so a wrong product of tiny numbers is no longer accepted.
 */
export function freivaldsVerifyF64(A, B, C, M, K, N, options = {}) {
  const rounds = options.rounds ?? 20;
  const tolerance = options.tolerance ?? 0;
  const relativeTolerance = options.relativeTolerance ?? 1e-9;
  const seeded = options.seed !== undefined && options.seed !== null;
  const rng = seeded ? createMulberry32(options.seed) : createSecureRandom();

  const rVec = new Float64Array(N);
  const brVec = new Float64Array(K);
  const brAbsVec = new Float64Array(K);
  const abrVec = new Float64Array(M);
  const crVec = new Float64Array(M);

  let maxResidual = 0;
  let maxExcess = -Infinity;
  for (let round = 0; round < rounds; round++) {
    for (let j = 0; j < N; j++) rVec[j] = rng() < 0.5 ? 0 : 1;

    // Br (K x N * N)
    for (let k = 0; k < K; k++) {
      let s = 0;
      let sAbs = 0;
      const bRow = k * N;
      for (let j = 0; j < N; j++) {
        if (rVec[j] !== 0) {
          s += B[bRow + j];
          sAbs += Math.abs(B[bRow + j]);
        }
      }
      brVec[k] = s;
      brAbsVec[k] = sAbs;
    }

    // A(Br) (M x K * K) and Cr (M x N * N)
    for (let i = 0; i < M; i++) {
      let sA = 0;
      const aRow = i * K;
      let scale = 0;
      for (let k = 0; k < K; k++) {
        sA += A[aRow + k] * brVec[k];
        scale += Math.abs(A[aRow + k]) * brAbsVec[k];
      }
      abrVec[i] = sA;

      let sC = 0;
      const cRow = i * N;
      for (let j = 0; j < N; j++) {
        if (rVec[j] !== 0) {
          sC += C[cRow + j];
          scale += Math.abs(C[cRow + j]);
        }
      }
      crVec[i] = sC;

      const diff = Math.abs(abrVec[i] - crVec[i]);
      if (!Number.isFinite(diff)) {
        return {
          ok: false,
          rounds: round + 1,
          maxResidual: Infinity,
          tolerance,
          relativeTolerance,
          seeded,
          trusted: !seeded,
          verificationFlops: (round + 1) * (K * N + M * K + M * N),
        };
      }
      if (diff > maxResidual) maxResidual = diff;
      const excess = diff - (tolerance + relativeTolerance * scale);
      if (excess > maxExcess) maxExcess = excess;
    }
  }

  return {
    ok: maxExcess <= 0,
    rounds,
    maxResidual,
    tolerance,
    relativeTolerance,
    seeded,
    trusted: !seeded,
    verificationFlops: rounds * (K * N + M * K + M * N),
  };
}

export class TernaryDeltaMatmul {
  constructor({
    M,
    K,
    N,
    A,
    B,
    breakevenRatio = 0.45,
    driftTolerance = 0,
    relativeDriftTolerance = 1e-9,
    verifyRounds = 20,
  }) {
    if (!Number.isInteger(M) || !Number.isInteger(K) || !Number.isInteger(N) || M < 1 || K < 1 || N < 1) {
      throw new Error("INVALID_DIMENSIONS");
    }
    this.M = M;
    this.K = K;
    this.N = N;
    this.breakevenRatio = breakevenRatio;
    this.driftTolerance = driftTolerance;
    this.relativeDriftTolerance = relativeDriftTolerance;
    this.verifyRounds = verifyRounds;

    this.A = Float64Array.from(A);
    this.B = Float64Array.from(B);
    assertFiniteArray(this.A, M * K, "A");
    assertFiniteArray(this.B, K * N, "B");

    const init = fullMatmulF64(this.A, this.B, M, K, N);
    this.C = init.C;
    this.ternaryGrid = new Int8Array(M * N); // all 0 (REUSE)

    this.history = {
      incrementalOps: 0,
      fallbackRebuilds: 0,
      cumulativeDeltaFlops: 0,
      cumulativeFullEquivalentFlops: 0,
    };
  }

  getTernaryCounts() {
    let reuse = 0;
    let deltaUpdate = 0;
    let trustFallback = 0;
    for (let i = 0; i < this.ternaryGrid.length; i++) {
      const v = this.ternaryGrid[i];
      if (v === TERNARY_STATE.DELTA_UPDATE) deltaUpdate += 1;
      else if (v === TERNARY_STATE.TRUST_FALLBACK) trustFallback += 1;
      else reuse += 1;
    }
    return { reuse, deltaUpdate, trustFallback, totalCells: this.ternaryGrid.length };
  }

  /**
   * Single-cell update A[r, k] = newValue:
   * Only row r of C is mathematically affected: C[r, j] += (newValue - old) * B[k, j].
   */
  updateCellA(r, k, newValue) {
    assertIndex(r, this.M, "r");
    assertIndex(k, this.K, "k");
    if (!Number.isFinite(newValue)) throw new Error(`NON_FINITE_INPUT: A[${r},${k}]=${newValue}`);

    const idx = r * this.K + k;
    const oldVal = this.A[idx];
    const delta = newValue - oldVal;
    this.A[idx] = newValue;

    this.ternaryGrid.fill(TERNARY_STATE.REUSE);
    const cRow = r * this.N;
    const bRow = k * this.N;
    if (delta !== 0) {
      for (let j = 0; j < this.N; j++) {
        this.C[cRow + j] += delta * this.B[bRow + j];
        this.ternaryGrid[cRow + j] = TERNARY_STATE.DELTA_UPDATE;
      }
    }

    const fullFlops = this.M * this.K * this.N;
    const deltaFlops = delta === 0 ? 0 : this.N;
    this.history.incrementalOps += 1;
    this.history.cumulativeDeltaFlops += deltaFlops;
    this.history.cumulativeFullEquivalentFlops += fullFlops;

    return {
      mode: "DELTA_UPDATE_A",
      editedCell: { matrix: "A", r, k, oldVal, newValue, delta },
      affectedCells: delta === 0 ? 0 : this.N,
      reusedCells: delta === 0 ? this.M * this.N : (this.M - 1) * this.N,
      deltaFlops,
      fullFlops,
      flopsSavedPct: Number((((fullFlops - deltaFlops) / fullFlops) * 100).toFixed(4)),
      ternaryCounts: this.getTernaryCounts(),
    };
  }

  /**
   * Single-cell update B[k, c] = newValue:
   * Only column c of C is mathematically affected: C[i, c] += A[i, k] * (newValue - old).
   */
  updateCellB(k, c, newValue) {
    assertIndex(k, this.K, "k");
    assertIndex(c, this.N, "c");
    if (!Number.isFinite(newValue)) throw new Error(`NON_FINITE_INPUT: B[${k},${c}]=${newValue}`);

    const idx = k * this.N + c;
    const oldVal = this.B[idx];
    const delta = newValue - oldVal;
    this.B[idx] = newValue;

    this.ternaryGrid.fill(TERNARY_STATE.REUSE);
    if (delta !== 0) {
      for (let i = 0; i < this.M; i++) {
        this.C[i * this.N + c] += this.A[i * this.K + k] * delta;
        this.ternaryGrid[i * this.N + c] = TERNARY_STATE.DELTA_UPDATE;
      }
    }

    const fullFlops = this.M * this.K * this.N;
    const deltaFlops = delta === 0 ? 0 : this.M;
    this.history.incrementalOps += 1;
    this.history.cumulativeDeltaFlops += deltaFlops;
    this.history.cumulativeFullEquivalentFlops += fullFlops;

    return {
      mode: "DELTA_UPDATE_B",
      editedCell: { matrix: "B", k, c, oldVal, newValue, delta },
      affectedCells: delta === 0 ? 0 : this.M,
      reusedCells: delta === 0 ? this.M * this.N : this.M * (this.N - 1),
      deltaFlops,
      fullFlops,
      flopsSavedPct: Number((((fullFlops - deltaFlops) / fullFlops) * 100).toFixed(4)),
      ternaryCounts: this.getTernaryCounts(),
    };
  }

  /**
   * Batch sparse delta C' = C + dA*B + A*dB + dA*dB.
   * Automatically routes to TRUST_FALLBACK (-1) when estimated sparse cost >= breakevenRatio * fullFlops.
   */
  applyBatchUpdates(editsA = [], editsB = []) {
    for (const e of editsA) {
      if (!Number.isInteger(e.r) || e.r < 0 || e.r >= this.M || !Number.isInteger(e.k) || e.k < 0 || e.k >= this.K) {
        throw new RangeError(`A_INDEX_OUT_OF_RANGE: r=${e.r}, k=${e.k} must be integers in range`);
      }
      if (!Number.isFinite(e.value)) throw new Error(`NON_FINITE_INPUT: A[${e.r},${e.k}]=${e.value}`);
    }
    for (const e of editsB) {
      if (!Number.isInteger(e.k) || e.k < 0 || e.k >= this.K || !Number.isInteger(e.c) || e.c < 0 || e.c >= this.N) {
        throw new RangeError(`B_INDEX_OUT_OF_RANGE: k=${e.k}, c=${e.c} must be integers in range`);
      }
      if (!Number.isFinite(e.value)) throw new Error(`NON_FINITE_INPUT: B[${e.k},${e.c}]=${e.value}`);
    }

    // Deduplicate edits by index (last edit wins cleanly)
    const deltaAMap = new Map();
    for (const e of editsA) {
      const idx = e.r * this.K + e.k;
      const base = this.A[idx];
      deltaAMap.set(idx, { r: e.r, k: e.k, delta: e.value - base, newValue: e.value });
    }
    const deltaBMap = new Map();
    for (const e of editsB) {
      const idx = e.k * this.N + e.c;
      const base = this.B[idx];
      deltaBMap.set(idx, { k: e.k, c: e.c, delta: e.value - base, newValue: e.value });
    }

    const activeA = Array.from(deltaAMap.values()).filter((x) => x.delta !== 0);
    const activeB = Array.from(deltaBMap.values()).filter((x) => x.delta !== 0);

    const fullFlops = this.M * this.K * this.N;
    const crossCount = activeA.reduce((acc, a) => {
      for (const b of activeB) if (a.k === b.k) acc += 1;
      return acc;
    }, 0);
    const estimatedDeltaFlops = activeA.length * this.N + activeB.length * this.M + crossCount;

    if (estimatedDeltaFlops >= this.breakevenRatio * fullFlops) {
      for (const a of activeA) this.A[a.r * this.K + a.k] = a.newValue;
      for (const b of activeB) this.B[b.k * this.N + b.c] = b.newValue;
      const rebuilt = fullMatmulF64(this.A, this.B, this.M, this.K, this.N);
      this.C = rebuilt.C;
      this.ternaryGrid.fill(TERNARY_STATE.TRUST_FALLBACK);
      this.history.fallbackRebuilds += 1;
      this.history.cumulativeDeltaFlops += fullFlops;
      this.history.cumulativeFullEquivalentFlops += fullFlops;
      return {
        mode: "TRUST_FALLBACK_DENSITY",
        editsAppliedA: activeA.length,
        editsAppliedB: activeB.length,
        affectedCells: this.M * this.N,
        reusedCells: 0,
        deltaFlops: fullFlops,
        fullFlops,
        flopsSavedPct: 0,
        ternaryCounts: this.getTernaryCounts(),
      };
    }

    // Apply C' = C + dA*B_old + A_new*dB (equivalent to C + dA*B_old + A_old*dB + dA*dB)
    this.ternaryGrid.fill(TERNARY_STATE.REUSE);

    for (const a of activeA) {
      this.A[a.r * this.K + a.k] = a.newValue;
      const cRow = a.r * this.N;
      const bRow = a.k * this.N;
      for (let j = 0; j < this.N; j++) {
        this.C[cRow + j] += a.delta * this.B[bRow + j];
        this.ternaryGrid[cRow + j] = TERNARY_STATE.DELTA_UPDATE;
      }
    }

    for (const b of activeB) {
      this.B[b.k * this.N + b.c] = b.newValue;
      for (let i = 0; i < this.M; i++) {
        this.C[i * this.N + b.c] += this.A[i * this.K + b.k] * b.delta;
        this.ternaryGrid[i * this.N + b.c] = TERNARY_STATE.DELTA_UPDATE;
      }
    }

    const counts = this.getTernaryCounts();
    const actualDeltaFlops = activeA.length * this.N + activeB.length * this.M;
    this.history.incrementalOps += 1;
    this.history.cumulativeDeltaFlops += actualDeltaFlops;
    this.history.cumulativeFullEquivalentFlops += fullFlops;

    return {
      mode: "SPARSE_BATCH_DELTA",
      editsAppliedA: activeA.length,
      editsAppliedB: activeB.length,
      affectedCells: counts.deltaUpdate,
      reusedCells: counts.reuse,
      deltaFlops: actualDeltaFlops,
      fullFlops,
      flopsSavedPct: Number((((fullFlops - actualDeltaFlops) / fullFlops) * 100).toFixed(4)),
      ternaryCounts: counts,
    };
  }

  corruptCacheCellForTest(r, c, delta = 1.0) {
    assertIndex(r, this.M, "r");
    assertIndex(c, this.N, "c");
    this.C[r * this.N + c] += delta;
  }

  /**
   * Trust Gate: verifies C == A*B in O(N^2) using Freivalds' algorithm.
   * On violation, marks grid -1 (TRUST_FALLBACK) and auto-heals via exact fullMatmulF64.
   * The r vectors are fresh CSPRNG bits unless `seed` is given (reproducible, labelled trusted: false).
   */
  verifyWithTrustGate({ autoHeal = true, seed } = {}) {
    const freivaldsBefore = freivaldsVerifyF64(this.A, this.B, this.C, this.M, this.K, this.N, {
      rounds: this.verifyRounds,
      tolerance: this.driftTolerance,
      relativeTolerance: this.relativeDriftTolerance,
      seed,
    });

    if (freivaldsBefore.ok) {
      return {
        ok: true,
        trusted: freivaldsBefore.trusted,
        healed: false,
        freivalds: freivaldsBefore,
        ternaryCounts: this.getTernaryCounts(),
      };
    }

    this.ternaryGrid.fill(TERNARY_STATE.TRUST_FALLBACK);
    if (!autoHeal) {
      return {
        ok: false,
        healed: false,
        freivaldsBefore,
        freivaldsAfter: null,
        ternaryCounts: this.getTernaryCounts(),
      };
    }

    const rebuilt = fullMatmulF64(this.A, this.B, this.M, this.K, this.N);
    this.C = rebuilt.C;
    this.history.fallbackRebuilds += 1;
    const freivaldsAfter = freivaldsVerifyF64(this.A, this.B, this.C, this.M, this.K, this.N, {
      rounds: this.verifyRounds,
      tolerance: this.driftTolerance,
      relativeTolerance: this.relativeDriftTolerance,
      seed,
    });

    return {
      ok: false,
      healed: true,
      freivaldsBefore,
      freivaldsAfter,
      ternaryCounts: this.getTernaryCounts(),
    };
  }

  async outputSha256Hex() {
    const view = new Uint8Array(this.C.buffer, this.C.byteOffset, this.C.byteLength);
    const digest = await globalThis.crypto.subtle.digest("SHA-256", view);
    return bytesToHex(new Uint8Array(digest));
  }

  async inputSha256Hex() {
    const hash = async (arr) => {
      const view = new Uint8Array(arr.buffer, arr.byteOffset, arr.byteLength);
      return bytesToHex(new Uint8Array(await globalThis.crypto.subtle.digest("SHA-256", view)));
    };
    return { aSha256: await hash(this.A), bSha256: await hash(this.B) };
  }

  /**
   * Signs a receipt over C's hash, A's and B's hashes and a Freivalds check run with fresh CSPRNG vectors.
   * A receipt is only as good as the key: verify it with `verifyReceipt(receipt, { expectedPublicKeys })`
   * using a key you obtained independently, never the one carried in the receipt.
   */
  async sealReceipt(lastOpSummary = {}, options = {}) {
    const issuedAt = options.issuedAt || new Date().toISOString();
    const outputSha256 = await this.outputSha256Hex();
    const { aSha256, bSha256 } = await this.inputSha256Hex();
    const freivalds = freivaldsVerifyF64(this.A, this.B, this.C, this.M, this.K, this.N, {
      rounds: this.verifyRounds,
      tolerance: this.driftTolerance,
      relativeTolerance: this.relativeDriftTolerance,
    });
    const keyPair =
      options.keyPair ||
      (await globalThis.crypto.subtle.generateKey({ name: "Ed25519" }, true, ["sign", "verify"]));

    const payload = {
      schema: "ternary-delta-matmul/1",
      issuedAt,
      shape: { M: this.M, K: this.K, N: this.N },
      outputSha256,
      aSha256,
      bSha256,
      freivaldsOk: freivalds.ok,
      maxResidual: freivalds.maxResidual,
      lastOpSummary,
      history: { ...this.history },
    };
    const canonical = textEncoder.encode(JSON.stringify(payload));
    const sig = new Uint8Array(
      await globalThis.crypto.subtle.sign("Ed25519", keyPair.privateKey, canonical),
    );
    const spki = new Uint8Array(await globalThis.crypto.subtle.exportKey("spki", keyPair.publicKey));
    return {
      payload,
      signatureB64: bytesToBase64(sig),
      publicKeySpkiB64: bytesToBase64(spki),
      publicKeyHex: bytesToHex(spki.slice(spki.length - 32)),
      edFxTag: `ED-FX:${bytesToHex(sig.slice(0, 8)).toUpperCase()}`,
    };
  }

  /**
   * Verifies a receipt against the public key(s) the CALLER trusts.
   *
   * `expectedPublicKeys`: one raw Ed25519 public key as 64 hex chars, or an array of them. The key carried in
   * the receipt is only used if it is one of these. Small-order keys are refused (with such a key a valid
   * "signature" can be made without any private key). With no expected key the result is
   * `{ ok: false, trusted: false, error: "NO_TRUSTED_KEY" }`: a signature checked against the receipt's own
   * key only shows that somebody has some key.
   */
  static async verifyReceipt(receipt, { expectedPublicKeys } = {}) {
    if (!receipt || !receipt.payload || receipt.payload.schema !== "ternary-delta-matmul/1") {
      return { ok: false, trusted: false, error: "INVALID_RECEIPT_SCHEMA" };
    }
    try {
      const spki = base64ToBytes(String(receipt.publicKeySpkiB64 || ""));
      if (spki.length !== 44 || bytesToHex(spki.slice(0, 12)) !== ED25519_SPKI_PREFIX) {
        return { ok: false, trusted: false, signatureValid: false, error: "INVALID_PUBLIC_KEY" };
      }
      const pubHex = bytesToHex(spki.slice(12));
      if (isSmallOrderKey(pubHex)) {
        return { ok: false, trusted: false, signatureValid: false, error: "SMALL_ORDER_PUBLIC_KEY", publicKeyHex: pubHex };
      }
      const pubKey = await globalThis.crypto.subtle.importKey(
        "spki",
        spki,
        { name: "Ed25519" },
        false,
        ["verify"],
      );
      const canonical = textEncoder.encode(JSON.stringify(receipt.payload));
      const signatureValid = await globalThis.crypto.subtle.verify(
        "Ed25519",
        pubKey,
        base64ToBytes(receipt.signatureB64),
        canonical,
      );
      const keys = trustedKeySet(expectedPublicKeys);
      if (keys === null) {
        return { ok: false, trusted: false, signatureValid, publicKeyHex: pubHex, error: "NO_TRUSTED_KEY" };
      }
      if (!keys.has(pubHex)) {
        return { ok: false, trusted: false, signatureValid, publicKeyHex: pubHex, error: "UNTRUSTED_PUBLIC_KEY" };
      }
      return {
        ok: signatureValid && receipt.payload.freivaldsOk === true,
        trusted: signatureValid,
        signatureValid,
        publicKeyHex: pubHex,
      };
    } catch (err) {
      return { ok: false, trusted: false, signatureValid: false, error: err.message };
    }
  }
}

export function seededMatrixF64(rows, cols, seed = 1) {
  const rng = createMulberry32(seed);
  const out = new Float64Array(rows * cols);
  for (let i = 0; i < out.length; i++) {
    out[i] = Math.round((rng() * 10 - 5) * 100) / 100;
  }
  return out;
}
