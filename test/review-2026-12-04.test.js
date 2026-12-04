// Regression tests for the 2026-12-04 review findings.
import test from "node:test";
import assert from "node:assert/strict";
import {
  TernaryDeltaMatmul,
  fullMatmulF64,
  freivaldsVerifyF64,
  createMulberry32,
  seededMatrixF64,
  incrementalUpdateCellABigInt,
  fullMatmulBigInt,
  isSmallOrderKey,
} from "../src/ternary-delta-matmul.js";

const subtle = globalThis.crypto.subtle;
const b64 = (u8) => Buffer.from(u8).toString("base64");

// Builds a C with 21 wrong cells in row 0 that passes every round of Freivalds when the attacker knows the
// verifier's r vectors (the old default: public seed 0x51a7f00d). Ported from the review's check.mjs.
function forgeAgainstSeed(seed) {
  const M = 8, K = 8, N = 64, rounds = 20;
  const ri = createMulberry32(77);
  const A = Array.from({ length: M * K }, () => Math.floor(ri() * 19) - 9);
  const B = Array.from({ length: K * N }, () => Math.floor(ri() * 19) - 9);
  const rng = createMulberry32(seed);
  const R = [];
  for (let r = 0; r < rounds; r++) R.push(Array.from({ length: N }, () => (rng() < 0.5 ? 0 : 1)));
  const cols = 21;
  const gcd = (a, b) => { a = a < 0n ? -a : a; b = b < 0n ? -b : b; while (b) [a, b] = [b, a % b]; return a; };
  const mat = R.map((row) => row.slice(0, cols).map((x) => [BigInt(x), 1n]));
  const add = ([a, b], [c, d]) => { const n = a * d + c * b, den = b * d, g = gcd(n, den) || 1n; return [n / g, den / g]; };
  const mul = ([a, b], [c, d]) => { const n = a * c, den = b * d, g = gcd(n, den) || 1n; return [n / g, den / g]; };
  const neg = ([a, b]) => [-a, b];
  const inv = ([a, b]) => (a < 0n ? [-b, -a] : [b, a]);
  const pivots = []; let row = 0;
  for (let c = 0; c < cols && row < mat.length; c++) {
    let p = -1; for (let r = row; r < mat.length; r++) if (mat[r][c][0] !== 0n) { p = r; break; }
    if (p < 0) continue; [mat[row], mat[p]] = [mat[p], mat[row]];
    const iv = inv(mat[row][c]); mat[row] = mat[row].map((x) => mul(x, iv));
    for (let r = 0; r < mat.length; r++) if (r !== row && mat[r][c][0] !== 0n) { const f = mat[r][c]; mat[r] = mat[r].map((x, j) => add(x, neg(mul(f, mat[row][j])))); }
    pivots.push(c); row++;
  }
  const free = [...Array(cols).keys()].find((c) => !pivots.includes(c));
  const x = Array.from({ length: cols }, () => [0n, 1n]); x[free] = [1n, 1n];
  pivots.forEach((c, r) => { x[c] = neg(mat[r][free]); });
  let lcm = 1n; for (const [, d] of x) lcm = (lcm * d) / gcd(lcm, d);
  const xi = x.map(([n, d]) => (n * lcm) / d);
  const e = new TernaryDeltaMatmul({ M, K, N, A, B });
  for (let j = 0; j < cols; j++) e.C[j] += Number(xi[j]);
  const ref = fullMatmulF64(e.A, e.B, M, K, N).C;
  let wrong = 0;
  for (let i = 0; i < ref.length; i++) if (ref[i] !== e.C[i]) wrong++;
  return { e, wrong, M, K, N };
}

test("Freivalds: a C forged against the old public seed is caught by the default (fresh random) check", async () => {
  const { e, wrong, M, K, N } = forgeAgainstSeed(0x51a7f00d);
  assert.equal(wrong, 21);
  // Reproducible seeded mode still exists, and is labelled untrusted.
  const seeded = freivaldsVerifyF64(e.A, e.B, e.C, M, K, N, { seed: 0x51a7f00d });
  assert.equal(seeded.ok, true, "the forgery does pass when the seed is known (that is why seeded = untrusted)");
  assert.equal(seeded.seeded, true);
  assert.equal(seeded.trusted, false);
  // Default: fresh CSPRNG vectors.
  const fresh = freivaldsVerifyF64(e.A, e.B, e.C, M, K, N);
  assert.equal(fresh.ok, false);
  assert.equal(fresh.trusted, true);
  const gate = e.verifyWithTrustGate({ autoHeal: false });
  assert.equal(gate.ok, false);
  // The receipt no longer certifies the wrong C.
  const rec = await e.sealReceipt({ note: "wrong C" });
  assert.equal(rec.payload.freivaldsOk, false);
});

test("Freivalds tolerance is relative: correct large product passes, a doubled tiny product fails", () => {
  const M = 64, K = 256, N = 64;
  const ri = createMulberry32(5);
  const A = Array.from({ length: M * K }, () => (ri() - 0.5) * 2e3);
  const B = Array.from({ length: K * N }, () => (ri() - 0.5) * 2e3);
  const big = new TernaryDeltaMatmul({ M, K, N, A, B });
  assert.equal(big.verifyWithTrustGate({ autoHeal: false }).ok, true);
  const tiny = new TernaryDeltaMatmul({ M, K, N, A: A.map((v) => v * 1e-9), B: B.map((v) => v * 1e-9) });
  for (let i = 0; i < tiny.C.length; i++) tiny.C[i] *= 2;
  assert.equal(tiny.verifyWithTrustGate({ autoHeal: false }).ok, false);
});

test("Fractional, negative and non-number indices throw instead of writing the wrong cell or NaN", () => {
  for (const [M, K, N] of [[4, 4, 4], [4, 3, 4]]) {
    const e = new TernaryDeltaMatmul({ M, K, N, A: seededMatrixF64(M, K, 3), B: seededMatrixF64(K, N, 4) });
    const A0 = Array.from(e.A), C0 = Array.from(e.C);
    assert.throws(() => e.updateCellA(1.5, 0, 99), RangeError);
    assert.throws(() => e.updateCellA(0, 0.5, 99), RangeError);
    assert.throws(() => e.updateCellA("1", 0, 99), RangeError);
    assert.throws(() => e.updateCellB(0, 1.5, 99), RangeError);
    assert.throws(() => e.updateCellB(NaN, 0, 99), RangeError);
    assert.throws(() => e.applyBatchUpdates([{ r: 0, k: 0.5, value: 1 }], []), RangeError);
    assert.throws(() => e.applyBatchUpdates([], [{ k: 0, c: 2.5, value: 1 }]), RangeError);
    assert.throws(() => e.corruptCacheCellForTest(0.5, 0, 1), RangeError);
    assert.deepEqual(Array.from(e.A), A0);
    assert.deepEqual(Array.from(e.C), C0);
  }
  const A = [1n, 2n, 3n, 4n], B = [5n, 6n, 7n, 8n], C = fullMatmulBigInt(A, B, 2, 2, 2);
  assert.throws(() => incrementalUpdateCellABigInt(A, B, C, 2, 2, 2, 0.5, 0, 9n), RangeError);
});

test("Receipts: verified only against a caller-pinned key; attacker keys and small-order keys refused", async () => {
  const e = new TernaryDeltaMatmul({ M: 4, K: 4, N: 4, A: seededMatrixF64(4, 4, 1), B: seededMatrixF64(4, 4, 2) });
  const kp = await subtle.generateKey({ name: "Ed25519" }, true, ["sign", "verify"]);
  const rec = await e.sealReceipt({ op: "x" }, { keyPair: kp });
  const pinned = Buffer.from(await subtle.exportKey("raw", kp.publicKey)).toString("hex");
  assert.equal(rec.publicKeyHex, pinned);
  assert.match(rec.payload.aSha256, /^[0-9a-f]{64}$/);
  assert.match(rec.payload.bSha256, /^[0-9a-f]{64}$/);

  const good = await TernaryDeltaMatmul.verifyReceipt(rec, { expectedPublicKeys: pinned });
  assert.equal(good.ok, true);
  assert.equal(good.trusted, true);

  // No key given: not trusted, even though the signature itself is valid.
  const noKey = await TernaryDeltaMatmul.verifyReceipt(rec);
  assert.equal(noKey.ok, false);
  assert.equal(noKey.trusted, false);
  assert.equal(noKey.signatureValid, true);
  assert.equal(noKey.error, "NO_TRUSTED_KEY");

  // Attacker-made receipt with the attacker's own key.
  const atk = await subtle.generateKey({ name: "Ed25519" }, true, ["sign", "verify"]);
  const forged = await e.sealReceipt({ claim: "anything" }, { keyPair: atk });
  const r1 = await TernaryDeltaMatmul.verifyReceipt(forged, { expectedPublicKeys: [pinned] });
  assert.equal(r1.ok, false);
  assert.equal(r1.error, "UNTRUSTED_PUBLIC_KEY");

  // Keyless small-order forgery (R = identity, S = 0) is refused even if the caller "pins" that key.
  const payload = { ...rec.payload, lastOpSummary: { claim: "keyless" } };
  const id = new Uint8Array(32); id[0] = 1;
  const z = new Uint8Array(64); z[0] = 1;
  const idSpki = Buffer.concat([Buffer.from("302a300506032b6570032100", "hex"), Buffer.from(id)]);
  const keyless = { payload, signatureB64: b64(z), publicKeySpkiB64: b64(idSpki) };
  const idHex = Buffer.from(id).toString("hex");
  const r2 = await TernaryDeltaMatmul.verifyReceipt(keyless, { expectedPublicKeys: idHex });
  assert.equal(r2.ok, false);
  assert.equal(r2.error, "SMALL_ORDER_PUBLIC_KEY");
  // With the sign bit set it is the same point and is still refused.
  const id2 = Buffer.from(id); id2[31] |= 0x80;
  assert.equal(isSmallOrderKey(id2.toString("hex")), true);
  assert.equal(isSmallOrderKey(pinned), false);
});
