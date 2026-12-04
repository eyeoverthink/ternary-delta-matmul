# Ternary Delta Matmul (`v2.0.0`)

[![CI](https://github.com/eyeoverthink/ternary-delta-matmul/actions/workflows/ci.yml/badge.svg)](https://github.com/eyeoverthink/ternary-delta-matmul/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

**Zero-dependency incremental matrix multiplication engine** uniting **cellular grids**, **ternary gating (`-1 / 0 / +1`)**, **Freivalds' $O(N^2)$ verification Trust Gate**, **exact `BigInt` 0-error proofs**, and **WebCrypto Ed25519 signed receipts**.

- **Live 100% Offline Cellular-Grid Studio:** https://eyeoverthink.github.io/ternary-delta-matmul/
- **Repository:** https://github.com/eyeoverthink/ternary-delta-matmul (`v2.0.0`, Apache-2.0)

---

## Core Mechanism

For $C = A \cdot B$ ($A \in \mathbb{R}^{M \times K}$, $B \in \mathbb{R}^{K \times N}$):
- Editing a single input $A'[r, k] = A[r, k] + \Delta$ mathematically affects **only row $r$ of $C$**:
  $$C'[r, j] = C[r, j] + \Delta \cdot B[k, j] \qquad \forall j \in [0, N)$$
- Every output cell in $C$ receives a **Ternary Gate state**:
  - `0` (**REUSE**): unaffected cells (`0` FLOPs, reused verbatim).
  - `+1` (**DELTA_UPDATE**): sparse rank-1 / batch delta applied in $N$ FMAs instead of $M K N$ (an **$M \cdot K$** FLOP reduction).
  - `-1` (**TRUST_FALLBACK**): automatic exact full recompute when batch edit density exceeds `breakevenRatio` or when **Freivalds' $O(N^2)$ randomized Trust Gate** ($A'(B'r) \stackrel{?}{=} C'r$) detects floating-point drift or cache corruption.

## Verification and receipts (v2.0.0)

- **Freivalds vectors are fresh random bits** from `crypto.getRandomValues` on every check. Passing `{ seed }` gives reproducible vectors for tests; such a result has `seeded: true, trusted: false`, because anyone who knows the vectors can build a wrong `C` that passes.
- **Tolerance is relative** to the size of the numbers added (`relativeTolerance`, default `1e-9`); the absolute `tolerance` / `driftTolerance` now defaults to `0`.
- **Indices must be integers in range**; anything else throws a `RangeError`.
- **Receipts** now also carry `aSha256`, `bSha256` and `publicKeyHex`. `verifyReceipt(receipt, { expectedPublicKeys })` checks the signature against a key *you* trust (64-hex raw Ed25519 key, or an array). Without one it returns `{ ok: false, trusted: false, error: "NO_TRUSTED_KEY" }`. Small-order keys are always refused.

## Quick Start

```bash
npm install @eyeoverthink/ternary-delta-matmul
npm test       # Runs exact BigInt 0-error proof + Float64 delta/fallback/Freivalds/Ed25519 tests
npm run benchmark
```

## License

Apache-2.0 — see [LICENSE](LICENSE).
