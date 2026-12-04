# Ternary Delta Matmul (`v1.0.0`)

[![CI](https://github.com/eyeoverthink/ternary-delta-matmul/actions/workflows/ci.yml/badge.svg)](https://github.com/eyeoverthink/ternary-delta-matmul/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

**Zero-dependency incremental matrix multiplication engine** uniting **cellular grids**, **ternary gating (`-1 / 0 / +1`)**, **Freivalds' $O(N^2)$ verification Trust Gate**, **exact `BigInt` 0-error proofs**, and **WebCrypto Ed25519 signed receipts**.

- **Live 100% Offline Cellular-Grid Studio:** https://eyeoverthink.github.io/ternary-delta-matmul/
- **Repository:** https://github.com/eyeoverthink/ternary-delta-matmul (`v1.0.0`, Apache-2.0)

---

## Core Mechanism

For $C = A \cdot B$ ($A \in \mathbb{R}^{M \times K}$, $B \in \mathbb{R}^{K \times N}$):
- Editing a single input $A'[r, k] = A[r, k] + \Delta$ mathematically affects **only row $r$ of $C$**:
  $$C'[r, j] = C[r, j] + \Delta \cdot B[k, j] \qquad \forall j \in [0, N)$$
- Every output cell in $C$ receives a **Ternary Gate state**:
  - `0` (**REUSE**): unaffected cells (`0` FLOPs, reused verbatim).
  - `+1` (**DELTA_UPDATE**): sparse rank-1 / batch delta applied in $N$ FMAs instead of $M K N$ (an **$M \cdot K$** FLOP reduction).
  - `-1` (**TRUST_FALLBACK**): automatic exact full recompute when batch edit density exceeds `breakevenRatio` or when **Freivalds' $O(N^2)$ randomized Trust Gate** ($A'(B'r) \stackrel{?}{=} C'r$) detects floating-point drift or cache corruption.

## Quick Start

```bash
npm install @eyeoverthink/ternary-delta-matmul
npm test       # Runs exact BigInt 0-error proof + Float64 delta/fallback/Freivalds/Ed25519 tests
npm run benchmark
```

## License

Apache-2.0 — see [LICENSE](LICENSE).
