export const VERSION: string;

export const TERNARY_STATE: {
  readonly TRUST_FALLBACK: -1;
  readonly REUSE: 0;
  readonly DELTA_UPDATE: 1;
};

export function createMulberry32(seed?: number): () => number;
/** Unpredictable [0,1) numbers from crypto.getRandomValues. */
export function createSecureRandom(): () => number;
/** True when the 64-hex raw Ed25519 key is malformed or a small-order point (sign bit ignored). */
export function isSmallOrderKey(pubHex: string): boolean;

export interface FreivaldsResult {
  ok: boolean;
  rounds: number;
  maxResidual: number;
  tolerance: number;
  relativeTolerance: number;
  /** true when options.seed was given: the r vectors are reproducible, so the result is not a trust decision. */
  seeded: boolean;
  /** true only for fresh CSPRNG vectors. */
  trusted: boolean;
  verificationFlops: number;
}

export interface ReceiptVerification {
  ok: boolean;
  trusted: boolean;
  signatureValid?: boolean;
  publicKeyHex?: string;
  error?: "INVALID_RECEIPT_SCHEMA" | "INVALID_PUBLIC_KEY" | "SMALL_ORDER_PUBLIC_KEY" | "NO_TRUSTED_KEY" | "UNTRUSTED_PUBLIC_KEY" | string;
}
export function fullMatmulF64(A: Float64Array | number[], B: Float64Array | number[], M: number, K: number, N: number): { C: Float64Array; flops: number };
export function fullMatmulBigInt(A: bigint[] | BigInt64Array, B: bigint[] | BigInt64Array, M: number, K: number, N: number): bigint[];
export function incrementalUpdateCellABigInt(A: bigint[], B: bigint[], C: bigint[], M: number, K: number, N: number, r: number, k: number, newValue: bigint | number): { affectedCells: number; reusedCells: number; deltaFlops: number; fullFlops: number };
export function freivaldsVerifyF64(A: Float64Array, B: Float64Array, C: Float64Array, M: number, K: number, N: number, options?: { rounds?: number; tolerance?: number; relativeTolerance?: number; seed?: number }): FreivaldsResult;
export function seededMatrixF64(rows: number, cols: number, seed?: number): Float64Array;

export class TernaryDeltaMatmul {
  readonly M: number;
  readonly K: number;
  readonly N: number;
  A: Float64Array;
  B: Float64Array;
  C: Float64Array;
  ternaryGrid: Int8Array;
  constructor(opts: { M: number; K: number; N: number; A: Float64Array | number[]; B: Float64Array | number[]; breakevenRatio?: number; driftTolerance?: number; relativeDriftTolerance?: number; verifyRounds?: number });
  getTernaryCounts(): { reuse: number; deltaUpdate: number; trustFallback: number; totalCells: number };
  updateCellA(r: number, k: number, newValue: number): Record<string, unknown>;
  updateCellB(k: number, c: number, newValue: number): Record<string, unknown>;
  applyBatchUpdates(editsA?: Array<{ r: number; k: number; value: number }>, editsB?: Array<{ k: number; c: number; value: number }>): Record<string, unknown>;
  corruptCacheCellForTest(r: number, c: number, delta?: number): void;
  verifyWithTrustGate(opts?: { autoHeal?: boolean; seed?: number }): Record<string, unknown>;
  outputSha256Hex(): Promise<string>;
  inputSha256Hex(): Promise<{ aSha256: string; bSha256: string }>;
  sealReceipt(lastOpSummary?: Record<string, unknown>, options?: { issuedAt?: string; keyPair?: CryptoKeyPair }): Promise<Record<string, unknown>>;
  static verifyReceipt(receipt: Record<string, unknown>, opts?: { expectedPublicKeys?: string | string[] }): Promise<ReceiptVerification>;
}
