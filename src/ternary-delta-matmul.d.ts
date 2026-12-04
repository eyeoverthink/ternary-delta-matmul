export const VERSION: string;

export const TERNARY_STATE: {
  readonly TRUST_FALLBACK: -1;
  readonly REUSE: 0;
  readonly DELTA_UPDATE: 1;
};

export function createMulberry32(seed?: number): () => number;
export function fullMatmulF64(A: Float64Array | number[], B: Float64Array | number[], M: number, K: number, N: number): { C: Float64Array; flops: number };
export function fullMatmulBigInt(A: bigint[] | BigInt64Array, B: bigint[] | BigInt64Array, M: number, K: number, N: number): bigint[];
export function incrementalUpdateCellABigInt(A: bigint[], B: bigint[], C: bigint[], M: number, K: number, N: number, r: number, k: number, newValue: bigint | number): { affectedCells: number; reusedCells: number; deltaFlops: number; fullFlops: number };
export function freivaldsVerifyF64(A: Float64Array, B: Float64Array, C: Float64Array, M: number, K: number, N: number, options?: { rounds?: number; tolerance?: number; seed?: number }): { ok: boolean; rounds: number; maxResidual: number; tolerance: number; verificationFlops: number };
export function seededMatrixF64(rows: number, cols: number, seed?: number): Float64Array;

export class TernaryDeltaMatmul {
  readonly M: number;
  readonly K: number;
  readonly N: number;
  A: Float64Array;
  B: Float64Array;
  C: Float64Array;
  ternaryGrid: Int8Array;
  constructor(opts: { M: number; K: number; N: number; A: Float64Array | number[]; B: Float64Array | number[]; breakevenRatio?: number; driftTolerance?: number; verifyRounds?: number });
  getTernaryCounts(): { reuse: number; deltaUpdate: number; trustFallback: number; totalCells: number };
  updateCellA(r: number, k: number, newValue: number): Record<string, unknown>;
  updateCellB(k: number, c: number, newValue: number): Record<string, unknown>;
  applyBatchUpdates(editsA?: Array<{ r: number; k: number; value: number }>, editsB?: Array<{ k: number; c: number; value: number }>): Record<string, unknown>;
  corruptCacheCellForTest(r: number, c: number, delta?: number): void;
  verifyWithTrustGate(opts?: { autoHeal?: boolean; seed?: number }): Record<string, unknown>;
  outputSha256Hex(): Promise<string>;
  sealReceipt(lastOpSummary?: Record<string, unknown>, options?: { issuedAt?: string; keyPair?: CryptoKeyPair }): Promise<Record<string, unknown>>;
  static verifyReceipt(receipt: Record<string, unknown>): Promise<{ ok: boolean; signatureValid?: boolean; error?: string }>;
}
