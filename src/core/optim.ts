// AdamW + clipping de gradiente, sobre os buffers planos do ParamStore.
// Herdado do D4 sem alterações de lógica.

import type { ParamStore } from "./params";

export class AdamW {
  private readonly m: Float32Array;
  private readonly v: Float32Array;
  private readonly decayMask: Uint8Array;
  private t = 0;

  constructor(
    private readonly params: Float32Array,
    store: ParamStore,
    private readonly opts = { beta1: 0.9, beta2: 0.98, eps: 1e-8, weightDecay: 0.01 },
  ) {
    this.m = new Float32Array(params.length);
    this.v = new Float32Array(params.length);
    this.decayMask = new Uint8Array(params.length);
    for (const e of store.entries) if (e.decay) this.decayMask.fill(1, e.offset, e.offset + e.tensor.size);
  }

  step(grad: Float32Array, lr: number): void {
    const { beta1, beta2, eps, weightDecay } = this.opts;
    this.t++;
    const bc1 = 1 - beta1 ** this.t, bc2 = 1 - beta2 ** this.t;
    const p = this.params, m = this.m, v = this.v;
    for (let i = 0; i < p.length; i++) {
      const g = grad[i]!;
      m[i] = beta1 * m[i]! + (1 - beta1) * g;
      v[i] = beta2 * v[i]! + (1 - beta2) * g * g;
      let upd = m[i]! / bc1 / (Math.sqrt(v[i]! / bc2) + eps);
      if (this.decayMask[i]) upd += weightDecay * p[i]!;
      p[i]! -= lr * upd;
    }
  }
}

/** Escala o gradiente para que sua norma L2 não passe de maxNorm. Retorna a norma original. */
export function clipGradNorm(grad: Float32Array, maxNorm: number): number {
  let s = 0;
  for (let i = 0; i < grad.length; i++) s += grad[i]! * grad[i]!;
  const norm = Math.sqrt(s);
  if (norm > maxNorm) {
    const k = maxNorm / norm;
    for (let i = 0; i < grad.length; i++) grad[i]! *= k;
  }
  return norm;
}
