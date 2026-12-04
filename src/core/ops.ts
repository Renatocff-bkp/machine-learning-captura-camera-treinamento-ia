// Operações diferenciáveis sobre Tensor, com loops escritos à mão.
// Matrizes 2D [linhas, colunas] em Float32Array contíguo (row-major).
// Do D4 ficaram só as três operações que um MLP classificador precisa:
// linear, relu e crossEntropy. Atenção, embedding e layerNorm foram retiradas.

import { Tensor, makeResult } from "./tensor";

/** y = x · Wᵀ + b   com x:[T,I], W:[O,I] (uma linha por neurônio), b:[O]. */
export function linear(x: Tensor, W: Tensor, b: Tensor | null): Tensor {
  const T = x.shape[0]!, I = x.shape[1]!, O = W.shape[0]!;
  if (W.shape[1] !== I) throw new Error(`linear: entrada ${I} != pesos ${W.shape[1]}`);
  const xd = x.data, wd = W.data, bd = b?.data;
  const out = new Float32Array(T * O);
  for (let t = 0; t < T; t++) {
    const xo = t * I, oo = t * O;
    for (let j = 0; j < O; j++) {
      const wo = j * I;
      let s0 = 0, s1 = 0, s2 = 0, s3 = 0;
      let i = 0;
      for (; i + 3 < I; i += 4) {
        s0 += xd[xo + i]! * wd[wo + i]!;
        s1 += xd[xo + i + 1]! * wd[wo + i + 1]!;
        s2 += xd[xo + i + 2]! * wd[wo + i + 2]!;
        s3 += xd[xo + i + 3]! * wd[wo + i + 3]!;
      }
      for (; i < I; i++) s0 += xd[xo + i]! * wd[wo + i]!;
      out[oo + j] = s0 + s1 + s2 + s3 + (bd ? bd[j]! : 0);
    }
  }
  return makeResult(out, [T, O], b ? [x, W, b] : [x, W], (g) => {
    const gx = x.requiresGrad ? x.ensureGrad() : null;
    const gw = W.requiresGrad ? W.ensureGrad() : null;
    const gb = b && b.requiresGrad ? b.ensureGrad() : null;
    for (let t = 0; t < T; t++) {
      const xo = t * I, go = t * O;
      for (let j = 0; j < O; j++) {
        const gv = g[go + j]!;
        if (gv === 0) continue;
        const wo = j * I;
        if (gb) gb[j]! += gv;
        if (gx && gw) {
          for (let i = 0; i < I; i++) {
            gx[xo + i]! += gv * wd[wo + i]!;
            gw[wo + i]! += gv * xd[xo + i]!;
          }
        } else if (gx) for (let i = 0; i < I; i++) gx[xo + i]! += gv * wd[wo + i]!;
        else if (gw) for (let i = 0; i < I; i++) gw[wo + i]! += gv * xd[xo + i]!;
      }
    }
  });
}

/** ReLU(x) = max(0, x). */
export function relu(x: Tensor): Tensor {
  const out = new Float32Array(x.size);
  for (let i = 0; i < out.length; i++) {
    const v = x.data[i]!;
    out[i] = v > 0 ? v : 0;
  }
  return makeResult(out, x.shape, [x], (g) => {
    const gx = x.ensureGrad();
    for (let i = 0; i < g.length; i++) if (x.data[i]! > 0) gx[i]! += g[i]!;
  });
}

/**
 * Cross-entropy com softmax embutido. targets[t] = -1 ignora a linha.
 * Retorna `scale * Σ -log p(alvo)` como escalar.
 */
export function crossEntropy(logits: Tensor, targets: ArrayLike<number>, scale = 1): Tensor {
  const T = logits.shape[0]!, V = logits.shape[1]!;
  const probs = new Float32Array(T * V);
  const ld = logits.data;
  let loss = 0;
  for (let t = 0; t < T; t++) {
    const y = targets[t]!;
    if (y < 0) continue;
    const o = t * V;
    let max = -Infinity;
    for (let v = 0; v < V; v++) if (ld[o + v]! > max) max = ld[o + v]!;
    let sum = 0;
    for (let v = 0; v < V; v++) {
      const e = Math.exp(ld[o + v]! - max);
      probs[o + v] = e;
      sum += e;
    }
    const inv = 1 / sum;
    for (let v = 0; v < V; v++) probs[o + v]! *= inv;
    loss -= Math.log(Math.max(probs[o + y]!, 1e-12));
  }
  return makeResult(Float32Array.of(loss * scale), [1], [logits], (g) => {
    const gl = logits.ensureGrad();
    const k = g[0]! * scale;
    for (let t = 0; t < T; t++) {
      const y = targets[t]!;
      if (y < 0) continue;
      const o = t * V;
      for (let v = 0; v < V; v++) gl[o + v]! += k * probs[o + v]!;
      gl[o + y]! -= k;
    }
  });
}

/** Softmax de um vetor de logits (inferência; não entra no grafo). */
export function softmax(logits: ArrayLike<number>): Float32Array {
  let max = -Infinity;
  for (let i = 0; i < logits.length; i++) if (logits[i]! > max) max = logits[i]!;
  const out = new Float32Array(logits.length);
  let sum = 0;
  for (let i = 0; i < logits.length; i++) sum += out[i] = Math.exp(logits[i]! - max);
  for (let i = 0; i < out.length; i++) out[i]! /= sum;
  return out;
}
