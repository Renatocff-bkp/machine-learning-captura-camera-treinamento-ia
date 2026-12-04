// Métricas de classificação: acurácia, matriz de confusão, precisão / recall /
// F1 por classe e acurácia por fração do desenho completada.

import { NUM_CLASSES } from "../core/classes";
import type { ShapeMLP } from "../core/model";
import { INPUT_SIZE } from "../core/preprocess";
import type { TensorSet } from "../data/dataset";

export interface Predictions {
  pred: Uint8Array;
  /** Probabilidade atribuída à classe correta (para a loss). */
  pTrue: Float32Array;
}

export function predictAll(model: ShapeMLP, set: TensorSet): Predictions {
  const pred = new Uint8Array(set.n);
  const pTrue = new Float32Array(set.n);
  for (let i = 0; i < set.n; i++) {
    const p = model.predict(set.x.subarray(i * INPUT_SIZE, (i + 1) * INPUT_SIZE));
    let best = 0;
    for (let c = 1; c < NUM_CLASSES; c++) if (p[c]! > p[best]!) best = c;
    pred[i] = best;
    pTrue[i] = p[set.y[i]!]!;
  }
  return { pred, pTrue };
}

/** Linhas a considerar: todas, ou só as de uma fração específica. */
function rows(set: TensorSet, fraction?: number): number[] {
  const out: number[] = [];
  for (let i = 0; i < set.n; i++) if (fraction === undefined || Math.abs(set.fraction[i]! - fraction) < 1e-6) out.push(i);
  return out;
}

export function accuracy(set: TensorSet, p: Predictions, fraction?: number): number {
  const r = rows(set, fraction);
  let hit = 0;
  for (const i of r) if (p.pred[i] === set.y[i]) hit++;
  return r.length ? hit / r.length : NaN;
}

/** Cross-entropy média. */
export function meanLoss(set: TensorSet, p: Predictions, fraction?: number): number {
  const r = rows(set, fraction);
  let s = 0;
  for (const i of r) s -= Math.log(Math.max(p.pTrue[i]!, 1e-12));
  return r.length ? s / r.length : NaN;
}

/** confusion[real][previsto]. */
export function confusionMatrix(set: TensorSet, p: Predictions, fraction?: number): number[][] {
  const m = Array.from({ length: NUM_CLASSES }, () => new Array<number>(NUM_CLASSES).fill(0));
  for (const i of rows(set, fraction)) m[set.y[i]!]![p.pred[i]!]!++;
  return m;
}

export interface ClassReport {
  precision: number;
  recall: number;
  f1: number;
  support: number;
}

export function perClass(confusion: number[][]): ClassReport[] {
  return confusion.map((row, c) => {
    const tp = row[c]!;
    const support = row.reduce((a, b) => a + b, 0);
    const predicted = confusion.reduce((a, r) => a + r[c]!, 0);
    const precision = predicted ? tp / predicted : 0;
    const recall = support ? tp / support : 0;
    const f1 = precision + recall ? (2 * precision * recall) / (precision + recall) : 0;
    return { precision, recall, f1, support };
  });
}

/** Acurácia para cada fração presente no conjunto, em ordem crescente. */
export function accuracyByFraction(set: TensorSet, p: Predictions): { fraction: number; accuracy: number; n: number }[] {
  const fractions = [...new Set(Array.from(set.fraction, (f) => Math.round(f * 1000) / 1000))].sort((a, b) => a - b);
  return fractions.map((fraction) => ({ fraction, accuracy: accuracy(set, p, fraction), n: rows(set, fraction).length }));
}
