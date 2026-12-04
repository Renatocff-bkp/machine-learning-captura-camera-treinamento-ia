// Avaliação completa de um modelo, compartilhada por `bun run evaluate` e
// `bun run ablation`. Não escreve nada em disco: só calcula.

import { NUM_CLASSES } from "../core/classes";
import type { ShapeMLP } from "../core/model";
import { INPUT_SIZE } from "../core/preprocess";
import type { TensorSet } from "../data/dataset";
import {
  accuracy,
  accuracyByFraction,
  confusionMatrix,
  meanLoss,
  perClass,
  predictAll,
  type ClassReport,
  type Predictions,
} from "./metrics";

export interface SplitScore {
  accuracyAll: number; // média de todas as frações presentes
  accuracyComplete: number; // só desenhos 100% completos
  loss: number;
}

export interface CurvePoint {
  fraction: number;
  accuracy: number;
  n: number;
}

export interface Evaluation {
  scores: Partial<Record<"train" | "val" | "test" | "stress", SplitScore>>;
  confusionComplete: number[][];
  confusionAll: number[][];
  perClassComplete: ClassReport[];
  curveTest: CurvePoint[];
  curveStress: CurvePoint[] | null;
  /** Primeira fração a partir da qual a acurácia de teste fica ≥ o limiar. */
  earliest: Record<string, number | null>;
}

function score(set: TensorSet, p: Predictions): SplitScore {
  return { accuracyAll: accuracy(set, p), accuracyComplete: accuracy(set, p, 1), loss: meanLoss(set, p) };
}

export function evaluate(
  model: ShapeMLP,
  sets: { test: TensorSet; train?: TensorSet; val?: TensorSet; stress?: TensorSet },
): Evaluation {
  const scores: Evaluation["scores"] = {};
  if (sets.train) scores.train = score(sets.train, predictAll(model, sets.train));
  if (sets.val) scores.val = score(sets.val, predictAll(model, sets.val));
  const pt = predictAll(model, sets.test);
  scores.test = score(sets.test, pt);
  let curveStress: CurvePoint[] | null = null;
  if (sets.stress) {
    const ps = predictAll(model, sets.stress);
    scores.stress = score(sets.stress, ps);
    curveStress = accuracyByFraction(sets.stress, ps);
  }

  const curveTest = accuracyByFraction(sets.test, pt);
  const earliestAt = (threshold: number) => {
    for (let i = 0; i < curveTest.length; i++) if (curveTest.slice(i).every((c) => c.accuracy >= threshold)) return curveTest[i]!.fraction;
    return null;
  };
  const confusionComplete = confusionMatrix(sets.test, pt, 1);
  return {
    scores,
    confusionComplete,
    confusionAll: confusionMatrix(sets.test, pt),
    perClassComplete: perClass(confusionComplete),
    curveTest,
    curveStress,
    earliest: { "90%": earliestAt(0.9), "95%": earliestAt(0.95), "99%": earliestAt(0.99) },
  };
}

/**
 * Baseline sem rede neural: "imagem média" de cada classe no treino, e cada
 * imagem de teste recebe a classe da média mais próxima (distância euclidiana).
 */
export function nearestCentroid(train: TensorSet): (pixels: Float32Array) => number {
  const means = Array.from({ length: NUM_CLASSES }, () => new Float64Array(INPUT_SIZE));
  const counts = new Array<number>(NUM_CLASSES).fill(0);
  for (let i = 0; i < train.n; i++) {
    const c = train.y[i]!, m = means[c]!;
    counts[c]!++;
    for (let k = 0; k < INPUT_SIZE; k++) m[k]! += train.x[i * INPUT_SIZE + k]!;
  }
  means.forEach((m, c) => m.forEach((_, k) => (m[k]! /= counts[c]!)));
  return (px) => {
    let best = 0, bestD = Infinity;
    means.forEach((m, c) => {
      let d = 0;
      for (let k = 0; k < INPUT_SIZE; k++) d += (px[k]! - m[k]!) ** 2;
      if (d < bestD) [best, bestD] = [c, d];
    });
    return best;
  };
}

/** Acurácia por fração de um classificador qualquer (usado pelo baseline). */
export function curveOf(set: TensorSet, classify: (px: Float32Array) => number): CurvePoint[] {
  const pred = new Uint8Array(set.n);
  for (let i = 0; i < set.n; i++) pred[i] = classify(set.x.subarray(i * INPUT_SIZE, (i + 1) * INPUT_SIZE));
  return accuracyByFraction(set, { pred, pTrue: new Float32Array(set.n) });
}
