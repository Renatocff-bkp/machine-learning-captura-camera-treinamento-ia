// Montagem dos conjuntos de dados a partir do gerador.
//
// Treino: cada amostra é uma forma cortada numa fração aleatória do traço
// (30% das amostras completas, o resto entre 20% e 100%). Assim a rede aprende
// a dar palpites com o desenho pela metade, que é o que a lousa mostra
// enquanto a pessoa desenha.
//
// Validação e teste: cada forma aparece em 8 versões, cortada em 30%, 40%, …,
// 100% do traço. Isso permite medir a acurácia por fração completada usando
// exatamente as mesmas formas em todas as frações.
//
// Estresse: igual ao teste, mas com o gerador GENERATOR_STRESS (variação fora
// da faixa do treino). Não participa do treino nem da seleção do modelo.

import { CLASSES, type ShapeClass } from "../core/classes";
import { fnv1a } from "../core/model";
import { INPUT_SIZE, preprocess, type Drawing } from "../core/preprocess";
import { Rng } from "../core/rng";
import { mixSeed, sampleClass, sampleSeed, type Split } from "./seeds";
import { GENERATOR, GENERATOR_STRESS, generateShape, truncate } from "./shapes";

export const DATASET = {
  trainSamples: 60_000,
  valShapes: 1_200,
  testShapes: 3_000,
  stressShapes: 1_500,
  trainFullShare: 0.3,
  trainMinFraction: 0.2,
  curveFractions: [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
} as const;

export interface Sample {
  cls: ShapeClass;
  label: number;
  /** Desenho completo; cortar com `truncate` para obter o parcial. */
  drawing: Drawing;
  rng: Rng;
}

/** A forma `index` do conjunto `split`. Sempre a mesma para o mesmo par. */
export function sample(split: Split, index: number): Sample {
  const rng = new Rng(mixSeed(sampleSeed(split, index)));
  const cls = sampleClass(index);
  const generator = split === "stress" ? GENERATOR_STRESS : GENERATOR;
  return { cls, label: CLASSES.indexOf(cls), drawing: generateShape(cls, rng, generator), rng };
}

/** Matriz de entradas pronta para a rede. */
export interface TensorSet {
  n: number;
  x: Float32Array; // [n, 784]
  y: Uint8Array; // classe de cada linha
  fraction: Float32Array; // fração do traço presente em cada linha
}

function allocSet(n: number): TensorSet {
  return { n, x: new Float32Array(n * INPUT_SIZE), y: new Uint8Array(n), fraction: new Float32Array(n) };
}

export function buildTrainSet(count: number = DATASET.trainSamples, opts: { partial?: boolean } = {}): TensorSet {
  const partial = opts.partial ?? true;
  const set = allocSet(count);
  for (let i = 0; i < count; i++) {
    const s = sample("train", i);
    const f = !partial || s.rng.chance(DATASET.trainFullShare) ? 1 : s.rng.range(DATASET.trainMinFraction, 1);
    preprocess(truncate(s.drawing, f), set.x.subarray(i * INPUT_SIZE, (i + 1) * INPUT_SIZE));
    set.y[i] = s.label;
    set.fraction[i] = f;
  }
  return set;
}

/** Conjunto de validação ou teste: `shapes` formas × 8 frações. */
export function buildCurveSet(split: Exclude<Split, "train">, shapes: number): TensorSet {
  const fr = DATASET.curveFractions;
  const set = allocSet(shapes * fr.length);
  let row = 0;
  for (let i = 0; i < shapes; i++) {
    const s = sample(split, i);
    for (const f of fr) {
      preprocess(truncate(s.drawing, f), set.x.subarray(row * INPUT_SIZE, (row + 1) * INPUT_SIZE));
      set.y[row] = s.label;
      set.fraction[row] = f;
      row++;
    }
  }
  return set;
}

/** Impressão digital do conjunto: muda se qualquer pixel ou rótulo mudar. */
export function fingerprint(set: TensorSet): string {
  const px = new Uint8Array(set.x.buffer, set.x.byteOffset, set.x.byteLength);
  return `${fnv1a(px)}-${fnv1a(set.y)}`;
}
