// Separação treino / validação / teste, feita por semente.
//
// A amostra i de um conjunto é gerada a partir da semente BASE + i. As faixas
// são disjuntas por construção, então nenhuma forma de teste aparece no treino:
//
//   treino     1 000 000 ≤ semente < 2 000 000
//   validação  2 000 000 ≤ semente < 3 000 000
//   teste      3 000 000 ≤ semente < 4 000 000
//   estresse   4 000 000 ≤ semente < 5 000 000  (teste com variação fora da faixa do treino)
//
// A classe da amostra i é CLASSES[i % 3], o que deixa os conjuntos balanceados.

import { CLASSES, type ShapeClass } from "../core/classes";

export type Split = "train" | "val" | "test" | "stress";

export const SPLIT_BASE: Record<Split, number> = {
  train: 1_000_000,
  val: 2_000_000,
  test: 3_000_000,
  stress: 4_000_000,
};

/** Quantas amostras cabem em cada faixa. */
export const SPLIT_CAPACITY = 1_000_000;

export function sampleSeed(split: Split, index: number): number {
  if (!Number.isInteger(index) || index < 0 || index >= SPLIT_CAPACITY)
    throw new Error(`Índice ${index} fora da faixa do conjunto ${split}`);
  return SPLIT_BASE[split] + index;
}

export function sampleClass(index: number): ShapeClass {
  return CLASSES[index % CLASSES.length]!;
}

/** Espalha os bits da semente antes de usá-la no Rng (sementes vizinhas não ficam parecidas). */
export function mixSeed(seed: number): number {
  let h = Math.imul(seed ^ 0x9e3779b9, 0x85ebca6b);
  h = Math.imul(h ^ (h >>> 13), 0xc2b2ae35);
  return (h ^ (h >>> 16)) >>> 0;
}
