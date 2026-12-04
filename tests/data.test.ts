import { describe, expect, test } from "bun:test";
import { CLASSES } from "../src/core/classes";
import { parseModel } from "../src/core/model";
import { inkLength } from "../src/core/preprocess";
import { Rng } from "../src/core/rng";
import { buildCurveSet, buildTrainSet, DATASET, fingerprint, sample } from "../src/data/dataset";
import { sampleSeed, SPLIT_BASE, SPLIT_CAPACITY, type Split } from "../src/data/seeds";
import { generateShape, truncate } from "../src/data/shapes";
import { accuracy, accuracyByFraction, confusionMatrix, perClass, predictAll } from "../src/train/metrics";
import { DEFAULT_TRAIN, train } from "../src/train/trainer";

describe("sementes e splits", () => {
  test("as faixas de treino, validação, teste e estresse não se sobrepõem", () => {
    const splits = Object.keys(SPLIT_BASE) as Split[];
    const ranges = splits.map((s) => [SPLIT_BASE[s], SPLIT_BASE[s] + SPLIT_CAPACITY - 1] as const);
    for (let a = 0; a < ranges.length; a++)
      for (let b = a + 1; b < ranges.length; b++) {
        const [a0, a1] = ranges[a]!, [b0, b1] = ranges[b]!;
        expect(a1 < b0 || b1 < a0).toBe(true);
      }
  });

  test("os tamanhos usados cabem nas faixas e índices fora da faixa são recusados", () => {
    for (const n of [DATASET.trainSamples, DATASET.valShapes, DATASET.testShapes, DATASET.stressShapes])
      expect(n).toBeLessThanOrEqual(SPLIT_CAPACITY);
    expect(() => sampleSeed("train", SPLIT_CAPACITY)).toThrow();
    expect(() => sampleSeed("test", -1)).toThrow();
  });

  test("nenhuma semente de teste aparece no treino (conjuntos reais)", () => {
    const train = new Set(Array.from({ length: DATASET.trainSamples }, (_, i) => sampleSeed("train", i)));
    const val = Array.from({ length: DATASET.valShapes }, (_, i) => sampleSeed("val", i));
    const test = Array.from({ length: DATASET.testShapes }, (_, i) => sampleSeed("test", i));
    expect(val.some((s) => train.has(s))).toBe(false);
    expect(test.some((s) => train.has(s))).toBe(false);
    expect(test.some((s) => val.includes(s))).toBe(false);
  });
});

describe("gerador de traços", () => {
  test("é determinístico: mesma semente, mesmo desenho", () => {
    expect(sample("test", 42).drawing).toEqual(sample("test", 42).drawing);
    expect(sample("test", 42).drawing).not.toEqual(sample("test", 45).drawing);
  });

  test("as classes se alternam e os conjuntos ficam balanceados", () => {
    expect([0, 1, 2, 3].map((i) => sample("train", i).cls)).toEqual([...CLASSES, CLASSES[0]]);
    const set = buildCurveSet("val", 30);
    const counts = [0, 0, 0];
    set.y.forEach((y) => counts[y]!++);
    expect(counts).toEqual([80, 80, 80]);
  });

  test("todas as classes geram desenhos válidos dentro da lousa", () => {
    const rng = new Rng(1);
    for (const cls of CLASSES)
      for (let k = 0; k < 50; k++) {
        const d = generateShape(cls, rng);
        expect(d.length).toBeGreaterThanOrEqual(1);
        for (const s of d) for (const p of s) {
          expect(Number.isFinite(p.x) && Number.isFinite(p.y)).toBe(true);
          expect(p.x).toBeGreaterThan(-80);
          expect(p.x).toBeLessThan(720);
        }
      }
  });

  test("truncate corta pela fração do comprimento da tinta", () => {
    const d = sample("train", 7).drawing;
    const total = inkLength(d);
    for (const f of [0.3, 0.5, 0.8]) expect(inkLength(truncate(d, f)) / total).toBeCloseTo(f, 2);
    expect(truncate(d, 1)).toEqual(d);
  });

  test("traços parciais aparecem no treino e somem com --no-partial", () => {
    const withPartial = buildTrainSet(300);
    const fullOnly = buildTrainSet(300, { partial: false });
    const partialShare = withPartial.fraction.filter((f) => f < 1).length / 300;
    expect(partialShare).toBeGreaterThan(0.55);
    expect(partialShare).toBeLessThan(0.85);
    expect(Math.min(...withPartial.fraction)).toBeGreaterThanOrEqual(DATASET.trainMinFraction);
    expect(fullOnly.fraction.every((f) => f === 1)).toBe(true);
  });

  test("validação e teste trazem cada forma nas 8 frações", () => {
    const set = buildCurveSet("test", 6);
    expect(set.n).toBe(6 * DATASET.curveFractions.length);
    expect(Array.from(set.fraction.slice(0, 8))).toEqual(DATASET.curveFractions.map((f) => Math.fround(f)));
  });

  test("a impressão digital do dataset é reproduzível", () => {
    expect(fingerprint(buildTrainSet(200))).toBe(fingerprint(buildTrainSet(200)));
    expect(fingerprint(buildCurveSet("val", 20))).not.toBe(fingerprint(buildCurveSet("test", 20)));
  });
});

describe("métricas", () => {
  const set = { n: 4, x: new Float32Array(0), y: Uint8Array.of(0, 1, 2, 2), fraction: Float32Array.of(1, 1, 0.5, 1) };
  const pred = { pred: Uint8Array.of(0, 2, 2, 1), pTrue: new Float32Array(4) };

  test("acurácia, matriz de confusão e precisão/recall", () => {
    expect(accuracy(set, pred)).toBe(0.5);
    expect(accuracy(set, pred, 1)).toBeCloseTo(1 / 3);
    const m = confusionMatrix(set, pred);
    expect(m).toEqual([[1, 0, 0], [0, 0, 1], [0, 1, 1]]);
    const r = perClass(m);
    expect(r[0]).toEqual({ precision: 1, recall: 1, f1: 1, support: 1 });
    expect(r[2]!.precision).toBe(0.5);
    expect(r[2]!.recall).toBe(0.5);
  });

  test("acurácia por fração separa as frações", () => {
    expect(accuracyByFraction(set, pred)).toEqual([
      { fraction: 0.5, accuracy: 1, n: 1 },
      { fraction: 1, accuracy: 1 / 3, n: 3 },
    ]);
  });
});

describe("treino", () => {
  test("é reproduzível: mesma semente, mesmos pesos e mesmo histórico", () => {
    const data = { train: buildTrainSet(240), val: buildCurveSet("val", 15) };
    const cfg = { ...DEFAULT_TRAIN, hidden: [16], epochs: 2 };
    const a = train(cfg, data), b = train(cfg, data);
    expect(a.model.store.data).toEqual(b.model.store.data);
    expect(a.history.map((h) => h.trainLoss)).toEqual(b.history.map((h) => h.trainLoss));
  });

  test("aprende: a loss cai e a acurácia supera o acaso", () => {
    const data = { train: buildTrainSet(1500), val: buildCurveSet("val", 60) };
    const r = train({ ...DEFAULT_TRAIN, hidden: [32], epochs: 3 }, data);
    expect(r.history.at(-1)!.trainLoss).toBeLessThan(r.history[0]!.trainLoss);
    expect(r.history[r.bestEpoch - 1]!.valAccFull).toBeGreaterThan(0.8);
  });

  test("devolve os pesos da melhor época pela validação", () => {
    const data = { train: buildTrainSet(600), val: buildCurveSet("val", 30) };
    const r = train({ ...DEFAULT_TRAIN, hidden: [16], epochs: 3, patience: 10 }, data);
    expect(accuracy(data.val, predictAll(r.model, data.val))).toBeCloseTo(r.history[r.bestEpoch - 1]!.valAcc, 6);
  });
});

describe("modelo versionado", () => {
  test("models/shape-mlp.json carrega e acerta ≥ 97% dos desenhos completos de teste", async () => {
    const { model, file } = parseModel(await Bun.file("models/shape-mlp.json").text());
    expect(file.classes).toEqual([...CLASSES]);
    const set = buildCurveSet("test", 300);
    expect(accuracy(set, predictAll(model, set), 1)).toBeGreaterThanOrEqual(0.97);
  });
});
