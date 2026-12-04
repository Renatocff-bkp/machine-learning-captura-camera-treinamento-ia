import { describe, expect, test } from "bun:test";
import { CLASSES } from "../src/core/classes";
import { countParams, parseModel, serializeModel, ShapeMLP } from "../src/core/model";
import { crossEntropy, softmax } from "../src/core/ops";
import { INPUT_SIZE, PREPROCESS, inkLength, preprocess, type Drawing } from "../src/core/preprocess";
import { Rng } from "../src/core/rng";
import { Tensor } from "../src/core/tensor";

const square = (x: number, y: number, s: number): Drawing => [
  [{ x, y }, { x: x + s, y }, { x: x + s, y: y + s }, { x, y: y + s }, { x, y }],
];

describe("pré-processamento", () => {
  test("gera 28×28 = 784 valores em [0, 1]", () => {
    const px = preprocess(square(100, 100, 200));
    expect(px.length).toBe(INPUT_SIZE);
    expect(INPUT_SIZE).toBe(PREPROCESS.size ** 2);
    expect(Math.min(...px)).toBeGreaterThanOrEqual(0);
    expect(Math.max(...px)).toBeLessThanOrEqual(1);
    expect(px.reduce((a, b) => a + b, 0)).toBeGreaterThan(30);
  });

  test("é invariante a posição e escala do desenho", () => {
    const a = preprocess(square(10, 20, 50));
    const b = preprocess(square(400, 300, 150));
    for (let i = 0; i < INPUT_SIZE; i++) expect(a[i]!).toBeCloseTo(b[i]!, 4);
  });

  test("mantém a proporção: um retângulo largo não vira quadrado", () => {
    const wide: Drawing = [[{ x: 0, y: 0 }, { x: 300, y: 0 }, { x: 300, y: 100 }, { x: 0, y: 100 }, { x: 0, y: 0 }]];
    const px = preprocess(wide);
    const rowsWithInk = new Set<number>();
    for (let i = 0; i < INPUT_SIZE; i++) if (px[i]! > 0) rowsWithInk.add(Math.floor(i / PREPROCESS.size));
    expect(rowsWithInk.size).toBeLessThan(14);
  });

  test("centraliza o desenho na grade", () => {
    const px = preprocess(square(0, 0, 100));
    let cx = 0, cy = 0, total = 0;
    for (let i = 0; i < INPUT_SIZE; i++) {
      cx += (i % 28 + 0.5) * px[i]!;
      cy += (Math.floor(i / 28) + 0.5) * px[i]!;
      total += px[i]!;
    }
    expect(cx / total).toBeCloseTo(14, 0);
    expect(cy / total).toBeCloseTo(14, 0);
  });

  test("desenho vazio vira zeros; ponto isolado não quebra", () => {
    expect(preprocess([]).every((v) => v === 0)).toBe(true);
    const dot = preprocess([[{ x: 5, y: 5 }]]);
    expect(dot.some((v) => v > 0)).toBe(true);
    expect(dot.every(Number.isFinite)).toBe(true);
  });

  test("inkLength soma o comprimento de todos os traços", () => {
    expect(inkLength(square(0, 0, 10))).toBeCloseTo(40);
    expect(inkLength([[{ x: 0, y: 0 }, { x: 3, y: 4 }], [{ x: 0, y: 0 }, { x: 0, y: 1 }]])).toBeCloseTo(6);
  });
});

describe("autograd e modelo", () => {
  test("softmax soma 1 e é estável com logits grandes", () => {
    const p = softmax([1000, 1001, 999]);
    expect(p.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 6);
    expect(p[1]!).toBeGreaterThan(p[0]!);
  });

  test("contagem de parâmetros: 784·128+128 + 128·64+64 + 64·3+3", () => {
    expect(countParams({ hidden: [128, 64] })).toBe(784 * 128 + 128 + 128 * 64 + 64 + 64 * 3 + 3);
    expect(new ShapeMLP({ hidden: [8] }, 1).paramCount).toBe(784 * 8 + 8 + 8 * 3 + 3);
  });

  test("gradiente analítico bate com diferenças finitas", () => {
    const model = new ShapeMLP({ hidden: [6, 5] }, 3);
    const rng = new Rng(9);
    const B = 4;
    const x = new Float32Array(B * INPUT_SIZE).map(() => rng.next());
    const y = [0, 1, 2, 1];
    const lossOf = () => crossEntropy(model.forward(new Tensor(x, [B, INPUT_SIZE])), y, 1 / B).item();

    model.store.zeroGrad();
    crossEntropy(model.forward(new Tensor(x, [B, INPUT_SIZE])), y, 1 / B).backward();
    const analytic = model.store.grad.slice();

    let worst = 0;
    for (const entry of model.store.entries)
      for (let k = 0; k < 6; k++) {
        const i = entry.offset + rng.int(0, entry.tensor.size - 1);
        const orig = model.store.data[i]!;
        const eps = 1e-2;
        model.store.data[i] = orig + eps;
        const lp = lossOf();
        model.store.data[i] = orig - eps;
        const lm = lossOf();
        model.store.data[i] = orig;
        const numeric = (lp - lm) / (2 * eps);
        const rel = Math.abs(analytic[i]! - numeric) / Math.max(1e-2, Math.abs(analytic[i]!) + Math.abs(numeric));
        worst = Math.max(worst, rel);
      }
    expect(worst).toBeLessThan(0.05);
  });

  test("inferência (predict) e treino (forward) dão os mesmos logits", () => {
    const model = new ShapeMLP({ hidden: [16, 8] }, 5);
    const px = preprocess(square(0, 0, 80));
    const fromTrain = model.forward(new Tensor(px.slice(), [1, INPUT_SIZE])).data;
    const fromInfer = model.logits(px);
    for (let c = 0; c < 3; c++) expect(fromInfer[c]!).toBeCloseTo(fromTrain[c]!, 4);
    expect(model.predict(px).reduce((a, b) => a + b, 0)).toBeCloseTo(1, 5);
  });

  test("a mesma semente gera os mesmos pesos iniciais", () => {
    expect(new ShapeMLP({ hidden: [8] }, 7).store.data).toEqual(new ShapeMLP({ hidden: [8] }, 7).store.data);
    expect(new ShapeMLP({ hidden: [8] }, 7).store.data).not.toEqual(new ShapeMLP({ hidden: [8] }, 8).store.data);
  });

  test("salvar e carregar preserva os pesos e detecta corrupção", () => {
    const model = new ShapeMLP({ hidden: [10] }, 2);
    const text = serializeModel(model, { seed: 2 }, CLASSES);
    const { model: loaded, file } = parseModel(text);
    expect(loaded.store.data).toEqual(model.store.data);
    expect(file.training).toEqual({ seed: 2 });

    const broken = JSON.parse(text);
    broken.weights = broken.weights.replace(/^.{8}/, "AAAAAAAA");
    expect(() => parseModel(JSON.stringify(broken))).toThrow("soma de verificação");

    const otherPreprocess = JSON.parse(text);
    otherPreprocess.preprocess.size = 32;
    expect(() => parseModel(JSON.stringify(otherPreprocess))).toThrow("pré-processamento");
  });
});
