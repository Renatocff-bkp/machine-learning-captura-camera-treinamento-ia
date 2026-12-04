import { describe, expect, test } from "bun:test";
import { BoardState } from "../src/app/board";
import { Challenge, settledFraction } from "../src/app/challenge";
import { GUESS, Guesser } from "../src/app/guesser";
import { HAND, PinchDetector, PointSmoother, pinchPoint, pinchRatio, toBoard, type Landmark } from "../src/app/pinch";
import { ShapeMLP } from "../src/core/model";

/** Mão sintética: punho em (0.5, 0.8), base do médio em (0.5, 0.6), polegar e indicador a `gap` de distância. */
function hand(gap: number): Landmark[] {
  const lm: Landmark[] = Array.from({ length: 21 }, () => ({ x: 0.5, y: 0.5 }));
  lm[HAND.wrist] = { x: 0.5, y: 0.8 };
  lm[HAND.middleMcp] = { x: 0.5, y: 0.6 };
  lm[HAND.thumbTip] = { x: 0.4, y: 0.4 };
  lm[HAND.indexTip] = { x: 0.4 + gap, y: 0.4 };
  return lm;
}

describe("pinça", () => {
  test("a razão é normalizada pelo tamanho da mão", () => {
    expect(pinchRatio(hand(0.1))).toBeCloseTo(0.5);
    const far = hand(0.1).map((p) => ({ x: 0.5 + (p.x - 0.5) / 2, y: 0.5 + (p.y - 0.5) / 2 })); // mão mais longe
    expect(pinchRatio(far)).toBeCloseTo(0.5);
  });

  test("o ponto de desenho fica entre polegar e indicador", () => {
    expect(pinchPoint(hand(0.2))).toEqual({ x: 0.5, y: 0.4 });
  });

  test("histerese: liga abaixo de `on` (após confirmação) e só solta acima de on + gap", () => {
    const p = new PinchDetector(0.3, 0.15, 2);
    expect(p.update(0.2)).toBe(false); // 1º quadro abaixo: ainda confirmando
    expect(p.update(0.2)).toBe(true);
    expect(p.update(0.4)).toBe(true); // entre os limiares: continua
    expect(p.update(0.46)).toBe(false);
    expect(p.update(0.35)).toBe(false); // entre os limiares: continua solta
  });

  test("um quadro isolado abaixo do limiar não liga a pinça", () => {
    const p = new PinchDetector(0.3, 0.15, 2);
    expect([0.2, 0.5, 0.2, 0.5].map((r) => p.update(r))).toEqual([false, false, false, false]);
  });

  test("suavização exponencial aproxima o ponto aos poucos", () => {
    const s = new PointSmoother(0.5);
    expect(s.update({ x: 0, y: 0 })).toEqual({ x: 0, y: 0 });
    expect(s.update({ x: 10, y: 0 })).toEqual({ x: 5, y: 0 });
    expect(s.update({ x: 10, y: 0 })).toEqual({ x: 7.5, y: 0 });
    s.reset();
    expect(s.update({ x: 10, y: 10 })).toEqual({ x: 10, y: 10 });
  });

  test("mapeamento para a lousa espelha e amplia a região central", () => {
    expect(toBoard({ x: 0.12, y: 0.12 }, 640, 480, 0.12)).toEqual({ x: 640, y: 0 });
    expect(toBoard({ x: 0.5, y: 0.5 }, 640, 480, 0.12)).toEqual({ x: 320, y: 240 });
    expect(toBoard({ x: 1, y: 1 }, 640, 480, 0.12)).toEqual({ x: 0, y: 480 });
  });
});

describe("lousa", () => {
  test("traços, desfazer e limpar", () => {
    const b = new BoardState();
    b.begin({ x: 0, y: 0 });
    b.extend({ x: 10, y: 0 });
    b.extend({ x: 10.5, y: 0 }); // perto demais: ignorado
    b.end();
    b.begin({ x: 0, y: 5 });
    b.extend({ x: 0, y: 20 });
    b.end();
    expect(b.strokes.map((s) => s.length)).toEqual([2, 2]);
    b.undo();
    expect(b.strokes.length).toBe(1);
    const v = b.version;
    b.clear();
    expect(b.isEmpty).toBe(true);
    expect(b.version).toBeGreaterThan(v);
  });
});

describe("palpite em tempo real", () => {
  const guesser = () => new Guesser(new ShapeMLP({ hidden: [8] }, 1), 100);

  test("throttle: só roda de novo com desenho novo e após o intervalo", () => {
    const g = guesser();
    expect(g.due(1, 0)).toBe(true);
    g.run([], 1, 0);
    expect(g.due(1, 500)).toBe(false); // nada mudou
    expect(g.due(2, 50)).toBe(false); // mudou, mas cedo demais
    expect(g.due(2, 50, true)).toBe(true); // fim de traço força
    expect(g.due(2, 120)).toBe(true);
  });

  test("sem palpite enquanto há pouca tinta; depois, probabilidades que somam 1", () => {
    const g = guesser();
    expect(g.run([[{ x: 0, y: 0 }, { x: GUESS.minInk / 2, y: 0 }]], 1, 0)).toBeNull();
    const r = g.run([[{ x: 0, y: 0 }, { x: 100, y: 0 }, { x: 100, y: 100 }]], 2, 200)!;
    expect(r.probs.reduce((a, b) => a + b, 0)).toBeCloseTo(1, 5);
    expect(r.confidence).toBe(Math.max(...r.probs));
  });
});

describe("desafio", () => {
  test("calcula a partir de que % do traço o palpite ficou certo", () => {
    const h = [
      { ink: 50, best: "quadrado" as const },
      { ink: 100, best: "triangulo" as const },
      { ink: 150, best: "quadrado" as const },
      { ink: 200, best: "quadrado" as const },
    ];
    expect(settledFraction(h, "quadrado")).toBe(0.75);
    expect(settledFraction(h, "circulo")).toBeNull();
  });

  test("placar e sorteio sem repetir a forma anterior", () => {
    const c = new Challenge(() => 0);
    const first = c.next();
    expect(c.next()).not.toBe(first);
    c.record({ ink: 100, best: c.target! });
    expect(c.check()!.correct).toBe(true);
    c.next();
    expect(c.check()!.correct).toBe(false); // nada desenhado
    expect(c.score).toEqual({ hits: 1, total: 2, meanSettled: 1 });
  });
});
