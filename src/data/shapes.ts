// Gerador sintético de traços: imita uma pessoa desenhando círculos, quadrados
// e triângulos com o dedo no ar.
//
// Cada forma nasce como um contorno ideal fechado e passa por uma sequência de
// deformações, todas sorteadas a partir de um Rng (portanto reproduzíveis):
//
//   contorno ideal ─► início do traço e sentido ─► fechamento (sobra ou falta)
//     ─► transformação afim (rotação, escala, proporção, inclinação, posição)
//     ─► tremor de baixa frequência ─► ruído por ponto
//     ─► reamostragem com velocidade variável ─► quebra opcional em 2 traços
//
// O traço parcial ("a pessoa ainda está desenhando") é obtido depois, cortando
// o desenho completo numa fração do comprimento: `truncate(drawing, f)`.

import type { ShapeClass } from "../core/classes";
import type { Drawing, Point, Stroke } from "../core/preprocess";
import { Rng } from "../core/rng";

type Range = readonly [number, number];

export interface GeneratorConfig {
  board: { width: number; height: number };
  size: Range; // diâmetro aproximado, em px da lousa
  circleAspect: Range; // largura / altura
  squareAspect: Range;
  squareRotationDeg: number; // quadrados giram em ±N graus; círculos e triângulos, em qualquer ângulo
  squareCornerRadius: Range; // fração da aresta gasta no arredondamento
  triangleCornerRadius: Range;
  triangleMinAngleDeg: number; // evita triângulos "achatados"
  shear: number; // inclinação máxima
  closure: Range; // fração do perímetro: negativo deixa uma abertura, positivo passa do ponto inicial
  wobble: Range; // amplitude do tremor, fração do tamanho
  jitter: Range; // ruído por ponto, fração do tamanho
  points: Range; // pontos capturados no traço completo
  splitChance: number; // chance de o desenho virar 2 traços (pinça que "solta" no meio)
}

/** Faixas usadas em treino, validação e teste. Documentadas em docs/DATASET.md. */
export const GENERATOR: GeneratorConfig = {
  board: { width: 640, height: 480 },
  size: [70, 260],
  circleAspect: [0.75, 1.33],
  squareAspect: [0.7, 1.4],
  squareRotationDeg: 35,
  squareCornerRadius: [0, 0.35],
  triangleCornerRadius: [0, 0.18],
  triangleMinAngleDeg: 25,
  shear: 0.12,
  closure: [-0.07, 0.09],
  wobble: [0, 0.035],
  jitter: [0, 0.008],
  points: [28, 110],
  splitChance: 0.12,
};

/**
 * Variação mais agressiva, FORA da faixa de treino: mede a robustez a traços
 * mais tremidos, mais abertos e mais girados do que a rede já viu. Usada só
 * no conjunto de estresse da avaliação.
 */
export const GENERATOR_STRESS: GeneratorConfig = {
  ...GENERATOR,
  circleAspect: [0.6, 1.66],
  squareAspect: [0.6, 1.66],
  squareRotationDeg: 45,
  shear: 0.2,
  closure: [-0.15, 0.15],
  wobble: [0.03, 0.06],
  jitter: [0.006, 0.015],
  points: [16, 110],
  splitChance: 0.3,
};

/** Desenho completo de uma forma da classe `cls`. */
export function generateShape(cls: ShapeClass, rng: Rng, G: GeneratorConfig = GENERATOR): Drawing {
  let outline =
    cls === "circulo" ? circleOutline() : cls === "quadrado" ? squareOutline(rng, G) : triangleOutline(rng, G);

  // Começa num ponto qualquer do contorno e escolhe o sentido do traço.
  outline = rotateStart(outline, rng.next());
  if (rng.chance(0.5)) outline = [outline[0]!, ...outline.slice(1).reverse()];

  // Fechamento imperfeito: corta antes de chegar ao início ou passa dele.
  const path = closePath(outline, rng.range(G.closure[0], G.closure[1]));

  // Transformação afim. O contorno ideal cabe em [-1, 1].
  const aspectRange = cls === "circulo" ? G.circleAspect : cls === "quadrado" ? G.squareAspect : ([1, 1] as const);
  const aspect = Math.exp(rng.range(Math.log(aspectRange[0]), Math.log(aspectRange[1])));
  const rot =
    cls === "quadrado" ? deg(rng.range(-G.squareRotationDeg, G.squareRotationDeg)) : rng.range(0, 2 * Math.PI);
  const radius = rng.range(G.size[0], G.size[1]) / 2;
  const shear = rng.range(-G.shear, G.shear);
  const sx = radius * Math.sqrt(aspect), sy = radius / Math.sqrt(aspect);
  const cx = rng.range(radius + 10, G.board.width - radius - 10);
  const cy = rng.range(Math.min(radius + 10, G.board.height / 2), Math.max(G.board.height - radius - 10, G.board.height / 2));
  const cos = Math.cos(rot), sin = Math.sin(rot);

  // Tremor: soma de senoides ao longo do traço, em x e em y.
  const wobbleAmp = rng.range(G.wobble[0], G.wobble[1]) * radius * 2;
  const waves = Array.from({ length: 3 }, (_, k) => ({
    fx: rng.range(1, 2) * (k + 1), fy: rng.range(1, 2) * (k + 1),
    px: rng.range(0, 2 * Math.PI), py: rng.range(0, 2 * Math.PI),
    a: wobbleAmp / (k + 1) ** 1.5,
  }));
  const jitter = rng.range(G.jitter[0], G.jitter[1]) * radius * 2;

  const total = path.length - 1;
  const shaped: Point[] = path.map((p, i) => {
    const u = i / total;
    let x = p.x * sx + p.y * shear * sx;
    let y = p.y * sy;
    [x, y] = [x * cos - y * sin, x * sin + y * cos];
    for (const w of waves) {
      x += w.a * Math.sin(2 * Math.PI * w.fx * u + w.px);
      y += w.a * Math.sin(2 * Math.PI * w.fy * u + w.py);
    }
    return { x: cx + x, y: cy + y };
  });

  // Reamostra com velocidade variável (a mão acelera e freia) e aplica o ruído.
  const n = rng.int(G.points[0], G.points[1]);
  const speedPhase = rng.range(0, 2 * Math.PI), speedAmp = rng.range(0, 0.6);
  const stroke = resample(shaped, n, (u) => 1 + speedAmp * Math.sin(2 * Math.PI * 2 * u + speedPhase)).map((p) => ({
    x: p.x + rng.normal() * jitter,
    y: p.y + rng.normal() * jitter,
  }));

  // De vez em quando a pinça "solta" por um instante: dois traços com uma falha.
  if (rng.chance(G.splitChance) && stroke.length > 12) {
    const cut = rng.int(Math.floor(stroke.length * 0.25), Math.floor(stroke.length * 0.75));
    const gap = rng.int(1, 3);
    return [stroke.slice(0, cut), stroke.slice(cut + gap)];
  }
  return [stroke];
}

/**
 * Primeira fração `f` (0..1] do desenho, medida pelo comprimento da tinta e
 * respeitando a ordem dos traços. f = 1 devolve o desenho inteiro.
 */
export function truncate(drawing: Drawing, f: number): Drawing {
  if (f >= 1) return drawing.map((s) => s.slice());
  const lengths = drawing.map(strokeLength);
  let budget = lengths.reduce((a, b) => a + b, 0) * Math.max(0, f);
  const out: Drawing = [];
  for (let k = 0; k < drawing.length; k++) {
    const s = drawing[k]!;
    if (budget >= lengths[k]!) {
      out.push(s.slice());
      budget -= lengths[k]!;
      continue;
    }
    const part: Stroke = [s[0]!];
    for (let i = 1; i < s.length && budget > 0; i++) {
      const a = s[i - 1]!, b = s[i]!;
      const seg = Math.hypot(b.x - a.x, b.y - a.y);
      if (seg <= budget) {
        part.push(b);
        budget -= seg;
      } else {
        const t = budget / seg;
        part.push({ x: a.x + (b.x - a.x) * t, y: a.y + (b.y - a.y) * t });
        budget = 0;
      }
    }
    out.push(part);
    break;
  }
  return out;
}

// ---------------------------------------------------------------------------
// Contornos ideais (fechados, primeiro ponto repetido no fim), em [-1, 1].

const DENSE = 240;

function circleOutline(): Point[] {
  return Array.from({ length: DENSE + 1 }, (_, i) => {
    const a = (2 * Math.PI * i) / DENSE;
    return { x: Math.cos(a), y: Math.sin(a) };
  });
}

function squareOutline(rng: Rng, G: GeneratorConfig): Point[] {
  const corners = [{ x: -1, y: -1 }, { x: 1, y: -1 }, { x: 1, y: 1 }, { x: -1, y: 1 }];
  return roundedPolygon(corners, rng.range(G.squareCornerRadius[0], G.squareCornerRadius[1]));
}

function triangleOutline(rng: Rng, G: GeneratorConfig): Point[] {
  const minAngle = deg(G.triangleMinAngleDeg);
  for (;;) {
    const v = [0, 1, 2].map((k) => {
      const a = -Math.PI / 2 + (2 * Math.PI * k) / 3 + rng.range(-0.45, 0.45);
      const r = rng.range(0.8, 1.15);
      return { x: r * Math.cos(a), y: r * Math.sin(a) };
    });
    if (Math.min(...v.map((_, k) => interiorAngle(v, k))) < minAngle) continue;
    return roundedPolygon(v, rng.range(G.triangleCornerRadius[0], G.triangleCornerRadius[1]));
  }
}

/**
 * Polígono com cantos arredondados por curvas de Bézier quadráticas. `round`
 * é a fração de cada aresta "gasta" na curva (0 = canto vivo).
 */
function roundedPolygon(v: Point[], round: number): Point[] {
  const n = v.length;
  const pts: Point[] = [];
  for (let k = 0; k < n; k++) {
    const prev = v[(k + n - 1) % n]!, cur = v[k]!, next = v[(k + 1) % n]!;
    const a = lerp(cur, prev, round / 2), b = lerp(cur, next, round / 2);
    const steps = round > 0 ? 12 : 1;
    for (let s = 0; s < steps; s++) {
      const t = steps === 1 ? 0 : s / (steps - 1);
      pts.push({
        x: (1 - t) ** 2 * a.x + 2 * (1 - t) * t * cur.x + t ** 2 * b.x,
        y: (1 - t) ** 2 * a.y + 2 * (1 - t) * t * cur.y + t ** 2 * b.y,
      });
    }
  }
  pts.push(pts[0]!);
  return resample(pts, DENSE + 1, () => 1);
}

// ---------------------------------------------------------------------------
// Utilidades geométricas

function rotateStart(closed: Point[], u: number): Point[] {
  const ring = closed.slice(0, -1);
  const k = Math.floor(u * ring.length);
  const rotated = [...ring.slice(k), ...ring.slice(0, k)];
  return [...rotated, rotated[0]!];
}

/** Ajusta o fim do contorno fechado: `extra` < 0 corta, > 0 continua a volta. */
function closePath(closed: Point[], extra: number): Point[] {
  const ring = closed.slice(0, -1);
  const n = ring.length;
  const count = Math.max(2, Math.round(n * (1 + extra)) + 1);
  return Array.from({ length: count }, (_, i) => ring[i % n]!);
}

/** Reamostra a polilinha em `n` pontos; `speed(u)` controla o espaçamento. */
function resample(pts: Point[], n: number, speed: (u: number) => number): Point[] {
  const cum = [0];
  for (let i = 1; i < pts.length; i++) cum.push(cum[i - 1]! + Math.hypot(pts[i]!.x - pts[i - 1]!.x, pts[i]!.y - pts[i - 1]!.y));
  const total = cum[cum.length - 1]!;
  if (total === 0) return Array.from({ length: n }, () => ({ ...pts[0]! }));

  // Posições ao longo do traço proporcionais à integral da velocidade.
  const steps: number[] = [0];
  for (let i = 1; i < n; i++) steps.push(steps[i - 1]! + speed((i - 0.5) / (n - 1)));
  const norm = total / steps[n - 1]!;

  const out: Point[] = [];
  let j = 1;
  for (let i = 0; i < n; i++) {
    const target = steps[i]! * norm;
    while (j < cum.length - 1 && cum[j]! < target) j++;
    const seg = cum[j]! - cum[j - 1]!;
    const t = seg > 0 ? Math.min(1, Math.max(0, (target - cum[j - 1]!) / seg)) : 0;
    out.push(lerp(pts[j - 1]!, pts[j]!, t));
  }
  return out;
}

function strokeLength(s: Stroke): number {
  let len = 0;
  for (let i = 1; i < s.length; i++) len += Math.hypot(s[i]!.x - s[i - 1]!.x, s[i]!.y - s[i - 1]!.y);
  return len;
}

function interiorAngle(v: Point[], k: number): number {
  const n = v.length;
  const p = v[(k + n - 1) % n]!, c = v[k]!, q = v[(k + 1) % n]!;
  const a = Math.atan2(p.y - c.y, p.x - c.x), b = Math.atan2(q.y - c.y, q.x - c.x);
  let d = Math.abs(a - b);
  if (d > Math.PI) d = 2 * Math.PI - d;
  return d;
}

function lerp(a: Point, b: Point, t: number): Point {
  return { x: a.x + (b.x - a.x) * t, y: a.y + (b.y - a.y) * t };
}

function deg(d: number): number {
  return (d * Math.PI) / 180;
}
