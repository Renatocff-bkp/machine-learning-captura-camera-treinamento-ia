// Pré-processamento: transforma o desenho vetorial (lista de traços) na
// imagem 28×28 que a rede recebe.
//
// Este é o ÚNICO caminho de pré-processamento do projeto. O gerador de dataset
// (treino, validação e teste) e a lousa do navegador chamam a mesma função,
// então a rede vê na inferência exatamente o mesmo tipo de imagem do treino.
//
// Passos:
//   1. caixa envolvente (bounding box) de todos os pontos;
//   2. escala para o maior lado caber em BOX px, mantendo a proporção;
//   3. centraliza a caixa no meio da grade;
//   4. rasteriza cada segmento como uma "cápsula" de raio fixo, com
//      antisserrilhado (intensidade cai linearmente na borda);
//   5. intensidades em [0, 1] (0 = fundo branco, 1 = tinta).
//
// Trabalhar sobre os pontos, e não sobre os pixels da tela, torna o resultado
// independente da resolução da lousa e da espessura do pincel na tela.

export interface Point {
  x: number;
  y: number;
}
export type Stroke = Point[];
export type Drawing = Stroke[];

export const PREPROCESS = {
  /** Lado da grade de entrada (28 × 28 = 784 entradas). */
  size: 28,
  /** Lado máximo ocupado pelo desenho; o resto é margem. */
  box: 22,
  /** Raio do traço rasterizado, em pixels da grade. */
  radius: 0.9,
} as const;

export const INPUT_SIZE = PREPROCESS.size * PREPROCESS.size;

/** Comprimento total da tinta, nas unidades originais (px da lousa). */
export function inkLength(drawing: Drawing): number {
  let len = 0;
  for (const s of drawing) for (let i = 1; i < s.length; i++) len += Math.hypot(s[i]!.x - s[i - 1]!.x, s[i]!.y - s[i - 1]!.y);
  return len;
}

/** Rasteriza o desenho na grade 28×28. Desenho vazio devolve só zeros. */
export function preprocess(drawing: Drawing, out = new Float32Array(INPUT_SIZE)): Float32Array {
  const { size, box, radius } = PREPROCESS;
  out.fill(0);

  let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
  for (const s of drawing)
    for (const p of s) {
      if (p.x < minX) minX = p.x;
      if (p.x > maxX) maxX = p.x;
      if (p.y < minY) minY = p.y;
      if (p.y > maxY) maxY = p.y;
    }
  if (minX === Infinity) return out;

  const extent = Math.max(maxX - minX, maxY - minY);
  const scale = extent > 1e-9 ? box / extent : 0;
  const cx = (minX + maxX) / 2, cy = (minY + maxY) / 2;
  const half = size / 2;
  const tx = (x: number) => (x - cx) * scale + half;
  const ty = (y: number) => (y - cy) * scale + half;

  for (const s of drawing) {
    if (s.length === 1) drawSegment(out, tx(s[0]!.x), ty(s[0]!.y), tx(s[0]!.x), ty(s[0]!.y), radius, size);
    for (let i = 1; i < s.length; i++)
      drawSegment(out, tx(s[i - 1]!.x), ty(s[i - 1]!.y), tx(s[i]!.x), ty(s[i]!.y), radius, size);
  }
  return out;
}

/**
 * Pinta a cápsula em torno do segmento (ax,ay)-(bx,by). O centro do pixel
 * (i, j) fica em (i + 0,5, j + 0,5). Combina com o que já existe pelo máximo,
 * para que cruzamentos não "estourem" acima de 1.
 */
function drawSegment(img: Float32Array, ax: number, ay: number, bx: number, by: number, r: number, size: number): void {
  const reach = r + 1;
  const x0 = Math.max(0, Math.floor(Math.min(ax, bx) - reach));
  const x1 = Math.min(size - 1, Math.ceil(Math.max(ax, bx) + reach));
  const y0 = Math.max(0, Math.floor(Math.min(ay, by) - reach));
  const y1 = Math.min(size - 1, Math.ceil(Math.max(ay, by) + reach));
  const dx = bx - ax, dy = by - ay;
  const len2 = dx * dx + dy * dy;
  for (let j = y0; j <= y1; j++) {
    const py = j + 0.5;
    for (let i = x0; i <= x1; i++) {
      const px = i + 0.5;
      let t = len2 > 0 ? ((px - ax) * dx + (py - ay) * dy) / len2 : 0;
      t = t < 0 ? 0 : t > 1 ? 1 : t;
      const d = Math.hypot(px - (ax + t * dx), py - (ay + t * dy));
      const v = r + 0.5 - d;
      if (v <= 0) continue;
      const k = j * size + i;
      const val = v > 1 ? 1 : v;
      if (val > img[k]!) img[k] = val;
    }
  }
}
