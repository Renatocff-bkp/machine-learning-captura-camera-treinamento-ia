// Gesto de pinça: polegar e indicador encostados = "caneta encostada na lousa".
//
// Tudo aqui é lógica pura (sem DOM e sem MediaPipe), para poder ser testado.
//
//   razão da pinça = distância(ponta do polegar, ponta do indicador)
//                    ─────────────────────────────────────────────────
//                    distância(punho, base do dedo médio)
//
// Dividir pelo tamanho da mão torna o gesto independente da distância até a
// câmera. A histerese (limiar para ligar menor que o para desligar) e a
// confirmação por quadros seguidos evitam que o traço "pisque" quando os dedos
// ficam perto do limiar.

import type { Point } from "../core/preprocess";

export interface Landmark {
  x: number; // 0..1, da esquerda para a direita da imagem da câmera
  y: number; // 0..1, de cima para baixo
  z?: number;
}

/** Índices dos pontos da mão no modelo do MediaPipe Hands (21 pontos). */
export const HAND = { wrist: 0, thumbTip: 4, indexTip: 8, middleMcp: 9 } as const;

export const PINCH_DEFAULTS = {
  on: 0.3, // abaixo disso, a pinça liga
  gap: 0.15, // a pinça só desliga acima de on + gap
  confirmFrames: 2, // quadros seguidos abaixo do limiar para ligar
  smoothing: 0.5, // peso do ponto novo na média móvel exponencial (0..1)
  margin: 0.12, // borda da imagem da câmera ignorada no mapeamento para a lousa
};

export function pinchRatio(lm: Landmark[]): number {
  const d = (a: Landmark, b: Landmark) => Math.hypot(a.x - b.x, a.y - b.y);
  const hand = d(lm[HAND.wrist]!, lm[HAND.middleMcp]!);
  return hand > 1e-6 ? d(lm[HAND.thumbTip]!, lm[HAND.indexTip]!) / hand : Infinity;
}

/** Ponto de desenho: meio do caminho entre as pontas do polegar e do indicador. */
export function pinchPoint(lm: Landmark[]): Landmark {
  const a = lm[HAND.thumbTip]!, b = lm[HAND.indexTip]!;
  return { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 };
}

export class PinchDetector {
  active = false;
  private below = 0;

  constructor(public on = PINCH_DEFAULTS.on, public gap = PINCH_DEFAULTS.gap, readonly confirmFrames = PINCH_DEFAULTS.confirmFrames) {}

  /** Atualiza com a razão do quadro atual e devolve se a pinça está ativa. */
  update(ratio: number): boolean {
    if (this.active) {
      if (ratio > this.on + this.gap) {
        this.active = false;
        this.below = 0;
      }
    } else {
      this.below = ratio < this.on ? this.below + 1 : 0;
      if (this.below >= this.confirmFrames) this.active = true;
    }
    return this.active;
  }

  reset(): void {
    this.active = false;
    this.below = 0;
  }
}

/** Média móvel exponencial do ponto: tira o tremido da detecção. */
export class PointSmoother {
  private last: Point | null = null;

  constructor(public alpha = PINCH_DEFAULTS.smoothing) {}

  update(p: Point): Point {
    this.last = this.last
      ? { x: this.last.x + this.alpha * (p.x - this.last.x), y: this.last.y + this.alpha * (p.y - this.last.y) }
      : { ...p };
    return this.last;
  }

  reset(): void {
    this.last = null;
  }
}

/**
 * Converte o ponto da câmera para pixels da lousa: espelha na horizontal (a
 * imagem funciona como um espelho para quem desenha) e amplia a região central,
 * já que a mão raramente alcança a borda da imagem.
 */
export function toBoard(p: Landmark, width: number, height: number, margin = PINCH_DEFAULTS.margin): Point {
  const clamp = (v: number) => Math.min(1, Math.max(0, v));
  const u = clamp((1 - p.x - margin) / (1 - 2 * margin));
  const v = clamp((p.y - margin) / (1 - 2 * margin));
  return { x: u * width, y: v * height };
}
