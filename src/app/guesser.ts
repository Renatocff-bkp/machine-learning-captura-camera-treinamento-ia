// Palpite em tempo real: roda o classificador sobre o desenho parcial, no
// máximo a cada `intervalMs`, e só quando o desenho mudou.

import { CLASSES, type ShapeClass } from "../core/classes";
import type { ShapeMLP } from "../core/model";
import { INPUT_SIZE, inkLength, preprocess, type Drawing } from "../core/preprocess";

export const GUESS = {
  intervalMs: 100,
  /** Abaixo desse comprimento de tinta (px da lousa) não há palpite: é só um rabisco inicial. */
  minInk: 40,
  /** Abaixo dessa probabilidade, a interface mostra o palpite como incerto. */
  confident: 0.6,
};

export interface Guess {
  probs: Float32Array;
  best: ShapeClass;
  confidence: number;
  pixels: Float32Array;
  ink: number;
  ms: number;
}

export class Guesser {
  private lastRun = -Infinity;
  private lastVersion = -1;
  private readonly pixels = new Float32Array(INPUT_SIZE);

  constructor(private readonly model: ShapeMLP, readonly intervalMs = GUESS.intervalMs) {}

  /** Throttle: há desenho novo e já passou o intervalo (ou `force`). */
  due(version: number, now: number, force = false): boolean {
    if (version === this.lastVersion) return false;
    return force || now - this.lastRun >= this.intervalMs;
  }

  /** Classifica o desenho. Devolve null se ainda não há tinta suficiente. */
  run(drawing: Drawing, version: number, now: number): Guess | null {
    this.lastRun = now;
    this.lastVersion = version;
    const ink = inkLength(drawing);
    if (ink < GUESS.minInk) return null;
    const t0 = performance.now();
    preprocess(drawing, this.pixels);
    const probs = this.model.predict(this.pixels);
    let b = 0;
    for (let c = 1; c < probs.length; c++) if (probs[c]! > probs[b]!) b = c;
    return { probs, best: CLASSES[b]!, confidence: probs[b]!, pixels: this.pixels, ink, ms: performance.now() - t0 };
  }
}
