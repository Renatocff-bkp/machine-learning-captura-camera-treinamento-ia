// Modo desafio ("desenhe um triângulo"): teste guiado com placar.
//
// Durante o desenho, cada palpite é registrado junto com a tinta acumulada.
// Ao conferir, além de dizer se o palpite final acertou, o desafio calcula a
// partir de qual % do traço o palpite ficou certo e não mudou mais. É a versão
// "ao vivo" da curva de acurácia por % do desenho medida na avaliação offline.

import { CLASSES, type ShapeClass } from "../core/classes";

export interface GuessRecord {
  ink: number;
  best: ShapeClass;
}

export interface Attempt {
  target: ShapeClass;
  final: ShapeClass | null;
  correct: boolean;
  /** Fração do traço (0..1) a partir da qual o palpite ficou certo até o fim; null se errou. */
  settledAt: number | null;
}

export function settledFraction(history: GuessRecord[], target: ShapeClass): number | null {
  if (!history.length || history[history.length - 1]!.best !== target) return null;
  let k = history.length - 1;
  while (k > 0 && history[k - 1]!.best === target) k--;
  const total = history[history.length - 1]!.ink;
  return total > 0 ? history[k]!.ink / total : 1;
}

export class Challenge {
  target: ShapeClass | null = null;
  readonly attempts: Attempt[] = [];
  private history: GuessRecord[] = [];

  constructor(private readonly random: () => number = Math.random) {}

  /** Sorteia a próxima forma, sem repetir a anterior. */
  next(): ShapeClass {
    const options = CLASSES.filter((c) => c !== this.target);
    this.target = options[Math.floor(this.random() * options.length)]!;
    this.history = [];
    return this.target;
  }

  record(r: GuessRecord): void {
    if (this.target) this.history.push(r);
  }

  /** Limpar a lousa recomeça o histórico da tentativa atual. */
  restart(): void {
    this.history = [];
  }

  check(): Attempt | null {
    if (!this.target) return null;
    const final = this.history.length ? this.history[this.history.length - 1]!.best : null;
    const attempt: Attempt = {
      target: this.target,
      final,
      correct: final === this.target,
      settledAt: settledFraction(this.history, this.target),
    };
    this.attempts.push(attempt);
    return attempt;
  }

  get score(): { hits: number; total: number; meanSettled: number | null } {
    const hits = this.attempts.filter((a) => a.correct);
    const settled = hits.map((a) => a.settledAt!).filter((v) => v !== null);
    return {
      hits: hits.length,
      total: this.attempts.length,
      meanSettled: settled.length ? settled.reduce((a, b) => a + b, 0) / settled.length : null,
    };
  }
}
