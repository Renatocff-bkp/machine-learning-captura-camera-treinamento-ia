// Lousa: guarda o desenho como lista de traços (vetorial) e o desenha no canvas.
//
// O estado vetorial é a fonte da verdade. O canvas é só a visualização; o
// classificador recebe os traços e passa pelo mesmo `preprocess` do treino.

import type { Drawing, Point, Stroke } from "../core/preprocess";

/** Distância mínima entre pontos seguidos (px). Evita pontos repetidos com a mão parada. */
const MIN_STEP = 1.5;

export class BoardState {
  readonly strokes: Drawing = [];
  private current: Stroke | null = null;
  /** Muda a cada alteração; o classificador só roda de novo quando ele muda. */
  version = 0;

  get drawing(): boolean {
    return this.current !== null;
  }

  get isEmpty(): boolean {
    return this.strokes.length === 0;
  }

  begin(p: Point): void {
    this.current = [{ ...p }];
    this.strokes.push(this.current);
    this.version++;
  }

  extend(p: Point): void {
    if (!this.current) return this.begin(p);
    const last = this.current[this.current.length - 1]!;
    if (Math.hypot(p.x - last.x, p.y - last.y) < MIN_STEP) return;
    this.current.push({ ...p });
    this.version++;
  }

  end(): void {
    this.current = null;
  }

  undo(): void {
    this.current = null;
    if (this.strokes.pop()) this.version++;
  }

  clear(): void {
    this.current = null;
    if (this.strokes.length) {
      this.strokes.length = 0;
      this.version++;
    }
  }
}

export interface Cursor {
  x: number;
  y: number;
  active: boolean;
}

export function renderBoard(ctx: CanvasRenderingContext2D, state: BoardState, cursor: Cursor | null): void {
  const { width, height } = ctx.canvas;
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, width, height);

  ctx.strokeStyle = "#111827";
  ctx.fillStyle = "#111827";
  ctx.lineWidth = 7;
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  for (const s of state.strokes) {
    if (s.length === 1) {
      ctx.beginPath();
      ctx.arc(s[0]!.x, s[0]!.y, 3.5, 0, 2 * Math.PI);
      ctx.fill();
      continue;
    }
    ctx.beginPath();
    s.forEach((p, i) => (i ? ctx.lineTo(p.x, p.y) : ctx.moveTo(p.x, p.y)));
    ctx.stroke();
  }

  if (cursor) {
    ctx.beginPath();
    ctx.arc(cursor.x, cursor.y, cursor.active ? 9 : 12, 0, 2 * Math.PI);
    ctx.lineWidth = 3;
    ctx.strokeStyle = cursor.active ? "#16a34a" : "#9ca3af";
    ctx.stroke();
  }
}
