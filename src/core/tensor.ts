// Tensor com diferenciação automática (reverse-mode autograd).
//
// Cada operação cria um novo Tensor que guarda seus "pais" e uma função de
// backward. `loss.backward()` percorre o grafo em ordem topológica reversa
// acumulando gradientes (regra da cadeia). Herdado do D4 sem alterações.

export type Shape = number[];

export class Tensor {
  readonly data: Float32Array;
  grad: Float32Array | null;
  readonly shape: Shape;
  readonly requiresGrad: boolean;
  parents: Tensor[] = [];
  backwardFn: (() => void) | null = null;
  name?: string;

  constructor(data: Float32Array, shape: Shape, requiresGrad = false, grad: Float32Array | null = null) {
    const size = shape.reduce((a, b) => a * b, 1);
    if (size !== data.length) throw new Error(`Tensor: shape [${shape}] não bate com ${data.length} elementos`);
    this.data = data;
    this.shape = shape;
    this.requiresGrad = requiresGrad;
    this.grad = grad;
  }

  get size(): number {
    return this.data.length;
  }

  /** Valor escalar (para tensores de 1 elemento, como a loss). */
  item(): number {
    return this.data[0]!;
  }

  static zeros(shape: Shape, requiresGrad = false): Tensor {
    return new Tensor(new Float32Array(shape.reduce((a, b) => a * b, 1)), shape, requiresGrad);
  }

  static from(values: number[], shape: Shape, requiresGrad = false): Tensor {
    return new Tensor(Float32Array.from(values), shape, requiresGrad);
  }

  /** Garante que o buffer de gradiente existe e o retorna. */
  ensureGrad(): Float32Array {
    if (!this.grad) this.grad = new Float32Array(this.data.length);
    return this.grad;
  }

  zeroGrad(): void {
    this.grad?.fill(0);
  }

  /** Backpropagation a partir deste tensor escalar. */
  backward(): void {
    if (this.size !== 1) throw new Error("backward() só pode ser chamado em um escalar");
    const order: Tensor[] = [];
    const seen = new Set<Tensor>();
    // DFS iterativa para ordem topológica.
    const stack: [Tensor, boolean][] = [[this, false]];
    while (stack.length) {
      const [t, done] = stack.pop()!;
      if (done) {
        order.push(t);
        continue;
      }
      if (seen.has(t)) continue;
      seen.add(t);
      stack.push([t, true]);
      for (const p of t.parents) if (!seen.has(p) && p.requiresGrad) stack.push([p, false]);
    }
    this.ensureGrad()[0] = 1;
    for (let i = order.length - 1; i >= 0; i--) order[i]!.backwardFn?.();
  }
}

/**
 * Cria o tensor resultado de uma operação, ligando-o ao grafo se algum pai
 * exigir gradiente. `backward` recebe o gradiente do resultado.
 */
export function makeResult(
  data: Float32Array,
  shape: Shape,
  parents: Tensor[],
  backward: (grad: Float32Array) => void,
): Tensor {
  const requires = parents.some((p) => p.requiresGrad);
  const out = new Tensor(data, shape, requires);
  if (requires) {
    out.parents = parents;
    out.backwardFn = () => {
      if (out.grad) backward(out.grad);
    };
  }
  return out;
}
