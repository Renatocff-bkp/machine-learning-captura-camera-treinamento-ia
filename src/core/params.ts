// ParamStore: todos os parâmetros do modelo vivem em UM Float32Array plano.
// Cada parâmetro é uma "view" (subarray) desse buffer. Isso permite:
//  - salvar e carregar o modelo como um único bloco de bytes;
//  - aplicar o otimizador (AdamW) num laço só, sobre o buffer inteiro.
// Herdado do mini-transformer do D4, sem o modo de contagem e sem os workers.

import { Rng } from "./rng";
import { Tensor, type Shape } from "./tensor";

export type Init = { kind: "normal"; std: number } | { kind: "zeros" };

export interface ParamEntry {
  name: string;
  tensor: Tensor;
  offset: number;
  decay: boolean; // aplica weight decay (só matrizes de peso)
}

export class ParamStore {
  readonly data: Float32Array;
  readonly grad: Float32Array;
  readonly entries: ParamEntry[] = [];
  private offset = 0;
  private readonly rng: Rng | null;

  /**
   * @param size total de parâmetros (o buffer é alocado de uma vez)
   * @param seed se informado, escreve a inicialização aleatória; sem semente,
   *             os pesos ficam zerados à espera de um `data.set(...)`.
   */
  constructor(size: number, seed?: number) {
    this.data = new Float32Array(size);
    this.grad = new Float32Array(size);
    this.rng = seed === undefined ? null : new Rng(seed);
  }

  get size(): number {
    return this.offset;
  }

  alloc(name: string, shape: Shape, init: Init, decay = false): Tensor {
    const n = shape.reduce((a, b) => a * b, 1);
    if (this.offset + n > this.data.length) throw new Error("ParamStore: buffer pequeno demais");
    const d = this.data.subarray(this.offset, this.offset + n);
    const g = this.grad.subarray(this.offset, this.offset + n);
    if (this.rng && init.kind === "normal") for (let i = 0; i < n; i++) d[i] = this.rng.normal() * init.std;
    const t = new Tensor(d, shape, true, g);
    t.name = name;
    this.entries.push({ name, tensor: t, offset: this.offset, decay });
    this.offset += n;
    return t;
  }

  zeroGrad(): void {
    this.grad.fill(0);
  }
}
