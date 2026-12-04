// O classificador: um MLP (perceptron multicamadas) escrito do zero.
//
//   784 pixels ──► Dense ──► ReLU ──► Dense ──► ReLU ──► Dense ──► 3 logits ──► softmax
//
// Dois caminhos de cálculo, com os mesmos pesos:
//   forward(x)   diferenciável, em lote, usado no treino (autograd do D4);
//   predict(px)  só inferência, sem grafo, usado na lousa e na avaliação.
// Um teste garante que os dois dão o mesmo resultado.

import { NUM_CLASSES } from "./classes";
import { linear, relu, softmax } from "./ops";
import { ParamStore } from "./params";
import { INPUT_SIZE, PREPROCESS } from "./preprocess";
import type { Tensor } from "./tensor";

export interface ModelConfig {
  /** Neurônios de cada camada oculta, na ordem. */
  hidden: number[];
}

export const DEFAULT_CONFIG: ModelConfig = { hidden: [128, 64] };

interface Layer {
  W: Tensor; // [saída, entrada], uma linha por neurônio
  b: Tensor; // [saída]
}

export class ShapeMLP {
  readonly store: ParamStore;
  readonly layers: Layer[] = [];

  constructor(readonly config: ModelConfig, seed?: number) {
    const sizes = [INPUT_SIZE, ...config.hidden, NUM_CLASSES];
    this.store = new ParamStore(countParams(config), seed);
    for (let l = 0; l + 1 < sizes.length; l++) {
      const fanIn = sizes[l]!, fanOut = sizes[l + 1]!;
      // Inicialização de He: desvio sqrt(2 / entradas), adequada para ReLU.
      this.layers.push({
        W: this.store.alloc(`l${l}.W`, [fanOut, fanIn], { kind: "normal", std: Math.sqrt(2 / fanIn) }, true),
        b: this.store.alloc(`l${l}.b`, [fanOut], { kind: "zeros" }),
      });
    }
  }

  get paramCount(): number {
    return this.store.size;
  }

  /** Logits [B, 3] para um lote x [B, 784]. */
  forward(x: Tensor): Tensor {
    let h = x;
    this.layers.forEach((layer, l) => {
      h = linear(h, layer.W, layer.b);
      if (l < this.layers.length - 1) h = relu(h);
    });
    return h;
  }

  /** Logits de uma única imagem, sem autograd. */
  logits(pixels: Float32Array): Float32Array {
    let h: Float32Array = pixels;
    this.layers.forEach((layer, l) => {
      const [outN, inN] = layer.W.shape as [number, number];
      const w = layer.W.data, b = layer.b.data;
      const next = new Float32Array(outN);
      for (let j = 0; j < outN; j++) {
        let s = b[j]!;
        const o = j * inN;
        for (let i = 0; i < inN; i++) s += w[o + i]! * h[i]!;
        next[j] = l < this.layers.length - 1 && s < 0 ? 0 : s;
      }
      h = next;
    });
    return h;
  }

  /** Probabilidades das 3 classes (somam 1). */
  predict(pixels: Float32Array): Float32Array {
    return softmax(this.logits(pixels));
  }
}

export function countParams(config: ModelConfig): number {
  const sizes = [INPUT_SIZE, ...config.hidden, NUM_CLASSES];
  let n = 0;
  for (let l = 0; l + 1 < sizes.length; l++) n += sizes[l]! * sizes[l + 1]! + sizes[l + 1]!;
  return n;
}

// ---------------------------------------------------------------------------
// Arquivo do modelo (models/shape-mlp.json)
//
// Os pesos vão em base64 (Float32 little-endian) com uma soma de verificação,
// e junto ficam a arquitetura, a configuração do pré-processamento e os metadados
// do treino. A configuração do pré-processamento é conferida na carga: um
// modelo treinado com outra grade ou outro raio de traço é recusado.

export const MODEL_FORMAT = "shape-mlp/1";

export interface ModelFile {
  format: typeof MODEL_FORMAT;
  classes: readonly string[];
  config: ModelConfig;
  preprocess: typeof PREPROCESS;
  params: number;
  checksum: string;
  training: Record<string, unknown>;
  weights: string;
}

export function serializeModel(model: ShapeMLP, training: Record<string, unknown>, classes: readonly string[]): string {
  const bytes = new Uint8Array(model.store.data.buffer, model.store.data.byteOffset, model.store.data.byteLength);
  const file: ModelFile = {
    format: MODEL_FORMAT,
    classes,
    config: model.config,
    preprocess: PREPROCESS,
    params: model.paramCount,
    checksum: fnv1a(bytes),
    training,
    weights: toBase64(bytes),
  };
  return JSON.stringify(file, null, 2);
}

export function parseModel(text: string): { model: ShapeMLP; file: ModelFile } {
  const file = JSON.parse(text) as ModelFile;
  if (file.format !== MODEL_FORMAT) throw new Error(`Formato de modelo desconhecido: ${file.format}`);
  for (const key of Object.keys(PREPROCESS) as (keyof typeof PREPROCESS)[])
    if (file.preprocess?.[key] !== PREPROCESS[key])
      throw new Error(`Modelo treinado com outro pré-processamento (${key} = ${file.preprocess?.[key]})`);
  const bytes = fromBase64(file.weights);
  if (fnv1a(bytes) !== file.checksum) throw new Error("Pesos corrompidos: a soma de verificação não confere");
  const model = new ShapeMLP(file.config);
  if (bytes.byteLength !== model.store.data.byteLength) throw new Error("Tamanho dos pesos não bate com a arquitetura");
  model.store.data.set(new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4));
  return { model, file };
}

/** FNV-1a de 32 bits, em hexadecimal. Detecta arquivo truncado ou editado. */
export function fnv1a(bytes: Uint8Array): string {
  let h = 0x811c9dc5;
  for (let i = 0; i < bytes.length; i++) h = Math.imul(h ^ bytes[i]!, 0x01000193);
  return (h >>> 0).toString(16).padStart(8, "0");
}

function toBase64(bytes: Uint8Array): string {
  let bin = "";
  for (let i = 0; i < bytes.length; i += 0x8000) bin += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
  return btoa(bin);
}

function fromBase64(text: string): Uint8Array {
  const bin = atob(text);
  const bytes = new Uint8Array(new ArrayBuffer(bin.length));
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return bytes;
}
