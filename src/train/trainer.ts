// Laço de treino por backpropagation, com o autograd herdado do D4.
//
// - mini-lotes embaralhados por um Rng com semente (reproduzível);
// - AdamW com taxa de aprendizado em cosseno e clipping de gradiente;
// - ao fim de cada época, mede a validação;
// - guarda os pesos da melhor época pela validação (seleção de checkpoint) e
//   para quando a validação não melhora por `patience` épocas (early stopping).
//
// Critério de seleção: menor loss (cross-entropy) média da validação, somando
// todas as frações do traço (30% a 100%). A loss mede também se as
// probabilidades são confiáveis, e a interface mostra essas probabilidades.
// Selecionar só pela acurácia escolheria épocas finais em que a rede acerta um
// pouco mais, mas fica confiante demais nos erros (ver docs/DESENVOLVIMENTO.md).

import { crossEntropy } from "../core/ops";
import { AdamW, clipGradNorm } from "../core/optim";
import { ShapeMLP, type ModelConfig } from "../core/model";
import { INPUT_SIZE } from "../core/preprocess";
import { Rng } from "../core/rng";
import { Tensor } from "../core/tensor";
import type { TensorSet } from "../data/dataset";
import { accuracy, meanLoss, predictAll } from "./metrics";

export interface TrainConfig {
  seed: number;
  hidden: number[];
  epochs: number;
  batchSize: number;
  lr: number;
  minLr: number;
  weightDecay: number;
  clip: number;
  patience: number;
}

export const DEFAULT_TRAIN: TrainConfig = {
  seed: 1,
  hidden: [128, 64],
  epochs: 20,
  batchSize: 64,
  lr: 2e-3,
  minLr: 1e-4,
  weightDecay: 0.01,
  clip: 5,
  patience: 5,
};

export interface EpochLog {
  epoch: number;
  lr: number;
  trainLoss: number;
  trainAcc: number;
  valLoss: number;
  valAcc: number;
  valAccFull: number;
  best: boolean;
  seconds: number;
}

export interface TrainResult {
  model: ShapeMLP;
  bestEpoch: number;
  history: EpochLog[];
  stoppedEarly: boolean;
}

export function train(
  cfg: TrainConfig,
  data: { train: TensorSet; val: TensorSet },
  onEpoch: (log: EpochLog) => void = () => {},
): TrainResult {
  const config: ModelConfig = { hidden: cfg.hidden };
  const model = new ShapeMLP(config, cfg.seed);
  const opt = new AdamW(model.store.data, model.store, { beta1: 0.9, beta2: 0.999, eps: 1e-8, weightDecay: cfg.weightDecay });
  const rng = new Rng(cfg.seed * 7919 + 13);
  const { train: tr, val } = data;
  const order = Array.from({ length: tr.n }, (_, i) => i);
  const stepsPerEpoch = Math.ceil(tr.n / cfg.batchSize);
  const totalSteps = stepsPerEpoch * cfg.epochs;

  let best = { loss: Infinity, epoch: 0, weights: model.store.data.slice() };
  const history: EpochLog[] = [];
  let step = 0;
  let stoppedEarly = false;

  for (let epoch = 1; epoch <= cfg.epochs; epoch++) {
    const t0 = performance.now();
    rng.shuffle(order);
    let lossSum = 0, hits = 0, lr = cfg.lr;

    for (let start = 0; start < tr.n; start += cfg.batchSize) {
      const idx = order.slice(start, start + cfg.batchSize);
      const B = idx.length;
      const xb = new Float32Array(B * INPUT_SIZE);
      const yb = new Int32Array(B);
      idx.forEach((r, k) => {
        xb.set(tr.x.subarray(r * INPUT_SIZE, (r + 1) * INPUT_SIZE), k * INPUT_SIZE);
        yb[k] = tr.y[r]!;
      });

      const logits = model.forward(new Tensor(xb, [B, INPUT_SIZE]));
      const loss = crossEntropy(logits, yb, 1 / B);
      lossSum += loss.item() * B;
      for (let k = 0; k < B; k++) {
        const o = k * 3, d = logits.data;
        const pred = d[o]! >= d[o + 1]! && d[o]! >= d[o + 2]! ? 0 : d[o + 1]! >= d[o + 2]! ? 1 : 2;
        if (pred === yb[k]) hits++;
      }

      model.store.zeroGrad();
      loss.backward();
      clipGradNorm(model.store.grad, cfg.clip);
      lr = cosineLr(step++, totalSteps, cfg.lr, cfg.minLr);
      opt.step(model.store.grad, lr);
    }

    const pv = predictAll(model, val);
    const valAcc = accuracy(val, pv);
    const valLoss = meanLoss(val, pv);
    const isBest = valLoss < best.loss;
    if (isBest) best = { loss: valLoss, epoch, weights: model.store.data.slice() };

    const log: EpochLog = {
      epoch,
      lr,
      trainLoss: lossSum / tr.n,
      trainAcc: hits / tr.n,
      valLoss,
      valAcc,
      valAccFull: accuracy(val, pv, 1),
      best: isBest,
      seconds: (performance.now() - t0) / 1000,
    };
    history.push(log);
    onEpoch(log);

    if (epoch - best.epoch >= cfg.patience) {
      stoppedEarly = epoch < cfg.epochs;
      break;
    }
  }

  model.store.data.set(best.weights);
  return { model, bestEpoch: best.epoch, history, stoppedEarly };
}

function cosineLr(step: number, total: number, max: number, min: number): number {
  return min + 0.5 * (max - min) * (1 + Math.cos((Math.PI * Math.min(step, total)) / total));
}
