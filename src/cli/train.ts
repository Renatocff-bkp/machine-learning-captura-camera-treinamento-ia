// bun run train -- [opções]
//
// Treina o classificador do zero no terminal: gera os conjuntos de treino e
// validação a partir das sementes, roda o backpropagation, registra cada época
// em CSV e salva a melhor época (pela validação) em models/shape-mlp.json.

import { mkdirSync } from "node:fs";
import { dirname } from "node:path";
import { CLASSES } from "../core/classes";
import { serializeModel } from "../core/model";
import { buildCurveSet, buildTrainSet, DATASET, fingerprint } from "../data/dataset";
import { DEFAULT_TRAIN, train, type TrainConfig } from "../train/trainer";
import { num, parseArgs } from "./args";
import { lineChart } from "./svg";
import { bold, cyan, dim, green, pct, timestamp, yellow } from "./ui";

const { flags } = parseArgs();
const D = DEFAULT_TRAIN;
if (flags.help) {
  console.log(`Uso: bun run train -- [opções]

  --seed N        semente da inicialização e do embaralhamento (padrão ${D.seed})
  --hidden A,B    neurônios das camadas ocultas                 (padrão ${D.hidden.join(",")})
  --epochs N      máximo de épocas                              (padrão ${D.epochs})
  --patience N    épocas sem melhora na validação até parar     (padrão ${D.patience})
  --batch N       tamanho do mini-lote                          (padrão ${D.batchSize})
  --lr X          taxa de aprendizado inicial                   (padrão ${D.lr})
  --train N       amostras de treino                            (padrão ${DATASET.trainSamples})
  --val N         formas de validação (× 8 frações)             (padrão ${DATASET.valShapes})
  --no-partial    treina só com desenhos completos (ablação)
  --out arquivo   onde salvar o modelo                          (padrão models/shape-mlp.json)`);
  process.exit(0);
}

const cfg: TrainConfig = {
  ...D,
  seed: num(flags, "seed") ?? D.seed,
  hidden: typeof flags.hidden === "string" ? flags.hidden.split(",").filter(Boolean).map(Number) : D.hidden,
  epochs: num(flags, "epochs") ?? D.epochs,
  patience: num(flags, "patience") ?? D.patience,
  batchSize: num(flags, "batch") ?? D.batchSize,
  lr: num(flags, "lr") ?? D.lr,
};
const partial = !flags["no-partial"];
const out = typeof flags.out === "string" ? flags.out : "models/shape-mlp.json";
const trainSize = num(flags, "train") ?? DATASET.trainSamples;
const valShapes = num(flags, "val") ?? DATASET.valShapes;

console.log(bold("Hand Drawing Shape Guesser · treino"));
console.log(dim(`Arquitetura 784 → ${cfg.hidden.join(" → ")} → 3 · semente ${cfg.seed} · lote ${cfg.batchSize} · lr ${cfg.lr}`));
if (!partial) console.log(yellow("Ablação: treino só com desenhos completos (--no-partial)."));

const t0 = performance.now();
const trainSet = buildTrainSet(trainSize, { partial });
const valSet = buildCurveSet("val", valShapes);
const fingerprints = { train: fingerprint(trainSet), val: fingerprint(valSet) };
console.log(dim(`Dataset: ${trainSet.n} imagens de treino (${fingerprints.train}), ${valSet.n} de validação (${fingerprints.val}) em ${((performance.now() - t0) / 1000).toFixed(1)} s\n`));

mkdirSync("reports", { recursive: true });
const stamp = timestamp();
const csvPath = `reports/train_${stamp}.csv`;
const csv = Bun.file(csvPath).writer();
csv.write("epoch,lr,train_loss,train_acc,val_loss,val_acc,val_acc_full,best,seconds\n");

console.log(dim(" época  lr        loss treino  acc treino  loss val  acc val (30–100%)  acc val (100%)"));
const tTrain = performance.now();
const result = train(cfg, { train: trainSet, val: valSet }, (e) => {
  csv.write(
    `${e.epoch},${e.lr.toExponential(3)},${e.trainLoss.toFixed(5)},${e.trainAcc.toFixed(5)},${e.valLoss.toFixed(5)},${e.valAcc.toFixed(5)},${e.valAccFull.toFixed(5)},${e.best ? 1 : 0},${e.seconds.toFixed(2)}\n`,
  );
  csv.flush();
  const line = `${String(e.epoch).padStart(5)}  ${e.lr.toExponential(2)}  ${e.trainLoss.toFixed(4).padStart(11)}  ${pct(e.trainAcc).padStart(10)}  ${e.valLoss.toFixed(4).padStart(8)}  ${pct(e.valAcc).padStart(17)}  ${pct(e.valAccFull).padStart(14)}  ${dim(`${e.seconds.toFixed(1)} s`)}`;
  console.log(e.best ? `${line} ${green("★ melhor")}` : line);
});
await csv.end();
const seconds = (performance.now() - tTrain) / 1000;

const best = result.history[result.bestEpoch - 1]!;
const training = {
  date: new Date().toISOString(),
  bun: Bun.version,
  seed: cfg.seed,
  hyperparameters: cfg,
  partialStrokes: partial,
  dataset: { trainSamples: trainSet.n, valShapes, valRows: valSet.n, fingerprints },
  epochsRun: result.history.length,
  bestEpoch: result.bestEpoch,
  stoppedEarly: result.stoppedEarly,
  seconds: Math.round(seconds),
  validation: { accuracyAllFractions: best.valAcc, accuracyComplete: best.valAccFull, loss: best.valLoss },
};
mkdirSync(dirname(out), { recursive: true });
await Bun.write(out, serializeModel(result.model, training, CLASSES) + "\n");

console.log();
console.log(
  result.stoppedEarly
    ? yellow(`Early stopping: ${cfg.patience} épocas sem melhora na validação.`)
    : dim(`Fim das ${cfg.epochs} épocas.`),
);
console.log(`Melhor época: ${cyan(String(result.bestEpoch))} · validação ${green(pct(best.valAcc))} (30–100% do traço), ${green(pct(best.valAccFull))} (completo)`);
console.log(`Parâmetros: ${result.model.paramCount.toLocaleString("pt-BR")} · tempo de treino ${seconds.toFixed(0)} s`);
console.log(green(`Modelo salvo em ${out}`));
console.log(dim(`Curva de loss por época: ${csvPath}`));

// Curvas de loss e acurácia por época, em SVG.
const epochs = result.history.map((e) => e.epoch);
const xTicks = epochs.filter((e) => e === 1 || e % 5 === 0);
const maxLoss = Math.max(...result.history.flatMap((e) => [e.trainLoss, e.valLoss]));
await Bun.write(
  csvPath.replace(/\.csv$/, "_loss.svg"),
  lineChart(
    [
      { name: "Loss de treino", color: "#2563eb", points: result.history.map((e) => [e.epoch, e.trainLoss]) },
      { name: "Loss de validação", color: "#d97706", points: result.history.map((e) => [e.epoch, e.valLoss]) },
    ],
    { title: `Loss por época (melhor época: ${result.bestEpoch})`, xLabel: "Época", yLabel: "Cross-entropy", xTicks, yMin: 0, yMax: Math.ceil(maxLoss * 10) / 10, yTicks: [0, 0.25, 0.5, 0.75, 1].map((k) => +(k * Math.ceil(maxLoss * 10) / 10).toFixed(3)) },
  ),
);
await Bun.write(
  csvPath.replace(/\.csv$/, "_acc.svg"),
  lineChart(
    [
      { name: "Treino", color: "#2563eb", points: result.history.map((e) => [e.epoch, e.trainAcc * 100]) },
      { name: "Validação (30–100%)", color: "#d97706", points: result.history.map((e) => [e.epoch, e.valAcc * 100]) },
      { name: "Validação (completo)", color: "#16a34a", points: result.history.map((e) => [e.epoch, e.valAccFull * 100]) },
    ],
    { title: "Acurácia por época", xLabel: "Época", yLabel: "Acurácia (%)", xTicks, yMin: 80, yMax: 100, yTicks: [80, 85, 90, 95, 100], format: { y: (v) => `${v}%` } },
  ),
);
console.log(dim(`Gráficos: ${csvPath.replace(/\.csv$/, "_loss.svg")} e _acc.svg`));
