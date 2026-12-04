// bun run ablation -- [opções]
//
// Experimento que mede o efeito das principais decisões de projeto, treinando
// cada variante do zero com o mesmo dataset e avaliando no mesmo teste:
//
//   A. padrão: MLP 784→128→64→3 treinado com traços parciais
//   B. sem traços parciais: o mesmo MLP, treinado só com desenhos completos
//   C. sem camada oculta: regressão logística 784→3, com traços parciais
//   D. outras sementes do padrão, para ver a variação entre treinos
//
// Salva reports/ablation_<data>.{md,svg}.

import { mkdirSync } from "node:fs";
import { serializeModel } from "../core/model";
import { CLASSES } from "../core/classes";
import { buildCurveSet, buildTrainSet, DATASET, type TensorSet } from "../data/dataset";
import { evaluate, type Evaluation } from "../train/evaluate";
import { DEFAULT_TRAIN, train, type TrainConfig } from "../train/trainer";
import { num, parseArgs } from "./args";
import { lineChart } from "./svg";
import { bold, dim, green, pct, table, timestamp } from "./ui";

const { flags } = parseArgs();
if (flags.help) {
  console.log(`Uso: bun run ablation -- [opções]

  --seeds A,B,C   sementes extras do padrão (variante D)  (padrão 2,3)
  --epochs N      máximo de épocas por variante           (padrão ${DEFAULT_TRAIN.epochs})`);
  process.exit(0);
}

const extraSeeds = typeof flags.seeds === "string" ? flags.seeds.split(",").map(Number) : [2, 3];
const epochs = num(flags, "epochs") ?? DEFAULT_TRAIN.epochs;

interface Variant {
  name: string;
  partial: boolean;
  cfg: TrainConfig;
}
const variants: Variant[] = [
  { name: "A. Padrão (MLP + traços parciais)", partial: true, cfg: { ...DEFAULT_TRAIN, epochs } },
  { name: "B. Sem traços parciais no treino", partial: false, cfg: { ...DEFAULT_TRAIN, epochs } },
  { name: "C. Sem camada oculta (logística)", partial: true, cfg: { ...DEFAULT_TRAIN, epochs, hidden: [] } },
  ...extraSeeds.map((seed) => ({ name: `D. Padrão, semente ${seed}`, partial: true, cfg: { ...DEFAULT_TRAIN, epochs, seed } })),
];

console.log(bold("Hand Drawing Shape Guesser · ablação"));
const trainSets: Record<string, TensorSet> = {
  partial: buildTrainSet(DATASET.trainSamples, { partial: true }),
  full: buildTrainSet(DATASET.trainSamples, { partial: false }),
};
const val = buildCurveSet("val", DATASET.valShapes);
const test = buildCurveSet("test", DATASET.testShapes);
const stress = buildCurveSet("stress", DATASET.stressShapes);

const results: { v: Variant; ev: Evaluation; epochs: number; best: number; params: number; checksum: string; seconds: number }[] = [];
for (const v of variants) {
  const t0 = performance.now();
  process.stdout.write(`${v.name} … `);
  const r = train(v.cfg, { train: trainSets[v.partial ? "partial" : "full"]!, val });
  const ev = evaluate(r.model, { test, stress });
  const checksum = (JSON.parse(serializeModel(r.model, {}, CLASSES)) as { checksum: string }).checksum;
  const seconds = (performance.now() - t0) / 1000;
  results.push({ v, ev, epochs: r.history.length, best: r.bestEpoch, params: r.model.paramCount, checksum, seconds });
  console.log(`${green(pct(ev.scores.test!.accuracyComplete))} no teste completo · ${pct(ev.curveTest[0]!.accuracy)} com 30% · ${dim(`${seconds.toFixed(0)} s`)}`);
}

const at = (ev: Evaluation, f: number) => pct(ev.curveTest.find((c) => Math.abs(c.fraction - f) < 1e-6)!.accuracy);
const summary = table(
  ["Variante", "Parâmetros", "Épocas (melhor)", "Teste 100%", "Teste 30%", "Teste 50%", "Teste 70%", "Teste 30–100%", "Estresse 100%", "Checksum"],
  results.map(({ v, ev, epochs, best, params, checksum }) => [
    v.name,
    params,
    `${epochs} (${best})`,
    pct(ev.scores.test!.accuracyComplete),
    at(ev, 0.3),
    at(ev, 0.5),
    at(ev, 0.7),
    pct(ev.scores.test!.accuracyAll),
    pct(ev.scores.stress!.accuracyComplete),
    checksum,
  ]),
);
console.log(`\n${summary}\n`);

const colors = ["#2563eb", "#dc2626", "#7c3aed", "#16a34a", "#0891b2"];
const svg = lineChart(
  [
    ...results.slice(0, 3).map((r, i) => ({ name: r.v.name, color: colors[i]!, points: r.ev.curveTest.map((c) => [c.fraction * 100, c.accuracy * 100] as [number, number]) })),
    { name: "Acaso (33,3%)", color: "#9ca3af", dashed: true, points: [[30, 100 / 3], [100, 100 / 3]] },
  ],
  {
    title: "Ablação: acurácia de teste por % do desenho",
    xLabel: "% do traço já desenhado",
    yLabel: "Acurácia (%)",
    xTicks: DATASET.curveFractions.map((f) => Math.round(f * 100)),
    yMin: 0,
    yMax: 100,
    yTicks: [0, 20, 40, 60, 80, 100],
    format: { x: (v) => `${v}%`, y: (v) => `${v}%` },
  },
);

mkdirSync("reports", { recursive: true });
const base = `reports/ablation_${timestamp()}`;
await Bun.write(`${base}.svg`, svg);
await Bun.write(
  `${base}.md`,
  `# Ablação\n\nData: ${new Date().toISOString()} · Bun ${Bun.version} · mesmo dataset e mesmo teste para todas as variantes.\n\n${summary}\n\n![curvas](${base.split("/").pop()}.svg)\n`,
);
console.log(dim(`Relatórios: ${base}.md e .svg`));
