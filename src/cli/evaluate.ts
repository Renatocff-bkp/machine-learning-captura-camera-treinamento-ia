// bun run evaluate -- [opções]
//
// Avalia o modelo salvo no conjunto de TESTE (sementes nunca usadas no treino
// nem na seleção do modelo) e também mostra treino, validação e estresse:
//   - acurácia em cada conjunto (desenho completo e média das frações);
//   - matriz de confusão e precisão / recall / F1 por classe;
//   - acurácia por % do desenho completado, contra o acaso (33,3%) e contra
//     um baseline sem rede neural (centroide mais próximo).
// Salva reports/evaluate_<data>.{md,json,csv,svg}.

import { mkdirSync } from "node:fs";
import { CLASSES, LABELS } from "../core/classes";
import { parseModel } from "../core/model";
import { buildCurveSet, buildTrainSet, DATASET } from "../data/dataset";
import { curveOf, evaluate, nearestCentroid } from "../train/evaluate";
import { num, parseArgs } from "./args";
import { lineChart } from "./svg";
import { bar, bold, dim, green, pct, table, timestamp, yellow } from "./ui";

const { flags } = parseArgs();
if (flags.help) {
  console.log(`Uso: bun run evaluate -- [opções]

  --model arquivo  modelo a avaliar                     (padrão models/shape-mlp.json)
  --test N         formas de teste (× 8 frações)        (padrão ${DATASET.testShapes})
  --stress N       formas de estresse (× 8 frações)     (padrão ${DATASET.stressShapes})`);
  process.exit(0);
}

const modelPath = typeof flags.model === "string" ? flags.model : "models/shape-mlp.json";
const file = Bun.file(modelPath);
if (!(await file.exists())) {
  console.error(yellow(`Modelo não encontrado em ${modelPath}. Rode antes: bun run train`));
  process.exit(1);
}
const { model, file: meta } = parseModel(await file.text());
const training = meta.training as { bestEpoch?: number; seed?: number; partialStrokes?: boolean; dataset?: { trainSamples?: number; valShapes?: number } };

console.log(bold("Hand Drawing Shape Guesser · avaliação"));
console.log(dim(`Modelo ${modelPath} · 784 → ${meta.config.hidden.join(" → ")} → 3 · ${meta.params.toLocaleString("pt-BR")} parâmetros · época ${training.bestEpoch} · semente ${training.seed}`));

const t0 = performance.now();
const sets = {
  train: buildTrainSet(training.dataset?.trainSamples ?? DATASET.trainSamples, { partial: training.partialStrokes ?? true }),
  val: buildCurveSet("val", training.dataset?.valShapes ?? DATASET.valShapes),
  test: buildCurveSet("test", num(flags, "test") ?? DATASET.testShapes),
  stress: buildCurveSet("stress", num(flags, "stress") ?? DATASET.stressShapes),
};
const ev = evaluate(model, sets);
const baseline = curveOf(sets.test, nearestCentroid(sets.train));
const seconds = (performance.now() - t0) / 1000;

const s = ev.scores;
const scoreTable = table(
  ["Conjunto", "Imagens", "Acurácia (desenho completo)", "Acurácia (30–100% do traço)", "Loss"],
  (["train", "val", "test", "stress"] as const).map((k) => [
    { train: "Treino", val: "Validação", test: "**Teste**", stress: "Estresse (fora da faixa)" }[k],
    sets[k].n,
    pct(s[k]!.accuracyComplete),
    pct(s[k]!.accuracyAll),
    s[k]!.loss.toFixed(4),
  ]),
);

const confusionTable = (m: number[][]) =>
  table(["Real \\ Previsto", ...CLASSES.map((c) => LABELS[c])], m.map((row, i) => [LABELS[CLASSES[i]!], ...row]));

const classTable = table(
  ["Classe", "Precisão", "Recall", "F1", "Amostras"],
  ev.perClassComplete.map((r, i) => [LABELS[CLASSES[i]!], pct(r.precision), pct(r.recall), pct(r.f1), r.support]),
);

const chance = 1 / CLASSES.length;
const curveTable = table(
  ["% do desenho", "Acurácia (teste)", "Estresse", "Centroide (sem rede)", "Acaso", ""],
  ev.curveTest.map((c, i) => [
    `${Math.round(c.fraction * 100)}%`,
    pct(c.accuracy),
    pct(ev.curveStress![i]!.accuracy),
    pct(baseline[i]!.accuracy),
    pct(chance),
    bar(c.accuracy, 25),
  ]),
);

const earliest = Object.entries(ev.earliest)
  .map(([k, v]) => `- Acurácia de teste ≥ ${k} a partir de **${v === null ? "nunca" : `${Math.round(v * 100)}%`}** do desenho.`)
  .join("\n");

console.log(`\n${bold("Acurácia por conjunto")}\n${scoreTable}`);
console.log(`\n${bold("Matriz de confusão · teste, desenho completo")}\n${confusionTable(ev.confusionComplete)}`);
console.log(`\n${bold("Por classe · teste, desenho completo")}\n${classTable}`);
console.log(`\n${bold("Acurácia por % do desenho completado · teste")}\n${curveTable}`);
console.log(`\n${earliest.replace(/\*\*/g, "")}`);
console.log(`\n${green(`Teste (desenho completo): ${pct(s.test!.accuracyComplete, 2)}`)} · ${dim(`avaliado em ${seconds.toFixed(1)} s`)}`);

// Relatórios
mkdirSync("reports", { recursive: true });
const stamp = timestamp();
const base = `reports/evaluate_${stamp}`;
const svg = lineChart(
  [
    { name: "Teste", color: "#2563eb", points: ev.curveTest.map((c) => [c.fraction * 100, c.accuracy * 100]) },
    { name: "Estresse (fora da faixa)", color: "#d97706", points: ev.curveStress!.map((c) => [c.fraction * 100, c.accuracy * 100]) },
    { name: "Centroide (sem rede)", color: "#7c3aed", points: baseline.map((c) => [c.fraction * 100, c.accuracy * 100]) },
    { name: "Acaso (33,3%)", color: "#9ca3af", dashed: true, points: [[30, 100 / 3], [100, 100 / 3]] },
  ],
  {
    title: "Acurácia por % do desenho completado",
    xLabel: "% do traço já desenhado",
    yLabel: "Acurácia (%)",
    xTicks: DATASET.curveFractions.map((f) => Math.round(f * 100)),
    yMin: 0,
    yMax: 100,
    yTicks: [0, 20, 40, 60, 80, 100],
    format: { x: (v) => `${v}%`, y: (v) => `${v}%` },
  },
);
await Bun.write(`${base}.svg`, svg);
await Bun.write(
  `${base}.csv`,
  "fraction,test_accuracy,stress_accuracy,centroid_accuracy,chance\n" +
    ev.curveTest.map((c, i) => `${c.fraction},${c.accuracy.toFixed(5)},${ev.curveStress![i]!.accuracy.toFixed(5)},${baseline[i]!.accuracy.toFixed(5)},${chance.toFixed(5)}`).join("\n") +
    "\n",
);
await Bun.write(`${base}.json`, JSON.stringify({ model: modelPath, date: new Date().toISOString(), training, ...ev, baselineCentroid: baseline, chance }, null, 2) + "\n");
await Bun.write(
  `${base}.md`,
  `# Avaliação do modelo\n\n` +
    `- Modelo: \`${modelPath}\` (784 → ${meta.config.hidden.join(" → ")} → 3, ${meta.params} parâmetros, checksum ${meta.checksum})\n` +
    `- Treino: semente ${training.seed}, melhor época ${training.bestEpoch}\n` +
    `- Data: ${new Date().toISOString()} · Bun ${Bun.version}\n\n` +
    `## Acurácia por conjunto\n\n${scoreTable}\n\n` +
    `## Matriz de confusão (teste, desenho completo)\n\n${confusionTable(ev.confusionComplete)}\n\n` +
    `## Matriz de confusão (teste, todas as frações)\n\n${confusionTable(ev.confusionAll)}\n\n` +
    `## Precisão, recall e F1 por classe (teste, desenho completo)\n\n${classTable}\n\n` +
    `## Acurácia por % do desenho completado\n\n${curveTable.replace(/ \| [█·]+ \|/g, " | |")}\n\n${earliest}\n\n![curva](${base.split("/").pop()}.svg)\n`,
);
console.log(dim(`Relatórios: ${base}.md, .json, .csv e .svg`));
