// bun run generate -- [opções]
//
// Gera os conjuntos a partir das sementes, confere que são balanceados,
// calcula a impressão digital de cada um (prova de reprodutibilidade) e exporta
// amostras para inspeção:
//   data/amostras.png           o que a rede vê (28×28 ampliado), por fração do traço
//   data/amostras-estresse.png  o mesmo, para o conjunto de estresse
//   data/amostras.json          traços vetoriais de algumas formas de cada conjunto
//   data/manifesto.json         tamanhos, sementes, faixas do gerador e impressões digitais
// O relatório vai para reports/dataset_<data>.md.

import { mkdirSync } from "node:fs";
import { CLASSES, LABELS, NUM_CLASSES } from "../core/classes";
import { INPUT_SIZE, PREPROCESS, preprocess } from "../core/preprocess";
import { buildCurveSet, buildTrainSet, DATASET, fingerprint, sample, type TensorSet } from "../data/dataset";
import { encodePng } from "../data/png";
import { SPLIT_BASE, type Split } from "../data/seeds";
import { GENERATOR, GENERATOR_STRESS, truncate } from "../data/shapes";
import { num, parseArgs } from "./args";
import { bold, dim, green, table, timestamp } from "./ui";

const { flags } = parseArgs();
if (flags.help) {
  console.log(`Uso: bun run generate -- [opções]

  --train N   amostras de treino                 (padrão ${DATASET.trainSamples})
  --val N     formas de validação (× 8 frações)   (padrão ${DATASET.valShapes})
  --test N    formas de teste (× 8 frações)       (padrão ${DATASET.testShapes})
  --stress N  formas de estresse (× 8 frações)    (padrão ${DATASET.stressShapes})
  --out pasta onde salvar as amostras             (padrão data)`);
  process.exit(0);
}

const shapes: Record<Split, number> = {
  train: num(flags, "train") ?? DATASET.trainSamples,
  val: num(flags, "val") ?? DATASET.valShapes,
  test: num(flags, "test") ?? DATASET.testShapes,
  stress: num(flags, "stress") ?? DATASET.stressShapes,
};
const outDir = typeof flags.out === "string" ? flags.out : "data";
const SPLITS: Split[] = ["train", "val", "test", "stress"];

console.log(bold("Gerando o dataset sintético"));
const t0 = performance.now();
const sets: Record<Split, TensorSet> = {
  train: buildTrainSet(shapes.train),
  val: buildCurveSet("val", shapes.val),
  test: buildCurveSet("test", shapes.test),
  stress: buildCurveSet("stress", shapes.stress),
};
const seconds = (performance.now() - t0) / 1000;

const rows = SPLITS.map((split) => {
  const s = sets[split];
  const perClass = new Array<number>(NUM_CLASSES).fill(0);
  let full = 0;
  for (let i = 0; i < s.n; i++) {
    perClass[s.y[i]!]!++;
    if (s.fraction[i] === 1) full++;
  }
  return {
    split,
    shapes: shapes[split],
    images: s.n,
    perClass,
    complete: full,
    seeds: `${SPLIT_BASE[split]} … ${SPLIT_BASE[split] + shapes[split] - 1}`,
    fingerprint: fingerprint(s),
  };
});

const summary = table(
  ["Conjunto", "Formas", "Imagens 28×28", ...CLASSES.map((c) => LABELS[c]), "Completas", "Sementes", "Impressão digital"],
  rows.map((r) => [r.split, r.shapes, r.images, ...r.perClass, r.complete, r.seeds, r.fingerprint]),
);
console.log(`\n${summary}\n`);
console.log(dim(`Gerado em ${seconds.toFixed(1)} s.`));

/** Grade: 3 exemplos por classe (linhas) × 8 frações do traço (colunas). */
function sheet(split: Split): Uint8Array {
  const fr = DATASET.curveFractions;
  const ZOOM = 3, PAD = 4, CELL = PREPROCESS.size * ZOOM, PER_CLASS = 3;
  const W = fr.length * (CELL + PAD) + PAD, H = NUM_CLASSES * PER_CLASS * (CELL + PAD) + PAD;
  const img = new Uint8Array(W * H).fill(200);
  const px = new Float32Array(INPUT_SIZE);
  for (let c = 0; c < NUM_CLASSES; c++)
    for (let k = 0; k < PER_CLASS; k++) {
      const s = sample(split, c + k * NUM_CLASSES);
      fr.forEach((f, col) => {
        preprocess(truncate(s.drawing, f), px);
        const ox = PAD + col * (CELL + PAD), oy = PAD + (c * PER_CLASS + k) * (CELL + PAD);
        for (let y = 0; y < CELL; y++)
          for (let x = 0; x < CELL; x++)
            img[(oy + y) * W + ox + x] = Math.round(255 * (1 - px[Math.floor(y / ZOOM) * PREPROCESS.size + Math.floor(x / ZOOM)]!));
      });
    }
  return encodePng(W, H, img);
}

mkdirSync(outDir, { recursive: true });
await Bun.write(`${outDir}/amostras.png`, sheet("test"));
await Bun.write(`${outDir}/amostras-estresse.png`, sheet("stress"));

// Traços vetoriais de 5 formas por classe de cada conjunto.
const round = (v: number) => Math.round(v * 10) / 10;
const vectorSamples = SPLITS.flatMap((split) =>
  Array.from({ length: 5 * NUM_CLASSES }, (_, i) => {
    const s = sample(split, i);
    return {
      split,
      index: i,
      seed: SPLIT_BASE[split] + i,
      class: s.cls,
      strokes: s.drawing.map((st) => st.map((p) => [round(p.x), round(p.y)])),
    };
  }),
);
await Bun.write(`${outDir}/amostras.json`, JSON.stringify({ board: GENERATOR.board, samples: vectorSamples }) + "\n");

const manifest = {
  description: "Dataset sintético do Hand Drawing Shape Guesser. Regenerável com `bun run generate`.",
  generator: GENERATOR,
  generatorStress: GENERATOR_STRESS,
  dataset: DATASET,
  preprocess: PREPROCESS,
  splits: rows.map(({ perClass, ...r }) => ({ ...r, perClass: Object.fromEntries(CLASSES.map((c, i) => [c, perClass[i]])) })),
};
await Bun.write(`${outDir}/manifesto.json`, JSON.stringify(manifest, null, 2) + "\n");

mkdirSync("reports", { recursive: true });
const reportPath = `reports/dataset_${timestamp()}.md`;
const fr = DATASET.curveFractions.map((f) => `${Math.round(f * 100)}%`).join(", ");
await Bun.write(
  reportPath,
  `# Dataset sintético\n\nGerado em ${new Date().toISOString()} (${seconds.toFixed(1)} s, Bun ${Bun.version}).\n\n${summary}\n\n` +
    `- Treino: ${DATASET.trainFullShare * 100}% das amostras completas, o resto cortado entre ${DATASET.trainMinFraction * 100}% e 100% do traço.\n` +
    `- Validação, teste e estresse: cada forma aparece cortada em ${fr}.\n` +
    `- Estresse: gerador com variação fora da faixa do treino (GENERATOR_STRESS).\n`,
);

console.log(green(`Amostras em ${outDir}/amostras.png, ${outDir}/amostras-estresse.png e ${outDir}/amostras.json`));
console.log(green(`Manifesto em ${outDir}/manifesto.json`));
console.log(dim(`Relatório: ${reportPath}`));
