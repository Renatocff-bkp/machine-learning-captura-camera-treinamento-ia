// Gráfico de linhas em SVG puro, para os relatórios (abre no navegador e
// aparece direto no GitHub). Sem bibliotecas.

export interface Series {
  name: string;
  color: string;
  points: [number, number][];
  dashed?: boolean;
}

export interface ChartOptions {
  title: string;
  xLabel: string;
  yLabel: string;
  xTicks: number[];
  yMin: number;
  yMax: number;
  yTicks: number[];
  format?: { x?: (v: number) => string; y?: (v: number) => string };
}

const esc = (s: string) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;");

export function lineChart(series: Series[], o: ChartOptions): string {
  // Legenda em até duas colunas; a área do gráfico desce conforme as linhas da legenda.
  const legendRows = Math.ceil(series.length / 2);
  const W = 720, L = 64, R = 24, B = 56, T = 40 + legendRows * 18, H = 360 + legendRows * 18;
  const xs = series.flatMap((s) => s.points.map((p) => p[0]));
  const xMin = Math.min(...o.xTicks, ...xs), xMax = Math.max(...o.xTicks, ...xs);
  const X = (v: number) => L + ((v - xMin) / (xMax - xMin || 1)) * (W - L - R);
  const Y = (v: number) => T + (1 - (v - o.yMin) / (o.yMax - o.yMin)) * (H - T - B);
  const fx = o.format?.x ?? String, fy = o.format?.y ?? String;

  const grid = o.yTicks
    .map((v) => `<line x1="${L}" x2="${W - R}" y1="${Y(v)}" y2="${Y(v)}" stroke="#e5e5e5"/><text x="${L - 8}" y="${Y(v) + 4}" text-anchor="end">${esc(fy(v))}</text>`)
    .join("");
  const xticks = o.xTicks.map((v) => `<text x="${X(v)}" y="${H - B + 18}" text-anchor="middle">${esc(fx(v))}</text>`).join("");
  const lines = series
    .map((s) => {
      const d = s.points.map((p, i) => `${i ? "L" : "M"}${X(p[0]).toFixed(1)},${Y(p[1]).toFixed(1)}`).join("");
      const dots = s.dashed ? "" : s.points.map((p) => `<circle cx="${X(p[0]).toFixed(1)}" cy="${Y(p[1]).toFixed(1)}" r="3" fill="${s.color}"/>`).join("");
      return `<path d="${d}" fill="none" stroke="${s.color}" stroke-width="2"${s.dashed ? ' stroke-dasharray="6 5"' : ""}/>${dots}`;
    })
    .join("");
  const legend = series
    .map((s, i) => `<g transform="translate(${L + 8 + (i % 2) * 316},${34 + Math.floor(i / 2) * 18})"><line x1="0" x2="22" y1="0" y2="0" stroke="${s.color}" stroke-width="2"${s.dashed ? ' stroke-dasharray="6 5"' : ""}/><text x="28" y="4">${esc(s.name)}</text></g>`)
    .join("");

  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" font-family="Segoe UI, system-ui, sans-serif" font-size="12" fill="#333">
<rect width="${W}" height="${H}" fill="#fff"/>
<text x="${L}" y="20" font-size="15" font-weight="600">${esc(o.title)}</text>
${grid}${xticks}
<line x1="${L}" x2="${W - R}" y1="${H - B}" y2="${H - B}" stroke="#999"/>
<text x="${(L + W - R) / 2}" y="${H - 12}" text-anchor="middle">${esc(o.xLabel)}</text>
<text transform="translate(16,${(T + H - B) / 2}) rotate(-90)" text-anchor="middle">${esc(o.yLabel)}</text>
${lines}${legend}
</svg>
`;
}
