// Formatação de terminal compartilhada pelos comandos da CLI (herdada do D4_invencible IA).

const color = (code: number) => (s: string) => (process.stdout.isTTY ? `\x1b[${code}m${s}\x1b[0m` : s);
export const dim = color(2);
export const bold = color(1);
export const green = color(32);
export const yellow = color(33);
export const cyan = color(36);

/** Tabela em texto alinhado (também serve como Markdown). */
export function table(header: string[], rows: (string | number)[][]): string {
  const cells = [header, ...rows.map((r) => r.map(String))];
  const widths = header.map((_, c) => Math.max(...cells.map((r) => r[c]!.length)));
  const line = (r: string[]) => `| ${r.map((v, c) => v.padEnd(widths[c]!)).join(" | ")} |`;
  return [line(cells[0]!), `|${widths.map((w) => "-".repeat(w + 2)).join("|")}|`, ...cells.slice(1).map(line)].join("\n");
}

export const pct = (v: number, digits = 1) => `${(v * 100).toFixed(digits)}%`;

export function timestamp(d = new Date()): string {
  const p = (n: number) => String(n).padStart(2, "0");
  return `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())}_${p(d.getHours())}-${p(d.getMinutes())}-${p(d.getSeconds())}`;
}

/** Barra de texto proporcional a v em [0, 1]. */
export function bar(v: number, width = 30): string {
  const n = Math.round(Math.max(0, Math.min(1, v)) * width);
  return "█".repeat(n) + "·".repeat(width - n);
}
