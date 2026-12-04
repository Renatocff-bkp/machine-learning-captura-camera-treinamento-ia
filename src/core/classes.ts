// As três classes do classificador. A ordem aqui é a ordem das saídas da rede
// e das linhas/colunas da matriz de confusão.

export const CLASSES = ["circulo", "quadrado", "triangulo"] as const;
export type ShapeClass = (typeof CLASSES)[number];

/** Rótulos para exibir na interface e nos relatórios. */
export const LABELS: Record<ShapeClass, string> = {
  circulo: "Círculo",
  quadrado: "Quadrado",
  triangulo: "Triângulo",
};

export const NUM_CLASSES = CLASSES.length;
