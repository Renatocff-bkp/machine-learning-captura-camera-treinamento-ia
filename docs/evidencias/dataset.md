# Dataset sintético

Gerado em 2026-12-04T00:49:07.719Z (8.1 s, Bun 1.4.5).

| Conjunto | Formas | Imagens 28×28 | Círculo | Quadrado | Triângulo | Completas | Sementes          | Impressão digital |
|----------|--------|---------------|---------|----------|-----------|-----------|-------------------|-------------------|
| train    | 60000  | 60000         | 20000   | 20000    | 20000     | 17848     | 1000000 … 1059999 | f1dae75a-1014e125 |
| val      | 1200   | 9600          | 3200    | 3200     | 3200      | 1200      | 2000000 … 2001199 | d6f1f012-a31c8645 |
| test     | 3000   | 24000         | 8000    | 8000     | 8000      | 3000      | 3000000 … 3002999 | 66c08640-b2ec0305 |
| stress   | 1500   | 12000         | 4000    | 4000     | 4000      | 1500      | 4000000 … 4001499 | 63f43c2b-a2ec7865 |

- Treino: 30% das amostras completas, o resto cortado entre 20% e 100% do traço.
- Validação, teste e estresse: cada forma aparece cortada em 30%, 40%, 50%, 60%, 70%, 80%, 90%, 100%.
- Estresse: gerador com variação fora da faixa do treino (GENERATOR_STRESS).
