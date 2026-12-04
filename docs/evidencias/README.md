# Evidências

Saídas reais dos comandos, copiadas de `reports/` (que não é versionada). Execução oficial em 03/12/2026, Windows 11, Bun 1.4.5.

| Arquivo | Comando | O que mostra |
|---|---|---|
| [testes-console.txt](testes-console.txt) | `bun test` | 39 testes passando. |
| [dataset-console.txt](dataset-console.txt), [dataset.md](dataset.md) | `bun run generate` | Tamanhos, balanceamento, faixas de semente e impressões digitais dos 4 conjuntos. |
| [amostras-teste.png](amostras-teste.png), [amostras-estresse.png](amostras-estresse.png) | `bun run generate` | O que a rede vê (28×28 ampliado) em 8 frações do traço. |
| [treino-console.txt](treino-console.txt) | `bun run train` | Treino oficial, época a época, com early stopping. |
| [treino-epocas.csv](treino-epocas.csv) | `bun run train` | Loss e acurácia por época (treino e validação). |
| [treino-loss.svg](treino-loss.svg), [treino-acuracia.svg](treino-acuracia.svg) | `bun run train` | Curvas de loss e acurácia. |
| [treino-reprodutibilidade-console.txt](treino-reprodutibilidade-console.txt) | `bun run train -- --out models/repro-check.json` | Segunda execução independente: mesmo histórico e mesmo checksum. |
| [avaliacao-console.txt](avaliacao-console.txt), [avaliacao.md](avaliacao.md), [avaliacao.json](avaliacao.json), [avaliacao.csv](avaliacao.csv), [avaliacao.svg](avaliacao.svg) | `bun run evaluate` | Acurácia em treino/validação/teste/estresse, matrizes de confusão, precisão/recall/F1, curva por % do desenho e baseline. |
| [ablacao-console.txt](ablacao-console.txt), [ablacao.md](ablacao.md), [ablacao.svg](ablacao.svg) | `bun run ablation` | Efeito dos traços parciais, da camada oculta e da semente. |
| [app-triangulo-50.jpg](app-triangulo-50.jpg) | `bun start` + navegador | Interface com metade de um triângulo desenhada com o mouse. |
| [historico/](historico/) | `bun run train` (versões anteriores) | Treinos das iterações 3 e 4 citados em [DESENVOLVIMENTO.md](../DESENVOLVIMENTO.md): 24 mil amostras e 60 mil amostras, ambos com seleção pela acurácia. |
