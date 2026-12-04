# Treino e métricas

Todos os números deste documento vêm das execuções oficiais salvas em [evidencias/](evidencias/). Para reproduzir:

```
bun run train      # ~2,5 min
bun run evaluate   # ~20 s
bun run ablation   # ~9 min
```

## Modelo

```
entrada 28×28 = 784 pixels em [0, 1]
   │
   ├─ Dense 784 → 128  + ReLU      100.480 parâmetros
   ├─ Dense 128 → 64   + ReLU        8.256 parâmetros
   └─ Dense  64 → 3    (logits)        195 parâmetros
                                   ───────
                                   108.931 parâmetros
   softmax → [p(círculo), p(quadrado), p(triângulo)]
```

- Inicialização de He (normal com desvio `sqrt(2 / entradas)`), vieses em zero, sorteada pelo `Rng` com a semente do treino.
- Loss: cross-entropy média do lote (softmax embutido, numericamente estável).
- Backpropagation pelo autograd próprio ([src/core/tensor.ts](../src/core/tensor.ts)), conferido por diferenças finitas em teste.

## Hiperparâmetros

Definidos em `DEFAULT_TRAIN` ([src/train/trainer.ts](../src/train/trainer.ts)) e gravados no arquivo do modelo (`training.hyperparameters`).

| Hiperparâmetro | Valor | Observação |
|---|---|---|
| Semente | 1 | Inicialização dos pesos e ordem dos lotes |
| Amostras de treino | 60.000 | 30% completas, 70% cortadas entre 20% e 100% do traço |
| Validação | 1.200 formas × 8 frações = 9.600 imagens | |
| Tamanho do lote | 64 | |
| Otimizador | AdamW (β₁ = 0,9, β₂ = 0,999, ε = 1e-8) | Herdado do D4 |
| Weight decay | 0,01 | Só nas matrizes de peso, não nos vieses |
| Taxa de aprendizado | 2e-3 → 1e-4 em cosseno | Ao longo de 20 épocas |
| Clipping de gradiente | norma 5 | |
| Épocas (máximo) | 20 | |
| Early stopping | paciência de 5 épocas | Sem melhora na loss de validação |
| Seleção de checkpoint | menor loss de validação (média das 8 frações) | Ver [DESENVOLVIMENTO.md](DESENVOLVIMENTO.md#iteração-4-mais-dados-e-seleção-pela-loss) |

## Curva de treino

Saída completa: [evidencias/treino-console.txt](evidencias/treino-console.txt) · CSV: [evidencias/treino-epocas.csv](evidencias/treino-epocas.csv).

| Época | Taxa | Loss treino | Acurácia treino | Loss validação | Acurácia val. (30–100%) | Acurácia val. (completo) |
|---|---|---|---|---|---|---|
| 1 | 1,99e-3 | 0,1449 | 94,3% | 0,0854 | 96,8% | 99,8% |
| 2 | 1,95e-3 | 0,0680 | 97,5% | 0,0919 | 96,9% | 99,9% |
| 3 | 1,90e-3 | 0,0547 | 97,9% | 0,0832 | 97,0% | 100,0% |
| 4 | 1,82e-3 | 0,0474 | 98,2% | 0,0703 | 97,5% | 99,9% |
| **5** | **1,72e-3** | **0,0430** | **98,3%** | **0,0616** | **97,8%** | **100,0%** |
| 6 | 1,61e-3 | 0,0359 | 98,6% | 0,0632 | 97,8% | 100,0% |
| 7 | 1,48e-3 | 0,0331 | 98,7% | 0,0826 | 97,4% | 99,8% |
| 8 | 1,34e-3 | 0,0291 | 98,8% | 0,0662 | 97,8% | 99,9% |
| 9 | 1,20e-3 | 0,0271 | 98,9% | 0,0658 | 97,9% | 100,0% |
| 10 | 1,05e-3 | 0,0230 | 99,1% | 0,0630 | 98,1% | 100,0% |

- **Época escolhida: 5** (menor loss de validação). Nas épocas 6 a 10 a loss de validação não melhorou, então o treino parou na 10.
- Acurácia de treino na tabela é medida durante a época, com os pesos mudando; a da avaliação usa os pesos finais.
- Tempo: ~15 s por época, ~2,5 min no total, numa thread de CPU.

![Loss por época](evidencias/treino-loss.svg)

![Acurácia por época](evidencias/treino-acuracia.svg)

## Avaliação no conjunto de teste

Saída completa: [evidencias/avaliacao.md](evidencias/avaliacao.md) (também em [.json](evidencias/avaliacao.json) e [.csv](evidencias/avaliacao.csv)).

### Acurácia por conjunto

| Conjunto | Imagens | Desenho completo | Média de 30% a 100% | Loss |
|---|---|---|---|---|
| Treino | 60.000 | 100,0% | 98,8% | 0,0307 |
| Validação | 9.600 | 100,0% | 97,8% | 0,0616 |
| **Teste** | **24.000** | **100,0%** | **97,9%** | **0,0595** |
| Estresse (fora da faixa) | 12.000 | 86,3% | 83,9% | 0,8184 |

Treino, validação e teste ficam próximos: não há sinal de overfitting na época escolhida. O estresse mostra a queda esperada quando o desenho foge da faixa do treino (e a loss alta indica erros com confiança).

### Matriz de confusão (teste, desenho completo)

| Real \ Previsto | Círculo | Quadrado | Triângulo |
|---|---|---|---|
| Círculo | 1000 | 0 | 0 |
| Quadrado | 0 | 1000 | 0 |
| Triângulo | 0 | 0 | 1000 |

A matriz com todas as frações (24.000 imagens) está em [avaliacao.md](evidencias/avaliacao.md#matriz-de-confusão-teste-todas-as-frações).

### Precisão, recall e F1 (teste, desenho completo)

| Classe | Precisão | Recall | F1 | Amostras |
|---|---|---|---|---|
| Círculo | 100,0% | 100,0% | 100,0% | 1000 |
| Quadrado | 100,0% | 100,0% | 100,0% | 1000 |
| Triângulo | 100,0% | 100,0% | 100,0% | 1000 |

### Acurácia por % do desenho completado

As mesmas 3.000 formas de teste, cortadas em 8 pontos do traço:

| % do desenho | Rede (teste) | Estresse | Centroide (sem rede) | Acaso |
|---|---|---|---|---|
| 30% | **92,7%** | 76,5% | 36,7% | 33,3% |
| 40% | **95,7%** | 82,2% | 40,9% | 33,3% |
| 50% | **97,2%** | 83,1% | 51,8% | 33,3% |
| 60% | **98,5%** | 83,7% | 70,0% | 33,3% |
| 70% | **99,5%** | 86,5% | 84,5% | 33,3% |
| 80% | **99,9%** | 86,1% | 87,4% | 33,3% |
| 90% | **100,0%** | 87,1% | 88,8% | 33,3% |
| 100% | **100,0%** | 86,3% | 88,8% | 33,3% |

- Acurácia de teste ≥ 90% **a partir de 30%** do desenho; ≥ 95% a partir de 40%; ≥ 99% a partir de 70%.
- O **centroide** (classe da "imagem média" mais próxima, sem rede neural) chega a 88,8% no desenho completo, mas fica perto do acaso no começo do traço. A rede ganha justamente onde o problema é mais difícil.

![Acurácia por % do desenho](evidencias/avaliacao.svg)

## Ablação

Saída completa: [evidencias/ablacao.md](evidencias/ablacao.md). Cada variante foi treinada do zero, com o mesmo dataset e avaliada no mesmo teste.

| Variante | Parâmetros | Épocas (melhor) | Teste 100% | Teste 30% | Teste 50% | Teste 70% | Teste 30–100% | Estresse 100% |
|---|---|---|---|---|---|---|---|---|
| **A. Padrão** (MLP + traços parciais) | 108.931 | 10 (5) | **100,0%** | **92,7%** | **97,2%** | **99,5%** | **97,9%** | 86,3% |
| B. Sem traços parciais no treino | 108.931 | 6 (1) | 100,0% | 38,1% | 61,7% | 95,0% | 77,6% | 84,1% |
| C. Sem camada oculta (regressão logística 784 → 3) | 2.355 | 20 (17) | 98,3% | 61,8% | 69,4% | 89,4% | 81,7% | 71,9% |
| D. Padrão, semente 2 | 108.931 | 8 (3) | 100,0% | 91,9% | 97,1% | 99,4% | 97,8% | 84,1% |
| D. Padrão, semente 3 | 108.931 | 13 (8) | 100,0% | 93,0% | 97,3% | 99,4% | 97,9% | 87,8% |

**O que a ablação mostra**

- **Traços parciais no treino são o que faz o palpite antecipado funcionar.** A variante B acerta 100% dos desenhos completos, igual ao padrão, mas com 30% do traço cai para **38,1%**, quase o acaso (33,3%). O padrão acerta 92,7% no mesmo ponto. Medir só o desenho completo esconderia essa diferença.
- **A camada oculta importa.** A regressão logística (C) chega a 98,3% no desenho completo, mas fica em 61,8% com 30% do traço e em 71,9% no estresse. Separar "curva" de "canto" num desenho parcial pede uma combinação não linear dos pixels.
- **O resultado não depende da sorte da semente.** Com as sementes 1, 2 e 3, o teste completo fica em 100% e a média de 30–100% entre 97,8% e 97,9%. A época escolhida muda (3, 5 e 8), mas a qualidade não. O estresse varia mais (84,1% a 87,8%), o esperado para dados fora da faixa de treino.
- A variante A reproduziu o checksum do modelo oficial (`c677ddc9`): mais uma confirmação de reprodutibilidade.

![Ablação: acurácia por % do desenho](evidencias/ablacao.svg)

## Reprodutibilidade

- O dataset é gerado por semente; as impressões digitais conferem entre execuções ([DATASET.md](DATASET.md#reprodutibilidade)).
- O treino usa um `Rng` com semente para a inicialização e para a ordem dos lotes; não há nenhuma fonte de aleatoriedade fora dele.
- Quatro treinos independentes com a semente padrão (três execuções de `bun run train`, uma delas com `--out models/repro-check.json`, e a variante A da ablação) produziram **o mesmo histórico época a época e o mesmo checksum de pesos, `c677ddc9`** ([treino-reprodutibilidade-console.txt](evidencias/treino-reprodutibilidade-console.txt)).
- O checksum fica no arquivo do modelo; qualquer pessoa pode treinar de novo e comparar.
