# Arquitetura e decisões

## Visão geral

```
                 ┌─────────────────────────── src/core (núcleo de ML, sem DOM) ───────────────────────────┐
                 │  tensor.ts · ops.ts · optim.ts · params.ts · rng.ts   ← autograd e AdamW herdados do D4 │
                 │  preprocess.ts   traços → imagem 28×28 (ÚNICA implementação)                            │
                 │  model.ts        MLP 784→128→64→3, forward (treino) e predict (inferência), arquivo     │
                 └───────────────▲───────────────────────────────────────────────▲─────────────────────────┘
                                 │                                               │
     ┌───────── src/data ────────┴──────┐                         ┌──────────────┴────────── src/app ──────────┐
     │ seeds.ts    faixas por split     │                         │ hand.ts     MediaPipe (externo, CDN)       │
     │ shapes.ts   gerador de traços    │                         │ pinch.ts    pinça, histerese, EMA, espelho │
     │ dataset.ts  conjuntos e frações  │                         │ board.ts    lousa vetorial, desfazer       │
     │ png.ts      exporta amostras     │                         │ guesser.ts  throttle + predict             │
     └──────────────▲───────────────────┘                         │ challenge.ts modo "desenhe X"              │
                    │                                             │ main.ts     liga tudo ao HTML              │
     ┌──────── src/train ───────────────┐                         └──────────────▲─────────────────────────────┘
     │ trainer.ts  backprop, early stop │                                        │
     │ metrics.ts  acurácia, confusão…  │                          index.html + styles.css, servidos por
     │ evaluate.ts avaliação + baseline │                          server.ts (Bun.serve + HTML import)
     └──────────────▲───────────────────┘
                    │
     ┌──────── src/cli ─────────────────┐
     │ generate · train · evaluate ·    │ ──► models/shape-mlp.json · reports/ · data/
     │ ablation · args · ui · svg       │
     └──────────────────────────────────┘
```

A regra de dependência é simples: `core` não depende de ninguém; `data` e `train` dependem de `core`; `app` depende de `core`; só `cli` e `app` tocam em disco ou em DOM. O mesmo `core` roda no Bun (treino) e no navegador (inferência).

## Módulos

| Arquivo | Responsabilidade | Origem |
|---|---|---|
| `src/core/tensor.ts` | `Tensor` com autograd reverso (grafo + ordem topológica). | D4, sem alteração |
| `src/core/ops.ts` | `linear`, `relu`, `crossEntropy` diferenciáveis; `softmax` de inferência. | D4, só o necessário (atenção, embedding e layerNorm retirados) |
| `src/core/optim.ts` | AdamW e clipping de gradiente. | D4, sem alteração |
| `src/core/params.ts` | `ParamStore`: todos os pesos num único `Float32Array`. | D4, simplificado |
| `src/core/rng.ts` | `Rng` mulberry32 + Box-Muller. | D4 |
| `src/core/preprocess.ts` | Bounding box, escala com proporção, centralização, rasterização 28×28. | Novo |
| `src/core/model.ts` | `ShapeMLP`, contagem de parâmetros, salvar/carregar com checksum. | Novo |
| `src/core/classes.ts` | Ordem e rótulos das 3 classes. | Novo |
| `src/data/seeds.ts` | Faixas de sementes de treino, validação, teste e estresse. | Padrão do D4_invencible IA |
| `src/data/shapes.ts` | Gerador sintético de traços e `truncate` (traço parcial). | Novo |
| `src/data/dataset.ts` | Monta os conjuntos e calcula a impressão digital. | Novo |
| `src/data/png.ts` | Codificador PNG mínimo (amostras para inspeção). | Novo |
| `src/train/trainer.ts` | Laço de treino, AdamW com cosseno, seleção de checkpoint, early stopping. | Novo |
| `src/train/metrics.ts` | Acurácia, loss, matriz de confusão, precisão/recall/F1, curva por fração. | Novo |
| `src/train/evaluate.ts` | Avaliação completa e baseline de centroide. | Novo |
| `src/app/*` | Interface (ver [PIPELINE.md](PIPELINE.md)). | Novo |
| `src/cli/*` | Comandos de terminal; `args.ts` e `ui.ts` vieram do D4_invencible IA. | Reaproveitado + novo |

## Decisões e alternativas

### 1. Classificador sobre imagem rasterizada, não sobre a sequência de pontos

| Alternativa | Por que não |
|---|---|
| Rede recorrente (RNN/LSTM) sobre a sequência de pontos | Exigiria implementar backprop no tempo no autograd. A ordem dos pontos varia (começo do traço, sentido), o que pede mais dados para não decorar trajetórias. |
| Regras geométricas (contar cantos, circularidade) | Não é aprendizado de máquina, e fica frágil com traço tremido e desenho parcial. |
| **Imagem 28×28 + MLP** (escolhida) | Invariante ao sentido e ao ponto de início do traço, fácil de inspecionar (o card "o que a rede vê") e reaproveita direto o `linear` / `relu` / `crossEntropy` do D4. |

### 2. MLP 784 → 128 → 64 → 3, e não uma CNN

- Uma CNN pequena seria mais robusta a deslocamentos, mas o pré-processamento já **centraliza e normaliza a escala**, que é o principal ganho de uma convolução neste problema.
- Implementar convolução com backward no autograd custaria bastante código novo e treino muito mais lento em TypeScript puro.
- O MLP chega a 100% nos desenhos completos de teste (sintéticos) (ver [TREINO.md](TREINO.md)). A ablação mostra que a camada oculta faz diferença: uma regressão logística (784 → 3) treinada do mesmo jeito chega a 98,3% no desenho completo, mas cai para 61,8% com 30% do traço (o MLP: 92,7%).
- 108.931 parâmetros: o arquivo do modelo tem ~580 KB e a inferência leva menos de 1 ms no navegador.

### 3. Grade 28×28, raio de traço fixo

- 28×28 (como o MNIST) guarda o suficiente para diferenciar curva de canto, com 784 entradas.
- O desenho é rasterizado a partir dos **pontos**, não dos pixels da tela. Assim a espessura do pincel na lousa (7 px) e o tamanho do canvas não mudam a entrada da rede.
- A configuração do pré-processamento (`size`, `box`, `radius`) vai **dentro do arquivo do modelo** e é conferida na carga. Um modelo treinado com outra grade é recusado, em vez de dar palpites errados em silêncio.

### 4. Dataset sintético e gerado por semente

- Não existe dataset pronto de "formas desenhadas com pinça na webcam", e coletar centenas de desenhos reais não cabe no escopo.
- O gerador cobre o que muda de pessoa para pessoa: rotação, escala, proporção, inclinação, cantos arredondados, ponto de início, sentido, fechamento imperfeito, tremor e velocidade da mão, e falhas de pinça (traço quebrado em dois).
- Cada amostra vem de `BASE + índice` numa faixa disjunta por split. Treino, validação e teste nunca se misturam, e qualquer pessoa regenera exatamente o mesmo dataset (a impressão digital confere).
- **Limitação assumida**: o desempenho em dados sintéticos é um teto otimista; ver [LIMITACOES.md](LIMITACOES.md).

### 5. Treino com traços parciais

- A interface mostra palpites **enquanto** a pessoa desenha. Uma rede treinada só com desenhos completos nunca viu "meio quadrado".
- No treino, 70% das amostras são cortadas entre 20% e 100% do traço; 30% ficam completas.
- Validação e teste trazem **cada forma em 8 frações** (30%, 40%, …, 100%), o que permite medir a curva "acurácia × % desenhado" com as mesmas formas.
- A ablação mede o ganho: treinada sem parciais, a rede acerta 100% dos desenhos completos, mas só 38,1% com 30% do traço (contra 92,7% do padrão).

### 6. Seleção do checkpoint pela loss de validação

- O treino guarda os pesos da época com **menor loss média de validação** em todas as frações e para após 5 épocas sem melhora.
- Na primeira versão a seleção era pela acurácia. A acurácia continuava subindo um pouco nas épocas finais enquanto a loss de validação piorava: a rede ficava confiante demais nos erros dos desenhos parciais. Como a interface mostra as probabilidades, a loss (que mede calibração) é o critério mais honesto. A história está em [DESENVOLVIMENTO.md](DESENVOLVIMENTO.md).

### 7. MediaPipe para os pontos da mão, fora do núcleo

| Alternativa | Por que não |
|---|---|
| Detectar a mão do zero (cor de pele, contorno) | Frágil com iluminação e fundo; viraria um segundo projeto. |
| Treinar um detector de mão próprio | Exige dataset rotulado de mãos e uma CNN grande; fora do escopo do módulo. |
| **MediaPipe Tasks Vision via CDN** (escolhido) | Robusto, roda no navegador (WASM + GPU), não vira dependência instalada. |

- A versão fica **fixada** (`0.10.14`) para o comportamento não mudar sem aviso.
- O MediaPipe entrega só os 21 pontos. A pinça, a suavização, a lousa, o pré-processamento e o classificador são próprios.
- Sem internet ou sem câmera, o app continua funcionando pelo mouse ou toque.

### 8. Pinça por razão normalizada, com histerese

- A distância polegar–indicador em pixels muda com a distância da mão à câmera; dividir pelo tamanho da mão (punho → base do dedo médio) resolve.
- Um limiar único faria o traço ligar e desligar várias vezes perto do valor. Com histerese (liga < 0,30, solta > 0,45) e confirmação de 2 quadros, isso não acontece.
- Os valores não foram calibrados com muitas pessoas reais; por isso a sensibilidade é ajustável no painel e a razão atual aparece na tela. Ver [VALIDACAO.md](VALIDACAO.md).

### 9. Bun + TypeScript, sem dependências

- Mesmo padrão do D4_invencible IA: `Bun.serve` com HTML import empacota o front-end sob demanda; `bun test` roda os testes; nada de `npm install`.
- O único código de terceiros carregado é o MediaPipe, em tempo de execução e só quando a câmera é ativada.

## Formato do modelo (`models/shape-mlp.json`)

```jsonc
{
  "format": "shape-mlp/1",
  "classes": ["circulo", "quadrado", "triangulo"],
  "config": { "hidden": [128, 64] },
  "preprocess": { "size": 28, "box": 22, "radius": 0.9 },  // conferido na carga
  "params": 108931,
  "checksum": "…",          // FNV-1a dos bytes dos pesos
  "training": { … },        // semente, hiperparâmetros, época escolhida, métricas de validação, impressões digitais do dataset
  "weights": "…"            // Float32 little-endian em base64
}
```

Pesos corrompidos (checksum diferente), arquitetura incompatível ou pré-processamento diferente geram erro claro na carga, coberto por teste.
