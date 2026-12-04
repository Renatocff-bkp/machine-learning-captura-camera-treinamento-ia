# Spec: Hand Drawing Shape Guesser

Versão 1.1. As mudanças em relação à versão 1.0 estão em [DESENVOLVIMENTO.md](DESENVOLVIMENTO.md) (iteração 4: mais dados de treino e seleção do checkpoint pela loss).

## 1. Objetivo

Um app web em que a pessoa desenha no ar, com o gesto de pinça na frente da webcam, e uma rede neural **treinada do zero** adivinha, enquanto o desenho acontece, se a forma é um **círculo**, um **quadrado** ou um **triângulo**.

Restrições gerais:

- Nenhum framework de ML no núcleo do modelo. O autograd, as camadas, a loss e o otimizador são próprios (herdados do mini-transformer do D4).
- Bun + TypeScript, sem dependências instaladas. O único código de terceiros é o MediaPipe (pontos da mão), carregado do CDN e fora do núcleo de ML.
- Treino reproduzível por semente, com métricas salvas em arquivo.
- Interface e documentação em português.

## 2. Requisitos funcionais

| ID | Requisito |
|---|---|
| RF1 | App web com dois canvas: webcam à esquerda e lousa branca à direita. |
| RF2 | Desenho na lousa pelo gesto de pinça (polegar + indicador) detectado na câmera. |
| RF3 | Alternativa por mouse ou toque quando não houver câmera ou permissão. |
| RF4 | Palpite em tempo real sobre o desenho parcial, mostrando a classe e as probabilidades das 3 classes. |
| RF5 | Botões de limpar e desfazer; indicador de pinça ativa e de confiança. |
| RF6 | Classificador de 3 classes treinado do zero, sem framework de ML. |
| RF7 | Dataset ou gerador com conjuntos de treino, validação e teste disjuntos. |
| RF8 | Treino reproduzível (sementes) e com métricas (loss por época, acurácia, matriz de confusão, precisão/recall, acurácia por % do desenho). |
| RF9 | Seleção do modelo pela validação (early stopping / checkpoint). |
| RF10 | Comandos: `bun start`, `bun run generate`, `bun run train`, `bun run evaluate`, `bun test`. |
| RF11 | Documentação de dataset, treino, arquitetura, limitações e do fluxo webcam → lousa → preprocess → predict. |
| RF12 | Entregáveis: app funcional, README, modelo treinado versionado, evidências de treino, gerador de dataset. |

Extras (diferenciais):

| ID | Extra |
|---|---|
| EX1 | Modo desafio ("desenhe um triângulo") com placar e a % do traço em que o palpite estabilizou. |
| EX2 | Card "o que a rede vê": a imagem 28×28 exata enviada à rede, ao vivo. |
| EX3 | Conjunto de estresse, com variação fora da faixa do treino, para medir robustez. |
| EX4 | Baseline sem rede neural (centroide mais próximo) e ablação (sem traços parciais, sem camada oculta, outras sementes). |
| EX5 | Modelo com checksum e configuração de pré-processamento conferidos na carga. |
| EX6 | Impressão digital do dataset, gravada também no arquivo do modelo. |
| EX7 | Sensibilidade da pinça ajustável, com a razão polegar–indicador ao vivo. |

## 3. Requisitos não funcionais

| ID | Requisito | Meta |
|---|---|---|
| RNF1 | Inferência rápida na lousa | < 5 ms por palpite; no máximo 1 palpite a cada 100 ms |
| RNF2 | Pré-processamento idêntico em treino e inferência | uma única função, usada pelos dois lados |
| RNF3 | Funciona sem câmera | mouse/toque sempre ativos |
| RNF4 | Treino em tempo razoável num notebook | poucos minutos, sem GPU |
| RNF5 | Reprodutibilidade | mesma semente → mesmo dataset e mesmos pesos, bit a bit |

## 4. Critérios de aceitação e rastreabilidade

| Requisito | Critério de aceitação | Onde está implementado | Evidência |
|---|---|---|---|
| RF1 | Dois canvas visíveis lado a lado | [index.html](../index.html), [styles.css](../styles.css) (`.stage`) | [captura do app](evidencias/app-triangulo-50.jpg); VALIDACAO §2 |
| RF2 | Pinça liga/desliga com histerese e desenha na lousa | [src/app/pinch.ts](../src/app/pinch.ts), [hand.ts](../src/app/hand.ts), `handFrame()` em [main.ts](../src/app/main.ts) | testes "pinça" em [tests/app.test.ts](../tests/app.test.ts); **webcam real: roteiro humano H3–H14** |
| RF3 | Sem câmera, o mouse desenha e a tela explica o motivo | pointer events e `startCamera()` em [main.ts](../src/app/main.ts) | VALIDACAO §2 (câmera bloqueada → mensagem; 5 formas com mouse) |
| RF4 | Palpite muda durante o traço; 3 barras somam 100% | [src/app/guesser.ts](../src/app/guesser.ts), `showGuess()` em [main.ts](../src/app/main.ts) | testes "palpite em tempo real"; curva por fração em [avaliacao.md](evidencias/avaliacao.md) |
| RF5 | Limpar, desfazer, pinça ativa e confiança visíveis | [board.ts](../src/app/board.ts), [index.html](../index.html) | teste "lousa"; VALIDACAO §2 |
| RF6 | Nenhuma biblioteca de ML; backprop próprio | [src/core/](../src/core/) | teste de gradiente por diferenças finitas; [package.json](../package.json) sem dependências |
| RF7 | Faixas de semente disjuntas | [src/data/seeds.ts](../src/data/seeds.ts), [shapes.ts](../src/data/shapes.ts), [dataset.ts](../src/data/dataset.ts) | testes "sementes e splits"; [DATASET.md](DATASET.md); [manifesto.json](../data/manifesto.json) |
| RF8 | Mesma semente → mesmos pesos; métricas em CSV/MD/JSON | [src/train/](../src/train/), [src/cli/train.ts](../src/cli/train.ts), [evaluate.ts](../src/cli/evaluate.ts) | [treino-epocas.csv](evidencias/treino-epocas.csv), [avaliacao.md](evidencias/avaliacao.md), [treino-reprodutibilidade-console.txt](evidencias/treino-reprodutibilidade-console.txt) |
| RF9 | Pesos da melhor época pela validação; parada após 5 épocas sem melhora | [src/train/trainer.ts](../src/train/trainer.ts) | teste "devolve os pesos da melhor época"; [treino-console.txt](evidencias/treino-console.txt) |
| RF10 | Todos os comandos rodam | [package.json](../package.json) | [evidencias/](evidencias/) (uma saída por comando) |
| RF11 | Documentos existem e batem com o código | [docs/](.) | este arquivo; [PIPELINE.md](PIPELINE.md), [DATASET.md](DATASET.md), [TREINO.md](TREINO.md), [ARQUITETURA.md](ARQUITETURA.md), [LIMITACOES.md](LIMITACOES.md) |
| RF12 | Modelo versionado carrega e acerta ≥ 97% no teste completo | [models/shape-mlp.json](../models/shape-mlp.json) | teste "modelo versionado"; [avaliacao.md](evidencias/avaliacao.md) |
| RNF1 | < 5 ms por palpite | `Guesser` (throttle 100 ms) | card "Inferência" mostrou 1,70 ms ([captura](evidencias/app-triangulo-50.jpg)) |
| RNF2 | Uma só função de pré-processamento | [src/core/preprocess.ts](../src/core/preprocess.ts), usada por [dataset.ts](../src/data/dataset.ts) e [guesser.ts](../src/app/guesser.ts) | configuração gravada no modelo e conferida na carga (teste) |
| RNF4 | Treino em minutos | — | ~2,5 min (10 épocas, ~15 s cada) em [treino-console.txt](evidencias/treino-console.txt) |
| RNF5 | Reprodutível bit a bit | `Rng` com semente em todo sorteio | checksum `c677ddc9` em execuções independentes |
| EX1 | Desafio com placar e % de estabilização | [src/app/challenge.ts](../src/app/challenge.ts) | testes "desafio"; VALIDACAO §2 |
| EX3–EX4 | Estresse, baseline e ablação | [src/train/evaluate.ts](../src/train/evaluate.ts), [src/cli/ablation.ts](../src/cli/ablation.ts) | [avaliacao.md](evidencias/avaliacao.md), [ablacao.md](evidencias/ablacao.md) |
| EX5–EX6 | Checksum, pré-processamento e impressão digital no modelo | [src/core/model.ts](../src/core/model.ts) | teste "salvar e carregar…" |

## 5. Fora do escopo

- Detector de mão próprio (usa-se o MediaPipe, ver [ARQUITETURA.md](ARQUITETURA.md#7-mediapipe-para-os-pontos-da-mão-fora-do-núcleo)).
- Outras formas além das três, ou uma classe "não é forma".
- Coleta de dataset de desenhos humanos reais.
- Uso em celular com câmera traseira (o layout responde ao tamanho da tela, mas não foi testado em celular).
