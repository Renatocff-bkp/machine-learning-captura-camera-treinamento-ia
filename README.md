# Hand Drawing Shape Guesser

Desenhe uma forma **no ar**, juntando o polegar e o indicador na frente da webcam, e veja uma rede neural adivinhar **enquanto você desenha** se é um **círculo**, um **quadrado** ou um **triângulo**.

A rede neural, o algoritmo de treino (backpropagation com autograd), o gerador de dados e a interface foram escritos do zero em TypeScript, **sem bibliotecas de machine learning**. A única peça de terceiros é o detector de mãos do Google (MediaPipe), que só informa onde estão os dedos; quem decide a forma é o modelo próprio.

> Capstone do Módulo 05 da pós em IA. Não tem câmera? Dá para desenhar com o mouse ou com o dedo na tela.

![O app: câmera à esquerda, lousa à direita; com metade do triângulo desenhada, a rede já aposta em "Triângulo"](docs/evidencias/app-triangulo-50.jpg)

---

## Sumário

- [O que o projeto faz](#o-que-o-projeto-faz)
- [Como funciona, em 30 segundos](#como-funciona-em-30-segundos)
- [Tecnologias](#tecnologias)
- [Como rodar (passo a passo)](#como-rodar-passo-a-passo)
- [Como usar](#como-usar)
- [Comandos de terminal](#comandos-de-terminal)
- [Resultados](#resultados)
- [Estrutura do projeto](#estrutura-do-projeto)
- [Documentação](#documentação)
- [Rastreabilidade dos requisitos](#rastreabilidade-dos-requisitos)
- [Limitações](#limitações)
- [Problemas comuns](#problemas-comuns)

---

## O que o projeto faz

- **Dois canvas lado a lado**: a imagem da webcam à esquerda e uma lousa branca à direita.
- **Desenho por pinça**: com polegar e indicador encostados, a "caneta" encosta na lousa; separando os dedos, ela levanta.
- **Palpite em tempo real**: a cada 100 ms, a rede olha o desenho **ainda incompleto** e mostra a forma mais provável e as **probabilidades das três classes** em barras.
- **Mouse e toque** funcionam sempre, com ou sem câmera.
- **Limpar** e **desfazer**, indicador de pinça ativa, nível de confiança e o card **"o que a rede vê"** (a imagem 28×28 que entra na rede).
- **Modo desafio**: o app pede uma forma, você desenha e ele diz se acertou e **com quanto % do traço** o palpite ficou certo.
- **Treino e avaliação no terminal**, reproduzíveis por semente, com relatórios em CSV, Markdown, JSON e gráficos SVG.
- **Modelo pré-treinado incluído** ([models/shape-mlp.json](models/shape-mlp.json)): o app funciona sem treinar nada.

## Como funciona, em 30 segundos

```
 webcam ──► MediaPipe ──► 21 pontos da mão ──► pinça? ──► traço na lousa ◄── mouse / toque
                                                               │
                                       a cada 100 ms, se mudou │
                                                               ▼
             imagem 28×28 ◄── preprocess (o MESMO do treino) ◄─┘
                  │
                  ▼
     rede neural 784 → 128 → 64 → 3 ──► [círculo 2% · quadrado 5% · triângulo 93%]
```

1. **A câmera** filma a mão; o **MediaPipe** encontra 21 pontos (punho, juntas, pontas dos dedos).
2. **A pinça** é detectada pela distância entre as pontas do polegar e do indicador, dividida pelo tamanho da mão (assim funciona perto ou longe da câmera). Para não "piscar", ela liga num limiar e só desliga num limiar maior (histerese).
3. **A lousa** guarda o desenho como uma lista de pontos.
4. **O pré-processamento** recorta o desenho, centraliza, ajusta o tamanho sem distorcer e o transforma numa imagem de 28×28 pixels.
5. **A rede neural** recebe os 784 pixels e devolve três probabilidades.

O fluxo completo, com diagrama, está em [docs/PIPELINE.md](docs/PIPELINE.md).

**De onde vêm os dados de treino?** De um **gerador** que desenha formas como uma pessoa desenharia: tortas, giradas, esticadas, com cantos arredondados, começando em qualquer ponto, nos dois sentidos, com tremor e às vezes sem fechar. Para a rede aprender a dar palpites **antes** do fim, ela também treina com desenhos **pela metade**. Detalhes em [docs/DATASET.md](docs/DATASET.md).

## Tecnologias

| Tecnologia | Para quê |
|---|---|
| [TypeScript](https://www.typescriptlang.org/) | Todo o código: rede neural, autograd, treino, gerador, interface e linha de comando. |
| [Bun](https://bun.sh) 1.4.5 | Roda o TypeScript sem compilar à mão; é também o servidor local, o empacotador da página e o executor de testes. |
| HTML5 Canvas 2D | Imagem da câmera, lousa e prévia 28×28. |
| HTML + CSS puros | Interface, sem framework. |
| [MediaPipe Tasks Vision](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker) 0.10.14 | **Só** os pontos da mão. Carregado da internet quando a câmera é ativada; não faz parte do modelo. |

**Nenhuma dependência instalada**: não há `npm install` nem `node_modules`. O autograd, as camadas e o otimizador AdamW vieram de um projeto anterior de estudo (D4, um mini-transformer escrito do zero).

## Como rodar (passo a passo)

### 1. Instale o Bun (só na primeira vez)

O Bun é o único programa necessário. Abra o terminal:

- **Windows**: aperte `Win`, digite **PowerShell** e abra.
- **macOS**: abra o app **Terminal**.
- **Linux**: abra o terminal da sua distribuição.

Cole o comando do seu sistema e aperte Enter:

**Windows (PowerShell)**
```powershell
powershell -c "irm bun.sh/install.ps1 | iex"
```

**macOS ou Linux**
```bash
curl -fsSL https://bun.sh/install | bash
```

**Feche o terminal e abra de novo.** Depois confira:

```bash
bun --version
```

Se aparecer um número (por exemplo, `1.4.5`), deu certo.

### 2. Abra a pasta do projeto no terminal

Use `cd` com o caminho da pasta. As aspas são necessárias se o caminho tiver espaços:

```powershell
cd "C:\Users\SeuUsuario\Documentos\MD5_CAPSTONE_FINAL"
```

> Dica no Windows: no Explorador de Arquivos, abra a pasta do projeto, clique na barra de endereço, digite `powershell` e aperte Enter. O terminal abre na pasta certa.

### 3. Inicie o app

```bash
bun start
```

Vai aparecer `Hand Drawing Shape Guesser rodando em http://localhost:3000/`.

### 4. Abra no navegador

Acesse **http://localhost:3000** no Chrome, Edge ou Firefox. Use exatamente `localhost`: o navegador só libera a câmera em `localhost` ou `https`.

Para encerrar, volte ao terminal e aperte `Ctrl + C`.

> Não precisa treinar antes: o modelo treinado já vem na pasta `models/`.

## Como usar

### Com a câmera

1. Clique em **Ativar câmera** e permita o acesso quando o navegador perguntar.
2. Na primeira vez, espere alguns segundos: o detector de mãos é baixado (precisa de internet).
3. Mostre a mão. Um "esqueleto" aparece sobre o vídeo, e uma bolinha marca o ponto entre polegar e indicador.
4. **Junte polegar e indicador** (pinça): a bolinha fica verde e o indicador mostra "Pinça ativa". Mova a mão para desenhar.
5. **Separe os dedos** para levantar a caneta.
6. Desenhe dentro do **retângulo tracejado**: ele corresponde à lousa inteira.

Se a pinça ligar ou desligar fora de hora, ajuste a **Sensibilidade da pinça**. A razão atual entre polegar–indicador e o tamanho da mão aparece logo abaixo: com a mão aberta ela fica alta e, na pinça, baixa.

### Com o mouse ou o dedo

Clique e arraste na lousa (ou arraste o dedo, numa tela de toque). Funciona sempre, até com a câmera ligada.

### O painel

| Elemento | O que mostra |
|---|---|
| **Palpite da rede** | A forma mais provável. Com "?" e "ainda incerto" quando a confiança está abaixo de 60%. |
| **Barras** | A probabilidade de cada forma (somam 100%). |
| **O que a rede vê** | A imagem 28×28 que entrou na rede, a quantidade de tinta, o tempo de inferência e o total de palpites. |
| **Limpar** (`C`) / **Desfazer** (`Z`) | Apaga tudo / apaga o último traço. |
| **Desafio** | Clique em **Novo desafio**, desenhe a forma pedida e clique em **Conferir** (ou `Enter`). O placar acumula. |

## Comandos de terminal

| Comando | O que faz | Tempo aproximado |
|---|---|---|
| `bun start` | Abre o app em http://localhost:3000. | instantâneo |
| `bun run generate` | Gera os conjuntos de treino, validação, teste e estresse, mostra as impressões digitais e exporta amostras em `data/`. | ~8 s |
| `bun run train` | Treina a rede do zero e salva `models/shape-mlp.json` (substitui o modelo incluído). | ~2,5 min |
| `bun run evaluate` | Avalia o modelo no conjunto de teste: acurácias, matriz de confusão, precisão/recall e curva por % do desenho. | ~20 s |
| `bun run ablation` | Experimento: treina 5 variantes para medir o efeito de cada decisão. | ~9 min |
| `bun test` | Roda os 39 testes automatizados. | ~2 s |

Opções vão depois de `--`:

```bash
bun run train -- --seed 7 --hidden 64,32 --epochs 30
bun run train -- --no-partial --out models/sem-parciais.json
bun run evaluate -- --model models/sem-parciais.json
```

Use `--help` em qualquer comando para ver todas as opções. Relatórios e logs vão para `reports/` (ignorada pelo git); as saídas oficiais estão copiadas em [docs/evidencias/](docs/evidencias/).

## Resultados

Números da execução oficial (`bun run train` e `bun run evaluate`, semente 1), em [docs/evidencias/](docs/evidencias/).

**Treino**: 60.000 imagens, melhor época **5** de 10 (parada antecipada após 5 épocas sem melhora na validação), ~2,5 min num notebook, 108.931 parâmetros.

| Conjunto | Desenho completo | Média de 30% a 100% do desenho |
|---|---|---|
| Treino | 100,0% | 98,8% |
| Validação | 100,0% | 97,8% |
| **Teste** (3.000 formas inéditas) | **100,0%** | **97,9%** |
| Estresse (variação além da vista no treino) | 86,3% | 83,9% |

**Quando a rede acerta?** Acurácia de teste conforme a parte do desenho já feita:

| Desenho feito | 30% | 40% | 50% | 60% | 70% | 80% | 90% | 100% |
|---|---|---|---|---|---|---|---|---|
| **Rede treinada** | **92,7%** | **95,7%** | **97,2%** | **98,5%** | **99,5%** | **99,9%** | **100%** | **100%** |
| Sem rede (centroide) | 36,7% | 40,9% | 51,8% | 70,0% | 84,5% | 87,4% | 88,8% | 88,8% |
| Chute aleatório | 33,3% | 33,3% | 33,3% | 33,3% | 33,3% | 33,3% | 33,3% | 33,3% |

Com só **30% do traço**, a rede acerta 92,7% das vezes; a partir de 70%, mais de 99%.

![Curva de acurácia por % do desenho](docs/evidencias/avaliacao.svg)

**Matriz de confusão** (teste, desenhos completos): 1.000 de 1.000 acertos em cada classe; precisão, recall e F1 de 100% nas três.

**Ablação** (o que cada decisão vale; detalhes em [docs/TREINO.md](docs/TREINO.md#ablação)):

| Variante | Teste, desenho completo | Teste, 30% do desenho | Estresse |
|---|---|---|---|
| **Padrão** (MLP + traços parciais) | **100,0%** | **92,7%** | **86,3%** |
| Treinada só com desenhos completos | 100,0% | 38,1% | 84,1% |
| Sem camada oculta (regressão logística) | 98,3% | 61,8% | 71,9% |
| Padrão com sementes 2 e 3 | 100,0% / 100,0% | 91,9% / 93,0% | 84,1% / 87,8% |

Treinar com desenhos pela metade é o que permite o palpite antecipado: sem isso, a rede acerta o desenho completo, mas com 30% do traço quase chuta.

> **Leia com cuidado:** os 100% são em desenhos **sintéticos**, gerados pelo mesmo processo do treino. Em desenhos que fogem do padrão (conjunto de estresse) a acurácia cai para 86%. A acurácia com desenhos reais feitos com a pinça depende do roteiro de validação humana ([docs/VALIDACAO.md](docs/VALIDACAO.md)). Ver [Limitações](#limitações).

## Estrutura do projeto

```
MD5_CAPSTONE_FINAL/
├── server.ts              servidor local (Bun.serve + HTML import)
├── index.html, styles.css interface
├── src/
│   ├── core/              núcleo de ML (roda no Bun e no navegador)
│   │   ├── tensor.ts      autograd (herdado do D4)
│   │   ├── ops.ts         linear, relu, crossEntropy, softmax
│   │   ├── optim.ts       AdamW (herdado do D4)
│   │   ├── params.ts      todos os pesos num único Float32Array
│   │   ├── rng.ts         gerador aleatório com semente
│   │   ├── preprocess.ts  traços → imagem 28×28 (único, treino e lousa)
│   │   ├── model.ts       MLP 784→128→64→3, salvar/carregar
│   │   └── classes.ts     as 3 classes
│   ├── data/              gerador de traços, splits por semente, PNG
│   ├── train/             laço de treino, métricas, avaliação
│   ├── app/               câmera, pinça, lousa, palpite, desafio
│   └── cli/               generate, train, evaluate, ablation
├── tests/                 39 testes (bun test)
├── models/shape-mlp.json  modelo treinado (versionado)
├── data/                  amostras do dataset e manifesto
└── docs/                  documentação e evidências
```

## Documentação

| Documento | Conteúdo |
|---|---|
| [docs/SPEC.md](docs/SPEC.md) | Requisitos, critérios de aceitação e rastreabilidade requisito → código → evidência. |
| [docs/PIPELINE.md](docs/PIPELINE.md) | O fluxo webcam → lousa → preprocess → predict, com diagrama. |
| [docs/ARQUITETURA.md](docs/ARQUITETURA.md) | Módulos, decisões de projeto e alternativas descartadas. |
| [docs/DATASET.md](docs/DATASET.md) | Gerador, faixas de variação, splits, reprodutibilidade e amostras. |
| [docs/TREINO.md](docs/TREINO.md) | Hiperparâmetros, curvas, métricas reais e ablação. |
| [docs/VALIDACAO.md](docs/VALIDACAO.md) | Testes automáticos e roteiro de validação humana a preencher. |
| [docs/LIMITACOES.md](docs/LIMITACOES.md) | O que o projeto não garante, e o que melhoraria. |
| [docs/DESENVOLVIMENTO.md](docs/DESENVOLVIMENTO.md) | Histórico das iterações e erros corrigidos. |
| [docs/evidencias/](docs/evidencias/) | Saídas reais de todos os comandos. |

## Rastreabilidade dos requisitos

| Requisito | Onde está implementado | Evidência |
|---|---|---|
| Dois canvas: webcam à esquerda, lousa à direita | [index.html](index.html) | [captura](docs/evidencias/app-triangulo-50.jpg) |
| Desenho por pinça | [src/app/pinch.ts](src/app/pinch.ts), [src/app/hand.ts](src/app/hand.ts) | testes em [tests/app.test.ts](tests/app.test.ts); webcam real no [roteiro humano](docs/VALIDACAO.md#3-validação-humana-roteiro-a-preencher) |
| Fallback de mouse/toque | [src/app/main.ts](src/app/main.ts) | [VALIDACAO.md §2](docs/VALIDACAO.md#verificação-da-interface-no-navegador-interno) |
| Classificador treinado do zero, sem framework de ML | [src/core/](src/core/), [src/train/trainer.ts](src/train/trainer.ts) | teste de gradiente; [package.json](package.json) sem dependências |
| Inferência em tempo real com probabilidades | [src/app/guesser.ts](src/app/guesser.ts) | [curva por % do desenho](docs/evidencias/avaliacao.md) |
| Dataset/gerador com train / val / test | [src/data/](src/data/) | [DATASET.md](docs/DATASET.md), [manifesto.json](data/manifesto.json) |
| Treino reproduzível e com métricas | [src/cli/train.ts](src/cli/train.ts), [src/cli/evaluate.ts](src/cli/evaluate.ts) | [treino-epocas.csv](docs/evidencias/treino-epocas.csv), [avaliacao.md](docs/evidencias/avaliacao.md) |
| Modelo treinado versionado | [models/shape-mlp.json](models/shape-mlp.json) | teste "modelo versionado" |

A tabela completa, com critérios de aceitação, está em [docs/SPEC.md](docs/SPEC.md#4-critérios-de-aceitação-e-rastreabilidade).

## Limitações

- **Dados sintéticos**: os 100% de teste medem o aprendizado da distribuição do gerador, não de qualquer desenho humano. No conjunto de estresse a acurácia é 86%.
- **Sem classe "outro"**: um rabisco qualquer sempre recebe uma das três formas.
- **Começo do traço**: uma reta sozinha não diz se vai virar quadrado ou triângulo; a confiança no início deve ser lida com cuidado.
- **Pinça não calibrada com muitas pessoas**: os limiares são ajustáveis no painel. A pinça com webcam real não pôde ser testada no ambiente de desenvolvimento (sem câmera).
- **MediaPipe precisa de internet** na primeira ativação da câmera.

Lista completa e honesta em [docs/LIMITACOES.md](docs/LIMITACOES.md).

## Problemas comuns

| Problema | Solução |
|---|---|
| `bun` não é reconhecido como comando | Feche e abra o terminal depois de instalar. No Windows, se continuar, reinicie o computador. |
| "Permissão da câmera negada" | Clique no cadeado à esquerda do endereço, permita a **Câmera** e recarregue a página. |
| "O navegador só libera a câmera em https ou em http://localhost" | Abra por **http://localhost:3000**, não pelo IP (por exemplo, `192.168.x.x`). O `getUserMedia` exige contexto seguro. |
| "Nenhuma câmera encontrada" | Confira se a webcam está conectada e se outro app (Teams, Zoom, OBS) não está usando a câmera. |
| "Não foi possível carregar o detector de mãos" | O MediaPipe vem da internet na primeira vez. Confira a conexão ou se algum bloqueador de conteúdo impede `cdn.jsdelivr.net` e `storage.googleapis.com`. |
| A mão aparece, mas a pinça não liga | Diminua a distância entre os dedos ou aumente a **Sensibilidade da pinça**; veja o valor da razão no painel. |
| A pinça liga sozinha | Diminua a sensibilidade; melhore a iluminação. |
| O traço sai tremido | Mova a mão mais devagar; a suavização já filtra o tremor fino. |
| Porta 3000 ocupada | `$env:PORT=8080; bun start` (PowerShell) ou `PORT=8080 bun start` (macOS/Linux), e abra http://localhost:8080. |
| "Erro ao carregar o modelo" | O arquivo `models/shape-mlp.json` sumiu ou foi alterado. Restaure-o pelo git ou rode `bun run train`. |
