# Pipeline: webcam → lousa → preprocess → predict

Este documento segue um desenho do começo ao fim: da mão na frente da câmera até as barras de probabilidade na tela. Cada etapa aponta o arquivo onde ela está implementada.

## Visão geral

```mermaid
flowchart LR
    subgraph Entrada
        CAM[Webcam<br/>getUserMedia 640×480]
        MOUSE[Mouse / toque<br/>pointer events]
    end
    subgraph Externo["Fora do núcleo de ML"]
        MP[MediaPipe HandLandmarker<br/>21 pontos da mão]
    end
    subgraph App["src/app"]
        PINCH[Pinça<br/>razão + histerese]
        EMA[Suavização EMA<br/>+ espelho + mapeamento]
        BOARD[Lousa<br/>lista de traços]
        THROTTLE[Throttle<br/>≤ 1 palpite / 100 ms]
    end
    subgraph Core["src/core (núcleo próprio)"]
        PRE[preprocess<br/>bbox → escala → 28×28]
        MLP[MLP 784→128→64→3<br/>pesos próprios]
        SOFT[softmax]
    end
    UI[Barras de probabilidade<br/>palpite + confiança]

    CAM --> MP --> PINCH --> EMA --> BOARD
    MOUSE --> BOARD
    BOARD --> THROTTLE --> PRE --> MLP --> SOFT --> UI
```

Versão em texto, para quem lê no terminal:

```
 webcam ──► MediaPipe ──► 21 pontos ──► pinça? ──► ponto suavizado ──┐
 (vídeo)    (externo)      da mão       (histerese)  (EMA, espelho)  │
                                                                     ▼
 mouse / toque ───────────────────────────────────────────────► LOUSA (traços vetoriais)
                                                                     │  a cada ≤ 100 ms, se mudou
                                                                     ▼
                     preprocess (MESMA função do treino) ──► imagem 28×28 em [0, 1]
                                                                     │
                                                                     ▼
                        MLP 784 → 128 → 64 → 3 ──► softmax ──► [p(círculo), p(quadrado), p(triângulo)]
                                                                     │
                                                                     ▼
                                       barras · palpite · confiança · "o que a rede vê"
```

## Etapa 1: webcam

- `navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 } })` em [src/app/main.ts](../src/app/main.ts).
- O navegador só libera a câmera em **contexto seguro**: `https://` ou `http://localhost`. Por isso o app roda em `http://localhost:3000`.
- A câmera só é pedida quando a pessoa clica em **Ativar câmera** (consentimento explícito). Se a permissão for negada, se não houver câmera ou se o detector não carregar, a tela explica o motivo e o desenho continua pelo mouse.

## Etapa 2: pontos da mão (MediaPipe, fora do núcleo)

- [src/app/hand.ts](../src/app/hand.ts) carrega o **MediaPipe Tasks Vision 0.10.14** do CDN jsDelivr e o modelo `hand_landmarker.task` do Google Storage, na primeira vez que a câmera é ativada.
- A cada quadro, `detectForVideo` devolve os **21 pontos** da mão (coordenadas normalizadas 0..1).
- Tenta a GPU (WebGL); se não der, usa a CPU.
- **O MediaPipe só diz onde estão os dedos.** Ele não sabe nada de formas. O classificador que decide "círculo, quadrado ou triângulo" é 100% próprio (etapas 5 e 6).

## Etapa 3: da mão ao traço

Implementado em [src/app/pinch.ts](../src/app/pinch.ts) (lógica pura, com testes) e ligado em `handFrame()` de [main.ts](../src/app/main.ts).

| Passo | Como | Por quê |
|---|---|---|
| Razão da pinça | `dist(polegar, indicador) / dist(punho, base do dedo médio)` | Independe da distância da mão até a câmera. |
| Histerese | Liga com razão < 0,30 por 2 quadros seguidos; só solta com razão > 0,45 | Evita que o traço "pisque" perto do limiar. O limiar é ajustável no painel (Sensibilidade). |
| Ponto de desenho | Meio do caminho entre as pontas do polegar e do indicador | É onde a pessoa "segura a caneta". |
| Espelho | `x → 1 − x` | A imagem funciona como um espelho: mover a mão para a direita move o cursor para a direita. |
| Região útil | Os 12% de cada borda da câmera são descartados e o centro é ampliado para a lousa inteira | A mão quase nunca alcança a borda da imagem. A região aparece tracejada sobre o vídeo. |
| Suavização | Média móvel exponencial, `p ← p + 0,5·(novo − p)` | Tira o tremido da detecção sem atrasar demais. |
| Fim do traço | Pinça solta, ou mão sumida por 5 quadros seguidos | Tolera falhas curtas do rastreamento sem cortar o traço. |

Com o mouse ou o toque o caminho é direto: `pointerdown` começa um traço, `pointermove` adiciona pontos, `pointerup` termina.

## Etapa 4: lousa (estado vetorial)

- [src/app/board.ts](../src/app/board.ts) guarda o desenho como **lista de traços**, e cada traço como lista de pontos `{x, y}` em pixels da lousa (640×480).
- Pontos a menos de 1,5 px do anterior são ignorados (mão parada não acumula pontos).
- **Desfazer** remove o último traço; **Limpar** apaga tudo. Cada alteração incrementa `version`.
- O canvas da lousa é só visualização. O classificador recebe os **traços**, não os pixels da tela. Assim a espessura do pincel na tela e o tamanho do canvas não influenciam a previsão.

## Etapa 5: preprocess (idêntico ao treino)

[src/core/preprocess.ts](../src/core/preprocess.ts) é a **única** implementação do pré-processamento. O gerador de dataset e a lousa chamam a mesma função `preprocess(drawing)`.

1. **Caixa envolvente** de todos os pontos de todos os traços.
2. **Escala**: o maior lado da caixa passa a medir 22 px, mantendo a proporção (um retângulo largo continua largo).
3. **Centralização**: o centro da caixa vai para o centro da grade 28×28 (margem de 3 px).
4. **Rasterização**: cada segmento vira uma "cápsula" de raio 0,9 px com antisserrilhado; cruzamentos usam o máximo, sem passar de 1.
5. **Normalização**: valores em [0, 1] (0 = fundo, 1 = tinta).

O resultado aparece ao vivo no card **"O que a rede vê"**, ampliado de 28×28 para 112×112.

## Etapa 6: predict

- [src/app/guesser.ts](../src/app/guesser.ts) decide **quando** rodar:
  - só se o desenho mudou (`version`);
  - no máximo a cada **100 ms** durante o traço;
  - imediatamente ao fim de cada traço;
  - só se houver pelo menos **40 px** de tinta (antes disso não há o que adivinhar).
- [src/core/model.ts](../src/core/model.ts) → `predict(pixels)`: três camadas densas com ReLU, sem autograd, e `softmax` no fim. Na lousa, a inferência leva bem menos de 1 ms (o valor aparece no card "O que a rede vê").
- As mesmas contas do caminho de treino (`forward`), conferidas por teste automatizado.

## Etapa 7: interface

- **Palpite**: a classe mais provável, na cor da classe. Abaixo de 60% de confiança aparece com "?" e o aviso "ainda incerto".
- **Barras**: as três probabilidades, que somam 100%.
- **Indicador de pinça**: bolinha verde quando a pinça está ativa, e a razão atual polegar–indicador.
- **Desafio**: pede uma forma, registra cada palpite com a tinta acumulada e, ao conferir, mostra a partir de que % do traço o palpite ficou certo e não mudou mais.

## O mesmo pipeline no treino

```
semente ──► gerador de traços ──► truncate(f) ──► preprocess ──► imagem 28×28 ──► MLP ──► loss ──► backprop (autograd)
 (seeds.ts)    (shapes.ts)        (traço parcial)  (o MESMO)                         (forward)
```

A diferença entre treino e inferência é só a origem dos traços: no treino eles vêm do gerador sintético; na lousa, da mão ou do mouse. Do `preprocess` em diante o caminho é igual.
