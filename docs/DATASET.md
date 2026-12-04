# Dataset

O projeto não usa um dataset baixado: ele tem um **gerador sintético de traços**, determinístico por semente. Rodar `bun run generate` recria exatamente os mesmos conjuntos em qualquer máquina, e a impressão digital de cada conjunto prova isso.

## Por que sintético

- Não existe um dataset público de "formas desenhadas no ar com pinça".
- Coletar e rotular centenas de desenhos reais não cabia no escopo do módulo.
- Com um gerador, dá para controlar exatamente **o que varia** e medir a robustez a variações maiores do que as do treino (conjunto de estresse).

A contrapartida está em [LIMITACOES.md](LIMITACOES.md): desenhos reais podem ter vícios que o gerador não imita.

## Como uma forma é gerada

Código: [src/data/shapes.ts](../src/data/shapes.ts). Cada forma nasce como um contorno ideal fechado e passa por esta sequência, toda sorteada por um `Rng` com semente:

| Etapa | O que faz | Faixa (treino / val / teste) |
|---|---|---|
| Contorno ideal | Círculo; quadrado com cantos arredondados; triângulo com vértices sorteados (ângulo interno mínimo de 25°) e cantos arredondados | arredondamento 0–35% da aresta (quadrado), 0–18% (triângulo) |
| Início do traço | Ponto de partida em qualquer lugar do contorno | 0–100% do perímetro |
| Sentido | Horário ou anti-horário | 50% / 50% |
| Fechamento | O traço termina antes do ponto inicial (abertura) ou passa dele (sobreposição) | −7% a +9% do perímetro |
| Proporção | Elipses e retângulos | círculo 0,75–1,33; quadrado 0,70–1,40 |
| Rotação | Giro da forma | quadrado ±35°; círculo e triângulo, qualquer ângulo |
| Inclinação | Cisalhamento | ±0,12 |
| Tamanho e posição | Em uma lousa de 640×480 | diâmetro de 70 a 260 px |
| Tremor | Soma de 3 senoides de baixa frequência ao longo do traço | amplitude 0–3,5% do tamanho |
| Ruído por ponto | Ruído gaussiano em cada ponto capturado | 0–0,8% do tamanho |
| Velocidade da mão | Reamostragem com espaçamento variável (acelera e freia) | 28 a 110 pontos por forma |
| Pinça que falha | O desenho vira 2 traços, com uma pequena falha | 12% das formas |

Todas as faixas estão em `GENERATOR` e são gravadas em [data/manifesto.json](../data/manifesto.json).

### Traço parcial

`truncate(desenho, f)` devolve a primeira fração `f` do desenho, medida pelo **comprimento da tinta** e respeitando a ordem dos traços. É o que a lousa mostra quando a pessoa desenhou `f` da forma.

## Conjuntos (splits)

Código: [src/data/seeds.ts](../src/data/seeds.ts) e [src/data/dataset.ts](../src/data/dataset.ts).

A forma `i` de um conjunto vem da semente `BASE + i`, e a classe é `["circulo", "quadrado", "triangulo"][i % 3]`. As faixas de semente não se sobrepõem, então nenhuma forma do teste aparece no treino. Um teste automatizado confere isso.

| Conjunto | Faixa de sementes | Formas | Imagens 28×28 | Como é usado |
|---|---|---|---|---|
| **Treino** | 1.000.000 … 1.059.999 | 60.000 | 60.000 | Backpropagation. 30% das formas completas; 70% cortadas numa fração sorteada entre 20% e 100%. |
| **Validação** | 2.000.000 … 2.001.199 | 1.200 | 9.600 | Escolha da melhor época e early stopping. Cada forma em 8 frações: 30%, 40%, …, 100%. |
| **Teste** | 3.000.000 … 3.002.999 | 3.000 | 24.000 | Só na avaliação final. Mesmas 8 frações. |
| **Estresse** | 4.000.000 … 4.001.499 | 1.500 | 12.000 | Só na avaliação. Mesmas 8 frações, com variação **fora** da faixa do treino. |

Todos os conjuntos são balanceados: um terço de cada classe.

### Conjunto de estresse

Usa `GENERATOR_STRESS`, com variação mais agressiva do que a vista no treino:

| Parâmetro | Treino | Estresse |
|---|---|---|
| Tremor | 0–3,5% | 3–6% |
| Ruído por ponto | 0–0,8% | 0,6–1,5% |
| Fechamento | −7% a +9% | −15% a +15% |
| Proporção | 0,70–1,40 | 0,60–1,66 |
| Rotação do quadrado | ±35° | ±45° (inclui o "losango") |
| Inclinação | ±0,12 | ±0,20 |
| Pontos por forma | 28–110 | 16–110 |
| Traço quebrado | 12% | 30% |

Ele mede quanto o modelo se degrada quando o desenho foge do que ele aprendeu, uma aproximação do que acontece com desenhos reais mais tremidos.

## Reprodutibilidade

`bun run generate` imprime a impressão digital (FNV-1a dos pixels e dos rótulos) de cada conjunto. Execução oficial ([evidencias/dataset-console.txt](evidencias/dataset-console.txt)):

| Conjunto | Impressão digital |
|---|---|
| Treino | `f1dae75a-1014e125` |
| Validação | `d6f1f012-a31c8645` |
| Teste | `66c08640-b2ec0305` |
| Estresse | `63f43c2b-a2ec7865` |

O treino grava as impressões digitais de treino e validação dentro do arquivo do modelo (`training.dataset.fingerprints`). Assim, dá para saber com que dados exatos o modelo foi treinado.

## Amostras para inspeção

`bun run generate` também exporta:

- [data/amostras.png](../data/amostras.png): 3 formas de teste por classe (linhas: círculos, quadrados, triângulos) em 8 frações do traço (colunas: 30% → 100%). É exatamente a imagem 28×28 que a rede recebe, ampliada 3×.
- [data/amostras-estresse.png](../data/amostras-estresse.png): o mesmo, para o conjunto de estresse.
- [data/amostras.json](../data/amostras.json): os traços vetoriais (pontos x, y em px da lousa) de 15 formas de cada conjunto, com a semente e a classe.
- [data/manifesto.json](../data/manifesto.json): faixas do gerador, tamanhos, sementes e impressões digitais.

![Amostras de teste: o que a rede vê em cada fração do traço](../data/amostras.png)

*Linhas 1–3: círculos; 4–6: quadrados; 7–9: triângulos. Colunas: 30%, 40%, …, 100% do traço.*

O dataset completo **não é versionado** (seriam ~190 MB de imagens de treino): o gerador e as sementes são o dataset. Para recriar, rode `bun run generate` (cerca de 8 s).
