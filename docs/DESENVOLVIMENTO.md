# Histórico de desenvolvimento

O projeto seguiu o mesmo ciclo do D4_invencible IA:

```
spec ──► implementação (com agente de código) ──► validação (testes, métricas, inspeção visual, navegador) ──► correção ──► spec atualizada
```

Nenhuma etapa foi aceita só porque "funciona": cada uma foi conferida com teste automatizado, número medido ou inspeção da saída. Abaixo, as iterações e os problemas encontrados no caminho.

---

## Iteração 1: núcleo de ML reaproveitado do D4

**Objetivo**
- Classificador treinado do zero, sem framework de ML.

**Feito**
- Do D4 vieram o `Tensor` com autograd, `linear`, `relu`, `crossEntropy`, o `ParamStore` e o AdamW.
- Saiu tudo o que era do transformer: atenção causal, embedding, layerNorm, tokenizer, KV cache e workers.
- Novo `ShapeMLP` com dois caminhos: `forward` (treino, com autograd, em lote) e `predict` (inferência, laços simples).

**Verificação**
- Teste de gradiente por diferenças finitas: o gradiente analítico do MLP bate com o numérico (erro relativo < 5%).
- Teste de equivalência: `forward` e `predict` dão os mesmos logits.

---

## Iteração 2: pré-processamento único e gerador de traços

**Objetivo**
- Uma única função de pré-processamento, usada no treino e na lousa.
- Gerador sintético com rotação, escala, posição, tremor, cantos arredondados, início e sentido do traço variados, e traços parciais.

**Feito**
- `preprocess(drawing)`: bounding box → escala com proporção → centraliza → rasteriza 28×28.
- Gerador com contornos ideais, transformação afim, tremor, ruído, reamostragem com velocidade variável e traço quebrado em dois.
- `bun run generate` exporta uma grade PNG com o que a rede vê.

**Problema encontrado: tremor exagerado**

A primeira grade de amostras mostrou que o gerador estava ruim:

| Sintoma na grade | Causa | Correção |
|---|---|---|
| Círculos com cara de heptágono | Tremor com frequências de até 12 ciclos por volta | Frequências baixas (1 a 6 ciclos) e amplitude caindo com a frequência |
| Triângulos irreconhecíveis | Amplitude do tremor de até 7% do tamanho | Amplitude máxima de 3,5%; ruído por ponto de 1,2% para 0,8% |

O tremor forte não foi descartado: ele virou o **conjunto de estresse** (`GENERATOR_STRESS`), usado só para medir robustez fora da faixa de treino.

**Lição**: olhar as amostras antes de treinar. A acurácia teria ficado alta do mesmo jeito, porque treino e teste viriam do mesmo gerador ruim.

---

## Iteração 3: primeiro treino e métricas

**Feito**
- `bun run train`: mini-lotes com semente, AdamW com cosseno, CSV por época, seleção de checkpoint e early stopping.
- `bun run evaluate`: acurácia por conjunto, matriz de confusão, precisão/recall/F1, curva por % do desenho, baseline de centroide e conjunto de estresse.

**Resultado da primeira versão** (24.000 amostras de treino, seleção pela acurácia de validação):

| Época | Loss de treino | Loss de validação | Acurácia de validação (30–100%) |
|---|---|---|---|
| 3 (escolhida) | 0,0634 | 0,0839 | 97,2% |
| 9 (parada) | 0,0301 | 0,1120 | 96,8% |

**Problema encontrado: overfitting cedo.** A loss de treino seguia caindo, mas a de validação subia a partir da época 3. Com 24 mil imagens, a rede começava a decorar o treino.

---

## Iteração 4: mais dados e seleção pela loss

**Experimento 1: 60.000 amostras de treino** (o gerador é barato: 60 mil imagens em ~7 s).

| Seleção | Época escolhida | Acurácia de validação (30–100%) | Loss de validação |
|---|---|---|---|
| Pela acurácia | 20 | 98,2% | 0,1054 |
| **Pela loss** | **5** | **97,8%** | **0,0616** |

Mais dados ajudaram. Mas, selecionando pela acurácia, a época escolhida (20) tinha loss de validação 70% maior que a da época 5. Ou seja, a rede acertava um pouco mais, porém com **confiança exagerada nos erros**, justamente nos desenhos parciais ambíguos.

**Decisão**: selecionar o checkpoint e parar o treino pela **loss de validação**. A interface mostra as probabilidades, então elas precisam ser confiáveis. A diferença de acurácia (0,4 ponto percentual) é pequena, e uma loss cerca de 40% menor vale mais para a experiência de uso.

**Configuração final**: 60.000 amostras, até 20 épocas, paciência 5, seleção pela loss. Detalhes em [TREINO.md](TREINO.md).

**Reprodutibilidade conferida**: duas execuções de `bun run train` com a semente padrão deram exatamente o mesmo histórico, época a época, e o mesmo checksum de pesos ([evidencias/](evidencias/)).

---

## Iteração 5: interface

**Feito**
- Dois canvas lado a lado: câmera à esquerda, lousa branca à direita.
- MediaPipe via CDN para os pontos da mão; pinça com histerese, suavização EMA, espelho e região útil.
- Mouse e toque sempre ativos, com ou sem câmera.
- Palpite a cada ≤ 100 ms, barras de probabilidade, confiança, card "o que a rede vê", desfazer, limpar, sensibilidade da pinça e modo desafio.

**Verificação no navegador interno** (sem câmera disponível):
- A página abre, carrega o modelo e mostra os dois canvas.
- Ao clicar em **Ativar câmera**, o navegador interno bloqueia a câmera: a tela mostra a mensagem de permissão negada e o status muda para "Sem câmera · modo mouse". O caminho de erro funcionou como planejado.
- Desenhos com o mouse (círculo, quadrado, triângulo, triângulo invertido e quadrado girado 45°): o palpite muda durante o traço e termina correto nos cinco casos.
- Desafio: 3 de 3 acertos; desfazer e tecla `C` funcionam.
- MediaPipe: carregado do CDN no console da página, criou o `HandLandmarker` e rodou a detecção num canvas preto (0 mãos), em ~1,8 s. Também foi conferido que o empacotador do Bun deixa esse `import()` para o navegador.

**Observação registrada como limitação**: no comecinho de um quadrado ou triângulo, quando só existe uma reta, a rede às vezes já aposta numa classe com confiança acima de 60%. Uma reta sozinha não diz nada sobre a forma; ver [LIMITACOES.md](LIMITACOES.md).

**Não verificado nesta etapa**: a pinça com webcam real. O navegador interno não dá acesso à câmera. Isso fica para o roteiro humano em [VALIDACAO.md](VALIDACAO.md).

---

## Iteração 6: avaliação final, ablação e documentação

- Avaliação oficial no conjunto de teste: 100% nos desenhos completos, 92,7% com 30% do traço, 86,3% no estresse ([TREINO.md](TREINO.md)).
- Ablação com 5 variantes. O achado principal: sem traços parciais no treino, a rede acerta os desenhos completos igualmente bem, mas com 30% do traço cai para 38,1%. Era exatamente o que justificava treinar com parciais, e agora está medido.
- **Problema encontrado: legenda do gráfico estourando.** Os SVGs gerados punham as legendas numa linha só, e com 4 séries a última saía da imagem. A legenda passou a ter duas colunas. Para as evidências ficarem consistentes, treino, avaliação e ablação foram rodados de novo; por serem determinísticos, deram os mesmos números e o mesmo checksum.
- **Arquivo indesejado**: apareceu um `package-lock.json` vazio, criado por uma ferramenta externa ao rodar o servidor. Foi apagado e entrou no `.gitignore`.
- Evidências copiadas para [docs/evidencias/](evidencias/).
- Documentação: README para leigos, SPEC com rastreabilidade, arquitetura, dataset, treino, pipeline, limitações e validação.
