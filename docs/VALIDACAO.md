# Validação

A validação tem duas partes:

1. **Automática**: testes e métricas que qualquer pessoa reproduz com os comandos abaixo.
2. **Humana**: alguém usa o app com a webcam e registra o resultado no roteiro da seção 3.

Uma não substitui a outra. Os números dizem quanto a rede acerta nos dados sintéticos; só uma pessoa desenhando no ar diz se a pinça, a lousa e o palpite funcionam na prática.

---

## 1. Testes automatizados (`bun test`)

39 testes em 3 arquivos, ~1,5 s. Saída oficial: [evidencias/testes-console.txt](evidencias/testes-console.txt).

| Arquivo | O que garante |
|---|---|
| [tests/core.test.ts](../tests/core.test.ts) | **Pré-processamento**: 784 valores em [0, 1]; invariância a posição e escala; proporção mantida; desenho centralizado; desenho vazio e ponto isolado não quebram. **Autograd**: gradiente analítico = diferenças finitas; `forward` (treino) = `predict` (inferência); softmax estável; contagem de parâmetros; mesma semente → mesmos pesos; salvar/carregar preserva pesos e recusa arquivo corrompido ou com outro pré-processamento. |
| [tests/data.test.ts](../tests/data.test.ts) | **Splits**: faixas de semente de treino, validação, teste e estresse não se sobrepõem; nenhuma semente de teste aparece no treino. **Gerador**: determinístico; classes balanceadas; pontos válidos; `truncate` corta pela fração da tinta; traços parciais presentes (e ausentes com `--no-partial`); 8 frações por forma no teste; impressão digital reproduzível. **Métricas**: acurácia, matriz de confusão, precisão/recall, curva por fração. **Treino**: reproduzível (mesmos pesos e histórico); a loss cai; devolve a melhor época. **Modelo versionado**: `models/shape-mlp.json` carrega e acerta ≥ 97% dos desenhos completos de teste. |
| [tests/app.test.ts](../tests/app.test.ts) | **Pinça**: razão normalizada pelo tamanho da mão; ponto entre polegar e indicador; histerese; um quadro isolado não liga a pinça; suavização EMA; espelho e mapeamento para a lousa. **Lousa**: traços, desfazer, limpar. **Palpite**: throttle de 100 ms; sem palpite com pouca tinta; probabilidades somam 1. **Desafio**: % do traço em que o palpite estabilizou; placar. |

## 2. Métricas e experimentos

```
bun run generate
bun run train
bun run evaluate
bun run ablation
```

| Verificação | Esperado | Obtido (03/12/2026) | Evidência |
|---|---|---|---|
| `bun test` | todos passando | 39 passando, 0 falhas | [testes-console.txt](evidencias/testes-console.txt) |
| Dataset reproduzível | mesmas impressões digitais | treino `f1dae75a-1014e125`, teste `66c08640-b2ec0305` em todas as execuções | [dataset-console.txt](evidencias/dataset-console.txt) |
| Treino reproduzível | mesma semente → mesmos pesos | 4 treinos com semente 1 (3 × `train` + variante A da ablação): histórico idêntico e checksum `c677ddc9` | [treino-console.txt](evidencias/treino-console.txt), [treino-reprodutibilidade-console.txt](evidencias/treino-reprodutibilidade-console.txt) |
| Acurácia de teste, desenho completo | ≥ 95% | **100,0%** (3.000 formas) | [avaliacao.md](evidencias/avaliacao.md) |
| Acurácia de teste, 30% do desenho | bem acima do acaso (33,3%) | **92,7%** | idem |
| Acurácia de teste, média de 30% a 100% | n/d | 97,9% | idem |
| Estresse (fora da faixa), desenho completo | n/d (robustez) | 86,3% | idem |
| Baseline sem rede (centroide), completo | referência | 88,8% | idem |
| Ablação | traços parciais e camada oculta ajudam | sem parciais: 38,1% com 30% do traço (padrão: 92,7%); sem camada oculta: 61,8%; sementes 2 e 3: 91,9% e 93,0% | [ablacao.md](evidencias/ablacao.md) |

### Verificação da interface no navegador interno

Feita por quem desenvolveu, no navegador embutido do ambiente de desenvolvimento, que **não dá acesso à câmera**.

| Item | Resultado |
|---|---|
| Página abre com os dois canvas (câmera à esquerda, lousa à direita) | OK |
| Modelo carrega (`108.931 pesos · ép. 5`) | OK |
| Ativar câmera sem permissão | OK: mensagem "Permissão da câmera negada…" e status "Sem câmera · modo mouse" |
| Círculo, quadrado, triângulo, triângulo invertido e quadrado a 45° com o mouse | OK: palpite final correto nos 5, mudando durante o traço |
| Triângulo com metade do traço | OK: "Triângulo", 99,8% ([captura](evidencias/app-triangulo-50.jpg)) |
| Desafio (3 rodadas) | OK: 3 de 3, com a % do traço em que estabilizou |
| Desfazer, Limpar e tecla `C` | OK |
| MediaPipe 0.10.14 carrega do CDN (sem câmera, num canvas preto) | OK: `HandLandmarker` criado e `detectForVideo` devolveu 0 mãos, em ~1,8 s |
| O empacotador do Bun deixa o `import()` do CDN para o navegador | OK: no bundle servido, a chamada cai no `import()` nativo |
| **Pinça com webcam real** | **Não verificado** (sem câmera no navegador interno): fica para o roteiro humano abaixo |

---

## 3. Validação humana (roteiro a preencher)

**Preparação**

1. Computador com webcam, Chrome ou Edge atualizado, internet (para baixar o MediaPipe na primeira vez).
2. Na pasta do projeto: `bun start`. Abra **http://localhost:3000** (localhost, não o IP).
3. Boa iluminação no rosto e na mão; fundo sem muita coisa; mão a cerca de 40–70 cm da câmera.

| # | Passo | Resultado esperado | OK? | Observação |
|---|---|---|---|---|
| H1 | Abrir a página. | Câmera (desligada) à esquerda, lousa branca à direita, status "Modelo carregado". | ☐ | |
| H2 | Desenhar um círculo com o mouse. | O palpite aparece durante o traço e termina em "Círculo"; as 3 barras somam 100%. | ☐ | |
| H3 | Clicar em **Ativar câmera** e permitir. | O vídeo aparece espelhado, com um retângulo tracejado; status "Câmera ativa". | ☐ | |
| H4 | Mostrar a mão aberta. | O esqueleto da mão aparece sobre o vídeo; "Pinça solta"; a razão fica acima de ~0,5. | ☐ | Razão com a mão aberta: ____ |
| H5 | Encostar polegar e indicador. | Bolinha verde, "Pinça ativa: desenhando"; a razão cai abaixo de 0,30. | ☐ | Razão na pinça: ____ |
| H6 | Mover a mão para a direita com a pinça. | O traço na lousa vai para a direita (espelho). | ☐ | |
| H7 | Soltar a pinça. | O traço termina; mover a mão aberta não desenha. | ☐ | |
| H8 | Segurar a pinça parada, perto do limiar. | O traço não "pisca" (não liga e desliga sozinho). | ☐ | |
| H9 | Desenhar um **círculo** no ar. | Palpite "Círculo" antes de terminar a volta. | ☐ | Com que % mais ou menos? ____ |
| H10 | **Limpar** e desenhar um **quadrado**. | Termina em "Quadrado". | ☐ | |
| H11 | **Limpar** e desenhar um **triângulo**. | Termina em "Triângulo". | ☐ | |
| H12 | Desenhar e usar **Desfazer** (ou tecla `Z`). | Some só o último traço. | ☐ | |
| H13 | Se a pinça falhar muito, ajustar a **Sensibilidade**. | Com o ajuste, ligar e soltar fica confortável. | ☐ | Valor usado: ____ |
| H14 | Tirar a mão da frente da câmera no meio de um traço. | O traço termina sozinho em menos de 1 s; nada de risco atravessando a lousa. | ☐ | |
| H15 | **Desafio**: fazer 15 rodadas com a pinça (5 de cada forma). | Placar registrado. | ☐ | Placar: ___ de 15 · estável com ___% do traço em média |
| H16 | Repetir o desafio com o mouse (15 rodadas). | Placar registrado, para comparar com a pinça. | ☐ | Placar: ___ de 15 |
| H17 | Negar a câmera (cadeado da barra de endereço → bloquear) e recarregar. | Mensagem explicando a permissão; o mouse continua funcionando. | ☐ | |

**Registro**

- Responsável: ______________________
- Data: ____/____/______
- Navegador, sistema e câmera: ______________________
- Resultado: ☐ aprovado ☐ aprovado com ressalvas ☐ reprovado
- Ressalvas / problemas encontrados:

```
```
