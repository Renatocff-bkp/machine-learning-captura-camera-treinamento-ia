# Limitações

Este documento lista, sem enfeite, o que o projeto **não** garante. Os números citados vêm de [evidencias/avaliacao.md](evidencias/avaliacao.md).

## 1. Os 100% do teste são um teto otimista

- O conjunto de teste vem **do mesmo gerador** do treino, só com sementes diferentes. A rede nunca viu aquelas formas, mas viu formas sorteadas das mesmas faixas de rotação, tremor, proporção etc.
- Por isso a acurácia de **100% nos desenhos completos de teste** mede "a rede aprendeu a distribuição do gerador", e não "a rede acerta qualquer desenho humano".
- O conjunto de **estresse** (variação fora da faixa do treino) dá uma ideia melhor do que acontece quando o desenho foge do esperado: a acurácia cai para **86,3%** nos desenhos completos, e a loss sobe de 0,06 para 0,82. Ou seja, nesses casos a rede erra **com confiança**.
- A medida que realmente importa, desenhos de pessoas reais com a pinça, **não foi medida em escala**. O roteiro humano de [VALIDACAO.md](VALIDACAO.md) existe para isso, e o modo Desafio da interface ajuda a contar acertos.

## 2. Diferenças entre o gerador e um desenho real

O gerador não imita (ou imita pouco):

- **Rabiscos e correções**: voltar por cima de um lado, apagar com outro traço, desenhar o quadrado em 4 traços separados com sobras nos cantos.
- **Formas muito abertas ou espirais**: o fechamento vai de −7% a +9% do perímetro no treino.
- **Losangos**: quadrados giram no máximo ±35° no treino. Um quadrado a 45° funcionou no teste com o mouse, mas não é garantido.
- **Quadrados muito alongados** (proporção além de 1,4) e triângulos muito "achatados" (ângulo menor que 25°).
- **Pontos espúrios** do rastreamento da mão (um salto brusco quando o MediaPipe perde e reencontra a mão).

## 3. Só três classes, e nenhuma classe "outro"

- A rede sempre responde uma das três formas, porque o softmax obriga as probabilidades a somarem 100%. Uma estrela, uma letra ou um rabisco qualquer vão receber o rótulo da forma "mais parecida", às vezes com confiança alta.
- O aviso "ainda incerto" (confiança < 60%) ajuda, mas não substitui uma classe de rejeição. Ver [melhorias](#7-o-que-melhoraria-com-mais-tempo).

## 4. Começo do traço é ambíguo

- Com 30% do traço a acurácia de teste é **92,7%**: a maioria dos casos já é decidível (um arco é quase sempre círculo).
- Mas uma **reta** sozinha não diz se vai virar quadrado ou triângulo. No teste com mouse, a rede às vezes apostou numa classe com confiança acima de 60% logo no primeiro lado. O palpite se corrige ao longo do traço, mas a confiança no começo deve ser lida com cuidado.
- O app só mostra palpite a partir de 40 px de tinta, justamente para não chutar sobre um pontinho.

## 5. Pinça e câmera

- **A pinça com webcam real não foi verificada por quem escreveu o código**: o navegador interno usado nos testes bloqueia a câmera. Foram verificados a lógica (testes automatizados de histerese, suavização e mapeamento), o caminho de erro (permissão negada) e o desenho pelo mouse.
- Os limiares (liga < 0,30, solta > 0,45) são valores de partida, não calibrados com várias pessoas, mãos e câmeras. Por isso a sensibilidade é ajustável e a razão atual aparece na tela.
- Iluminação fraca, fundo poluído ou a mão muito perto ou longe da câmera pioram o rastreamento do MediaPipe.
- O MediaPipe é carregado do CDN: **a primeira ativação da câmera precisa de internet**. Sem internet, o app funciona só com mouse ou toque.
- `getUserMedia` só funciona em `https://` ou `http://localhost`. Abrir pelo IP da máquina na rede local (por exemplo, `http://192.168.0.10:3000`) não libera a câmera.
- Só uma mão é rastreada (`numHands: 1`).

## 6. Modelo e treino

- **MLP, não CNN**: depende do pré-processamento para centralizar e escalar. Um desenho com um ponto perdido longe da forma muda a caixa envolvente e encolhe a forma na grade.
- **Grade 28×28**: cantos muito arredondados viram curvas nessa resolução; um quadrado com cantos bem arredondados se aproxima de um círculo.
- **Variação entre sementes**: a ablação treina o padrão com outras sementes para mostrar a variação, mas com poucas sementes (3 no total), não com um estudo estatístico.
- O treino roda em uma thread de CPU em TypeScript puro (~15 s por época). Arquiteturas maiores ficariam lentas.

## 7. O que melhoraria com mais tempo

1. **Coletar desenhos reais** (o modo Desafio já registra os palpites; bastaria exportar os traços) e usar como teste, ou como parte do treino.
2. **Classe "não é forma"**, treinada com rabiscos aleatórios, para o app poder dizer "não sei".
3. **Calibração de temperatura** na validação, para as probabilidades refletirem melhor a chance real de acerto.
4. **CNN pequena** com convolução implementada no autograd, para robustez a deslocamentos e pontos espúrios.
5. **Remoção de pontos espúrios** (saltos grandes entre quadros) antes da lousa.
6. **Calibração da pinça por pessoa**: medir a razão com a mão aberta e fechada e ajustar os limiares sozinho.
