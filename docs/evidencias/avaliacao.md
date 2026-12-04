# Avaliação do modelo

- Modelo: `models/shape-mlp.json` (784 → 128 → 64 → 3, 108931 parâmetros, checksum c677ddc9)
- Treino: semente 1, melhor época 5
- Data: 2026-12-04T00:59:07.073Z · Bun 1.4.5

## Acurácia por conjunto

| Conjunto                 | Imagens | Acurácia (desenho completo) | Acurácia (30–100% do traço) | Loss   |
|--------------------------|---------|-----------------------------|-----------------------------|--------|
| Treino                   | 60000   | 100.0%                      | 98.8%                       | 0.0307 |
| Validação                | 9600    | 100.0%                      | 97.8%                       | 0.0616 |
| **Teste**                | 24000   | 100.0%                      | 97.9%                       | 0.0595 |
| Estresse (fora da faixa) | 12000   | 86.3%                       | 83.9%                       | 0.8184 |

## Matriz de confusão (teste, desenho completo)

| Real \ Previsto | Círculo | Quadrado | Triângulo |
|-----------------|---------|----------|-----------|
| Círculo         | 1000    | 0        | 0         |
| Quadrado        | 0       | 1000     | 0         |
| Triângulo       | 0       | 0        | 1000      |

## Matriz de confusão (teste, todas as frações)

| Real \ Previsto | Círculo | Quadrado | Triângulo |
|-----------------|---------|----------|-----------|
| Círculo         | 7975    | 25       | 0         |
| Quadrado        | 27      | 7787     | 186       |
| Triângulo       | 5       | 255      | 7740      |

## Precisão, recall e F1 por classe (teste, desenho completo)

| Classe    | Precisão | Recall | F1     | Amostras |
|-----------|----------|--------|--------|----------|
| Círculo   | 100.0%   | 100.0% | 100.0% | 1000     |
| Quadrado  | 100.0%   | 100.0% | 100.0% | 1000     |
| Triângulo | 100.0%   | 100.0% | 100.0% | 1000     |

## Acurácia por % do desenho completado

| % do desenho | Acurácia (teste) | Estresse | Centroide (sem rede) | Acaso |                           |
|--------------|------------------|----------|----------------------|-------|---------------------------|
| 30%          | 92.7%            | 76.5%    | 36.7%                | 33.3% | |
| 40%          | 95.7%            | 82.2%    | 40.9%                | 33.3% | |
| 50%          | 97.2%            | 83.1%    | 51.8%                | 33.3% | |
| 60%          | 98.5%            | 83.7%    | 70.0%                | 33.3% | |
| 70%          | 99.5%            | 86.5%    | 84.5%                | 33.3% | |
| 80%          | 99.9%            | 86.1%    | 87.4%                | 33.3% | |
| 90%          | 100.0%           | 87.1%    | 88.8%                | 33.3% | |
| 100%         | 100.0%           | 86.3%    | 88.8%                | 33.3% | |

- Acurácia de teste ≥ 90% a partir de **30%** do desenho.
- Acurácia de teste ≥ 95% a partir de **40%** do desenho.
- Acurácia de teste ≥ 99% a partir de **70%** do desenho.

![curva](avaliacao.svg)
