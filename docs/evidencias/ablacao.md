# Ablação

Data: 2026-12-04T01:07:10.593Z · Bun 1.4.5 · mesmo dataset e mesmo teste para todas as variantes.

| Variante                          | Parâmetros | Épocas (melhor) | Teste 100% | Teste 30% | Teste 50% | Teste 70% | Teste 30–100% | Estresse 100% | Checksum |
|-----------------------------------|------------|-----------------|------------|-----------|-----------|-----------|---------------|---------------|----------|
| A. Padrão (MLP + traços parciais) | 108931     | 10 (5)          | 100.0%     | 92.7%     | 97.2%     | 99.5%     | 97.9%         | 86.3%         | c677ddc9 |
| B. Sem traços parciais no treino  | 108931     | 6 (1)           | 100.0%     | 38.1%     | 61.7%     | 95.0%     | 77.6%         | 84.1%         | 69ebef00 |
| C. Sem camada oculta (logística)  | 2355       | 20 (17)         | 98.3%      | 61.8%     | 69.4%     | 89.4%     | 81.7%         | 71.9%         | f99daa71 |
| D. Padrão, semente 2              | 108931     | 8 (3)           | 100.0%     | 91.9%     | 97.1%     | 99.4%     | 97.8%         | 84.1%         | 60def8aa |
| D. Padrão, semente 3              | 108931     | 13 (8)          | 100.0%     | 93.0%     | 97.3%     | 99.4%     | 97.9%         | 87.8%         | 23eb23e2 |

![curvas](ablacao.svg)
