# Etapa 7 - Teste (aberto uma unica vez)

298 videos de teste; 135 em cenas externas. Limiares fixados na validacao.

| Modelo | Limiar | Acuracia | Precisao | Recall | F1 | F1 so cenas externas | F1 224_fmp4 | F1 original |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline (media temporal) | 0.55 | 0.943 | 0.965 | 0.919 | 0.942 | 0.944 | 0.824 | 0.967 |
| GRU (3 sementes) | 0.54/0.27/0.49 | 0.944 +- 0.004 | 0.950 +- 0.014 | 0.937 +- 0.008 | 0.944 +- 0.003 | 0.947 +- 0.005 | 0.849 +- 0.006 | 0.965 +- 0.002 |
| GRU com quadros embaralhados | 0.44/0.36/0.49 | 0.956 +- 0.006 | 0.962 +- 0.013 | 0.951 +- 0.015 | 0.956 +- 0.006 | 0.948 +- 0.010 | 0.893 +- 0.023 | 0.971 +- 0.004 |
| GRU voto da maioria | - | 0.950 | 0.959 | 0.940 | 0.949 | 0.949 | 0.873 | 0.967 |

## McNemar (exato)

| Comparacao | so baseline acerta | so GRU acerta | p |
|---|---:|---:|---:|
| baseline x GRU s0 | 5 | 4 | 1.0 |
| baseline x GRU s1 | 2 | 3 | 1.0 |
| baseline x GRU s2 | 2 | 3 | 1.0 |
| baseline x GRU voto | 1 | 3 | 0.625 |
