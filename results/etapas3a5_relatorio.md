# Etapas 3 a 5 - Amostragem, caracteristicas e baseline: resultados

## Etapa 3 - Amostragem temporal

`src/amostragem.py`: 16 indices igualmente espacados, leitura em sequencia,
224x224 (INTER_AREA, sem preservar proporcao), BGR para RGB e normalizacao do
ImageNet. Saida: `(16, 3, 224, 224)` float32.

- `src/verificar_amostragem.py` rodou `amostrar()` nos **1.698 videos de treino
  e validacao: 0 falhas**, todos com o formato certo e sem NaN. O teste nao foi
  lido nesta etapa.
- Figura `results/fig_16_quadros.png`: V_1 e NV_1, mesma sala e mesmas pessoas
  nas duas classes.

**Subamostragem temporal** (para o relatorio): a taxa efetiva e 16 dividido
pela duracao. Na mediana sao **3,2 quadros/s** (intervalo de 0,33 s entre
amostras), contra 29 quadros/s do original; a faixa vai de 1,4 a 8,0 quadros/s.
Um golpe que dura menos de 0,3 s pode cair entre duas amostras. A taxa tambem
varia de video para video: V_1, com 6,7 s, vira cerca de 2,4 quadros/s, e NV_1,
com 2,7 s, cerca de 6 quadros/s. Ou seja, a GRU ve "tempos" diferentes a cada
passo.

## Etapa 4 - Caracteristicas (ResNet-18 congelada)

`src/extrair_features.py`: ResNet-18 do ImageNet com `fc = Identity` e
`eval()`, um vetor de 512 valores por quadro. A leitura dos videos roda em
paralelo (DataLoader). O calculo em lotes foi conferido contra o calculo direto
de `cnn(amostrar())`: diferenca maxima 0,0.

| split | X | tempo (CPU, 4 nucleos) |
|---|---|---:|
| train | (1399, 16, 512) | 384 s |
| val   | (299, 16, 512)  | 80 s |
| test  | (298, 16, 512)  | 78 s |

`src/conferir_features.py`: formato, sem NaN/inf, ids e rotulos na ordem dos
CSVs, valores >= 0, resultado **TUDO OK**. Cerca de 65 MB no total, fora do git.

## Etapa 5 - Baseline sem ordem temporal

Media dos 16 vetores (o resultado nao depende da ordem dos quadros), seguida de
StandardScaler e regressao logistica. C escolhido pelo F1 de validacao.

| C | F1 treino | F1 val |
|---:|---:|---:|
| 0,0001 | 0,906 | 0,924 |
| 0,001  | 0,943 | 0,970 |
| **0,01** | **0,980** | **0,973** |
| 0,1    | 0,999 | 0,953 |
| 1      | 1,000 | 0,954 |
| 10     | 1,000 | 0,950 |

**Validacao com C = 0,01:** F1 0,973; acuracia 0,973; precisao 0,961; recall
0,987. Sao 8 erros em 299 videos.

### O baseline esta so explorando o formato?

| subconjunto (validacao) | n | acuracia | F1 | erros |
|---|---:|---:|---:|---:|
| 224_fmp4 | 142 | 0,979 | 0,951 | 3 |
| original | 157 | 0,968 | 0,979 | 5 |
| regra "so pelo formato" | 299 | 0,776 | 0,780 | 67 |

O baseline acerta igualmente bem dentro de cada formato, e uma regra que olha
so o formato fica bem abaixo. Ele usa o conteudo visual, nao apenas o atalho.
O efeito do ambiente (externo/interno) so pode ser medido no teste, que e o
unico conjunto rotulado (Etapa 7).

**Erros na validacao:** V_2 e V_370 (violentos com probabilidade 0,13 e 0,18);
NV_14, NV_361, NV_194, NV_569, NV_637 e NV_71 (nao violentos acima de 0,5).
NV_361 e um dos 7 videos com erros de decodificacao da Etapa 1.

### Consequencia para a Etapa 6

Como o roteiro previa, o baseline saiu forte: um unico quadro de briga ja e
bem caracteristico. Sobra pouca margem para a GRU (8 erros na validacao). Por
isso, na Etapa 7 a comparacao deve usar o teste de McNemar (diferencas
pequenas) e olhar com cuidado o subconjunto de cenas externas e o experimento
com quadros embaralhados.
