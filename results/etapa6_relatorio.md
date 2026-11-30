# Etapa 6 - Modelo temporal (GRU): resultados

Scripts: `src/modelo_gru.py` e `src/treinar_gru.py`. Configuracao do roteiro:
GRU(512 -> 128), Dropout 0,3, Linear(128 -> 1), BCEWithLogitsLoss, Adam
(lr 1e-3, weight decay 1e-4), lotes de 32, ate 60 epocas, parada antecipada
pelo F1 de validacao (paciencia 8). Mesmas caracteristicas e mesma divisao do
baseline. **So treino e validacao; o teste nao foi lido.**

O treino roda em CPU em cerca de 20 s para as 3 sementes e e deterministico:
retreinar reproduz os mesmos numeros.

## Criterios de "Pronto quando"

| Criterio | Situacao |
|---|---|
| Teste de sanidade (20 videos) | perda 0,600 -> 0,0014; F1 treino 1,000 |
| 3 checkpoints `gru_s0/1/2.pt` | em `results/` (fora do git; regeneram em ~20 s) |
| Figura das curvas | `results/fig_curvas_gru.png` |
| F1 val (media +- desvio), normal e embaralhada | tabela abaixo |

## Resultado principal (validacao, limiar 0,5)

| modelo | F1 val | por semente (0, 1, 2) | melhor epoca |
|---|---:|---|---|
| Baseline (media temporal, Etapa 5) | 0,973 | - | - |
| **GRU** | **0,973 +- 0,004** | 0,974 / 0,969 / 0,977 | 3 / 8 / 7 |
| GRU com quadros embaralhados | 0,974 +- 0,005 | 0,969 / 0,973 / 0,980 | 9 / 12 / 15 |

**Na validacao, a GRU nao supera o baseline, e treinar com a ordem dos quadros
sorteada nao piora o resultado.** Nao ha evidencia de que a ordem temporal
ajude. Essa resposta e provisoria: a medida oficial e o teste, na Etapa 7.

## Sobreajuste

As curvas mostram sobreajuste rapido: o F1 de treino chega a 1,0 por volta da
epoca 8, enquanto a perda de validacao para de cair entre as epocas 3 e 7 e
oscila. A parada antecipada guarda a melhor epoca de validacao. Seguindo o
roteiro, foram testadas configuracoes contra sobreajuste, escolhendo so pela
validacao (`results/busca_gru.json`):

| oculto | dropout | F1 val (media +- desvio) | menor perda val |
|---:|---:|---:|---:|
| **128** | **0,3** | **0,973 +- 0,004** | 0,098 |
| 128 | 0,5 | 0,972 +- 0,002 | 0,096 |
| 64 | 0,3 | 0,968 +- 0,007 | 0,114 |
| 64 | 0,5 | 0,967 +- 0,000 | 0,105 |

Nenhuma variacao melhorou o F1; ficou a configuracao original.

## A GRU treinada usa a ordem?

A GRU normal, ja treinada, foi avaliada na validacao com os quadros
reordenados, sem retreinar (`results/gru_ordem_val.json`):

| semente | ordem original | embaralhado (media de 10 sorteios) | ordem invertida |
|---|---:|---:|---:|
| 0 | 0,974 | 0,963 | 0,970 |
| 1 | 0,969 | 0,966 | 0,966 |
| 2 | 0,977 | 0,975 | 0,976 |

O F1 cai entre 0,2 e 1 ponto ao embaralhar: a GRU e levemente sensivel a
ordem, mas a informacao essencial esta no conteudo dos quadros, nao na
sequencia.

## Interpretacao para o relatorio

1. **O dataset favorece o conteudo estatico.** Um unico quadro de briga ja e
   bem caracteristico (pessoas engalfinhadas, alguem no chao, plateia em
   volta), e o baseline com a media dos quadros chega a 0,973.
2. **A subamostragem limita o que a GRU pode ver** (Etapa 3): com cerca de 3,2
   quadros/s, golpes rapidos caem entre amostras, e a taxa varia de 1,4 a 8
   quadros/s entre videos. O movimento fino que distinguiria briga de esporte
   ou brincadeira quase nao chega ao modelo.
3. **A CNN congelada descreve objetos, nao movimento.** A ResNet-18 do
   ImageNet foi treinada para reconhecer o que ha na imagem. Um extrator de
   movimento (fluxo optico, CNN 3D) seria a extensao natural.
4. **Margem pequena:** cerca de 8 erros em 299 na validacao. Diferencas entre
   os modelos serao de poucos videos; o teste de McNemar na Etapa 7 diz se elas
   sao significativas.
