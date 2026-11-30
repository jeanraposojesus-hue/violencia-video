# Deteccao de violencia em videos (CEFET/RJ - Processamento de Sinais II)

Prototipo academico que classifica videos do RLVS em violencia / nao violencia
com CNN pre-treinada congelada (ResNet-18) + GRU, comparada a um baseline sem
ordem temporal. O passo a passo esta no roteiro de execucao (Etapas 0 a 8).

## Estrutura

```
data/raw/RLVS/{Violence,NonViolence}/   videos originais (nao versionados)
data/inventario.csv                     Etapa 1 (versionado)
data/features/                          Etapa 4 (nao versionado)
splits/                                 Etapa 2 (versionado)
src/                                    scripts de cada etapa
results/                                metricas e figuras
docs/dataset.md                         origem, licenca e citacao do dataset
```

## Etapa 1 - reproduzir

```bash
python src/baixar_rlvs.py          # precisa de ~/.kaggle/kaggle.json ou KAGGLE_API_TOKEN
python src/inventario.py
python src/resumo_inventario.py
```

## Etapa 2 - reproduzir

```bash
python src/auditoria.py            # pHash, grupos (limiar 16), exclusoes, formato -> data/auditoria.csv
python src/dividir.py              # splits/{train,val,test}.csv + results/divisao_resumo.md
```

Os rotulos de ambiente do teste (`data/ambiente_rotulos.csv`) foram feitos a mao
com `python src/mosaicos.py videos --split test --saida results/mosaicos/ambiente_test`.

Todos os scripts usam caminhos relativos a raiz do projeto.
