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

## Etapa 3 - amostragem

```bash
python src/verificar_amostragem.py   # amostrar() em treino+val, figura dos 16 quadros
```

## Etapa 4 - caracteristicas (rodar na workstation02, dentro do tmux)

```bash
python src/extrair_features.py       # data/features/{train,val,test}.npz  (N, 16, 512)
python src/conferir_features.py      # formato, NaN, ordem dos ids
```

## Etapa 5 - baseline

```bash
python src/baseline.py               # results/baseline.json (C escolhido pela validacao)
```

## Etapa 6 - GRU

```bash
python src/treinar_gru.py --sanidade     # 20 videos: a perda tem que ir a ~0
python src/treinar_gru.py                # 3 sementes -> results/gru_s{0,1,2}.pt, curvas
python src/treinar_gru.py --embaralhado  # experimento com a ordem dos quadros sorteada
python src/treinar_gru.py --busca        # configuracoes contra sobreajuste (so validacao)
```

## Etapa 7 - teste (aberto uma unica vez)

```bash
python src/avaliar.py    # limiares pela validacao; tabela, McNemar, matrizes, predicoes
```

## Etapa 8 - demonstracao

```bash
python src/demo.py video.mp4                                   # intervalos + grafico em results/demo/
python src/demo.py video.mp4 --video-saida video_anotado.mp4   # copia com a probabilidade na tela
python src/montar_video_demo.py                                # videos longos montados com clipes do teste
python src/demo.py data/demo/montagem_1.mp4 --verdade data/demo/montagem_1_verdade.json
```

Rascunho do relatorio final: `docs/relatorio_final.md` (PDF: `python src/gerar_pdf_relatorio.py` -> `docs/relatorio_final.pdf`).

## Grad-CAM - onde o modelo olha

```bash
python src/gradcam.py --exemplos                                  # 7 videos do relatorio + resumo
python src/gradcam.py --videos Violence/V_1                       # qualquer video do dataset
python src/gradcam.py --arquivo cena.mp4 --inicio 6.4 --fim 11.4  # qualquer video, um trecho
```

Figuras em `results/gradcam/`; leitura em `results/gradcam_relatorio.md`.

## Experimentos comparativos (protocolo pre-registrado)

Protocolo: `docs/protocolo_experimentos.md`. Resultados: `results/exp/relatorio_experimentos.md`.

```bash
python src/extrair_features.py --modelo vit_b_16 --workers 4 --videos-por-lote 4  # data/features_vit/
python src/exp_cv.py --tarefa violencia          # CV k-fold aninhada 5x3, 10 modelos
python src/exp_cv.py --tarefa contexto           # esporte x fora do esporte (rotulos em data/anotacao/)
python src/exp_estatistica.py --tarefa violencia # t corrigido (Nadeau-Bengio) + Holm
python src/exp_estatistica.py --tarefa contexto
python src/exp_registrar_final.py --tarefa violencia   # registra o modelo final ANTES do teste
python src/exp_registrar_final.py --tarefa contexto
python src/exp_teste.py --tarefa violencia       # teste uma unica vez, bootstrap por grupo, McNemar
python src/exp_teste.py --tarefa contexto
python src/exp_mapas.py                          # Grad-CAM ResNet x ViT e atencao da ViT
python src/exp_figuras.py                        # figuras do relatorio
```

Todos os scripts usam caminhos relativos a raiz do projeto.
