# Etapa 1 - Inventario do RLVS: resultados

Gerado por `src/inventario.py` e `src/resumo_inventario.py` sobre os 2.000
videos (origem e licenca em `docs/dataset.md`).

## Criterios de "Pronto quando"

| Criterio | Situacao |
|---|---|
| `inventario.csv` com ~2.000 linhas | 2.000 linhas (1.000 por classe), `video_id` unico |
| Ilegiveis listados e excluidos | **0 ilegiveis**: todos abrem e decodificam ate o fim |
| Tabela-resumo de duracao e resolucao por classe | `results/inventario_resumo.md`, `fig_duracao.png`, `fig_resolucao.png` |
| Mediana da duracao anotada (Etapa 8) | **5,0 s** nas duas classes (`results/inventario_resumo.json`) |

## Numeros principais

|                         | Violence | NonViolence | Total |
|:------------------------|---------:|------------:|------:|
| videos                  | 1.000 | 1.000 | 2.000 |
| ilegiveis               | 0 | 0 | 0 |
| duracao mediana (s)     | 5,0 | 5,0 | 5,0 |
| duracao Q1-Q3 (s)       | 4,6-5,1 | 5,0-5,0 | 4,9-5,0 |
| duracao min-max (s)     | 2,9-375,7 | 1,0-179,9 | 1,0-375,7 |
| fps mediano             | 29,97 | 25,0 | 29,0 |
| altura mediana (px)     | 360 | 224 | 300 |
| resolucoes distintas    | 140 | 8 | 142 |
| videos em 224x224       | 199 | 749 | 948 |
| formato .avi            | 0 | 49 | 49 |
| tamanho total (MB)      | 1.039 | 819 | 1.858 |

A contagem de quadros foi feita lendo cada video ate o fim. Ela bateu com o
cabecalho (`CAP_PROP_FRAME_COUNT`) em todos os 2.000 videos, dentro da
tolerancia de 2%. A armadilha prevista no roteiro nao ocorreu neste dataset.

Com 16 quadros por video, a taxa efetiva de amostragem mediana e de
**3,2 quadros/s**, contra cerca de 29 quadros/s no original. Isso entra na
discussao de subamostragem temporal da Etapa 3.

## Achados que afetam as proximas etapas

### 1. As classes diferem em propriedades tecnicas (risco de atalho)

As duas classes nao vem das mesmas fontes:

- **Resolucao:** 75% dos nao violentos (749) estao em 224x224, contra 20% dos
  violentos (199). Os nao violentos tem so 8 resolucoes distintas; os
  violentos, 140.
- **Codec e formato:** todos os videos 224x224 usam FMP4 (MPEG-4 Part 2); os
  demais, H.264. Os 49 arquivos `.avi` sao todos nao violentos.
- **fps:** 37 fps aparece so em violentos (97 videos).
- Os videos 224x224 aparecem em blocos contiguos de numeracao (por exemplo
  NV_46-62 e V_526-622). Uma inspecao visual mostra cenas encenadas por
  alunos numa mesma sala, nas duas classes (NV_1 e V_1 tem a mesma sala e as
  mesmas pessoas).

Consequencia: um modelo pode aprender "cara de fonte" (nitidez, artefatos de
compressao, borda de redimensionamento) em vez de violencia. O
redimensionamento para 224x224 da Etapa 3 apaga a resolucao, mas nao
necessariamente os artefatos. Sugestoes:

- Na Etapa 2, usar a coluna `ambiente` e marcar a "fonte" (por exemplo,
  encenado em sala x YouTube) para reportar o desempenho separado por fonte na
  Etapa 7.
- Citar isso como limitacao do dataset no relatorio.

### 2. Tres videos muito longos (compilacoes)

| video | duracao | conteudo (inspecao visual) |
|---|---:|---|
| Violence/V_789 | 375,7 s | compilacao de brigas, com cartelas de abertura e encerramento |
| NonViolence/NV_992 | 179,9 s | aula gravada com slides (sem pessoas na maior parte) |
| Violence/V_398 | 137,0 s | briga de rua com longos trechos sem acao |

So 5 videos passam de 10 s; os outros dois tem 10,2 e 11,3 s. Nos tres
acima, 16 quadros espalhados por minutos caem em cartelas ou trechos sem a
acao do rotulo (o rotulo e por video inteiro). **Recomendacao para a Etapa 2:**
excluir os videos com duracao > 60 s (estes 3) e registrar a exclusao no
relatorio, ou mante-los e cita-los na analise de erros. A decisao fica para a
Etapa 2; o inventario os mantem.

### 3. Sete videos com erros leves de decodificacao

NV_355, NV_357, NV_358, NV_360, NV_361, NV_362 e NV_363 (todos nao violentos,
mesma faixa de numeracao) tem de 1 a 29 erros de decodificacao H.264
(coluna `erros_decodificacao`). Todos decodificam ate o fim e continuam no
dataset; no maximo alguns quadros saem com blocos corrompidos.

### 4. Videos curtos

6 videos tem menos de 3 s (5 nao violentos, 1 violento; o minimo e 1,0 s).
Com 16 quadros, a amostragem nesses casos fica perto de 16 quadros/s, o que
nao e problema.

## Arquivos gerados

- `data/inventario.csv`: uma linha por video. Colunas: `video_id`, `caminho`
  (relativo a raiz), `classe`, `rotulo`, `extensao`, `codec`, `legivel`, `fps`,
  `n_quadros` (contagem real), `n_quadros_meta` (cabecalho),
  `contagem_divergente`, `erros_decodificacao`, `duracao_s`, `largura`,
  `altura`, `bytes`.
- `results/inventario_resumo.md` e `results/inventario_resumo.json`
- `results/inventario_ilegiveis.csv` (vazio: nenhum ilegivel)
- `results/fig_duracao.png` e `results/fig_resolucao.png`
