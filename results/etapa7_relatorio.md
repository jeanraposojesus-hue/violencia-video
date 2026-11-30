# Etapa 7 - Avaliacao no teste e analise de erros: resultados

Script: `src/avaliar.py`. O teste foi aberto **uma unica vez**, depois de tudo
fixado na validacao: modelos, hiperparametros, epocas e limiares. Nada foi
alterado depois disso. (A unica edicao posterior no script foi trocar `sum(1)`
por `sum(axis=1)`, para silenciar um aviso do pandas, sem efeito nos numeros.)

## Limiares (fixados na validacao, maior F1 entre 0,05 e 0,95)

| modelo | limiar |
|---|---|
| Baseline | 0,55 |
| GRU, sementes 0 / 1 / 2 | 0,54 / 0,27 / 0,49 |
| GRU embaralhada, sementes 0 / 1 / 2 | 0,44 / 0,36 / 0,49 |

## Tabela principal (teste, 298 videos)

| Modelo | Acuracia | Precisao | Recall | F1 | F1 so cenas externas (135) | F1 224_fmp4 | F1 original |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline (media temporal) | 0,943 | 0,965 | 0,919 | **0,942** | 0,944 | 0,824 | 0,967 |
| GRU (3 sementes) | 0,944 +- 0,004 | 0,950 +- 0,014 | 0,937 +- 0,008 | **0,944 +- 0,003** | 0,947 +- 0,005 | 0,849 +- 0,006 | 0,965 +- 0,002 |
| GRU com quadros embaralhados | 0,956 +- 0,006 | 0,962 +- 0,013 | 0,951 +- 0,015 | **0,956 +- 0,006** | 0,948 +- 0,010 | 0,893 +- 0,023 | 0,971 +- 0,004 |
| GRU, voto da maioria | 0,950 | 0,959 | 0,940 | 0,949 | 0,949 | 0,873 | 0,967 |

A meta exploratoria da proposta (F1 de 0,80 no teste) foi superada por todos
os modelos.

**F1 mais baixo no formato 224_fmp4:** nao significa mais erros. A acuracia e
a mesma nos dois formatos (GRU por voto: 95,0% em 224_fmp4 e 94,9% em
original). Acontece que o subconjunto 224_fmp4 tem so 29 violentos em 140
videos, e o F1 da classe minoritaria cai muito com poucos erros.

**Ambiente:** a acuracia e mais baixa em cenas externas (GRU 92,6%, baseline
91,9%) do que em internas (97,9% e 97,2%). O F1 so em cenas externas (cerca de
0,945) fica perto do F1 geral, entao o modelo nao depende apenas de "rua =
violencia".

## Matrizes de confusao (`results/fig_matrizes_confusao.png`)

| | Baseline | GRU (voto) |
|---|---:|---:|
| Violentos que passam despercebidos (FN) | 12 de 149 | 9 de 149 |
| Normais que geram alerta (FP) | 5 de 149 | 6 de 149 |

A GRU troca 3 falsos negativos a menos por 1 falso positivo a mais.

## McNemar (exato, mesmo conjunto de teste)

| Comparacao | so o baseline acerta | so a GRU acerta | p |
|---|---:|---:|---:|
| baseline x GRU semente 0 | 5 | 4 | 1,000 |
| baseline x GRU semente 1 | 2 | 3 | 1,000 |
| baseline x GRU semente 2 | 2 | 3 | 1,000 |
| baseline x GRU voto | 1 | 3 | 0,625 |

**Nenhuma diferenca e estatisticamente significativa.** Os modelos discordam
em 4 a 9 videos de 298.

## Resposta a pergunta da proposta

> E possivel distinguir indicios de agressoes fisicas de movimentos nao
> violentos utilizando apenas informacoes visuais e temporais?

1. **Sim, com informacoes visuais:** F1 de cerca de 0,94 no teste, tambem nas
   cenas externas.
2. **A informacao temporal, do jeito que foi usada, nao acrescentou
   desempenho mensuravel:** a GRU (0,944 +- 0,003) empata com o baseline sem
   ordem (0,942), com McNemar p >= 0,6. A GRU treinada com os quadros
   embaralhados nao piora (0,956 +- 0,006); fica ate um pouco acima, dentro da
   variacao entre sementes.
3. **Por que** (Etapas 3 e 6): um unico quadro de briga ja e muito
   caracteristico; 16 quadros a cerca de 3,2 quadros/s perdem golpes rapidos;
   a ResNet-18 congelada descreve o que aparece na imagem, nao o movimento; e
   sobra pouca margem de melhora (cerca de 15 erros em 298).

## Analise de erros (GRU por voto: 15 erros, todos analisados)

O roteiro pedia pelo menos 10 de cada tipo; ha so 9 FN e 6 FP, entao todos
foram assistidos (`data/erros_causas_teste.csv`; quadros em
`results/fig_erros_teste_1.jpg` e `_2.jpg`).

| Causa provavel | Falsos positivos | Falsos negativos |
|---|---:|---:|
| Cena noturna ou escura | 0 | 2 |
| Baixa resolucao | 0 | 0 |
| Oclusao no enquadramento | 0 | 0 |
| Esporte ou brincadeira parecida com briga | 2 | 5 |
| Aglomeracao ou corrida | 2 | 0 |
| Camera tremida ou em movimento | 0 | 0 |
| Outra | 2 | 2 |

- **Esporte e a principal confusao, nos dois sentidos (7 de 15).** O RLVS
  rotula brigas em jogos (beisebol, futebol australiano) e ate boxe em ringue
  como violencia, e jogadas com contato como nao violencia. A fronteira e
  ambigua ate para uma pessoa olhando quadros soltos.
- **Escuridao** (V_33 e V_736, cenas de filme a noite) esconde a acao.
- **Violencia breve ou parada:** V_381 so tem a agressao nos ultimos
  segundos, e V_3 e um agarramento quase sem movimento. Sao os casos em que a
  subamostragem e o rotulo por video inteiro mais atrapalham.
- **Atalho de cenario:** NV_359 (homem sentado) foi filmado na sala usada nas
  encenacoes de briga, e o modelo marcou violencia com probabilidade 0,71.
- **Duplicata no teste:** NV_20 e NV_27 sao o mesmo arquivo (mesmo grupo, por
  isso ambos no teste) e contam como dois erros.
- O grupo de 14 trechos de Mr. Bean que caiu inteiro no teste nao teve nenhum
  erro.
- Erros so do baseline, que a GRU acerta: V_537 e V_563 (brigas em jogos) e
  V_725 (briga de filme a noite). Erro so da GRU: NV_565.

## Limitacoes a declarar

- Rotulos por video inteiro: num video de 5 s, a agressao pode ocupar so uma
  fracao (V_381).
- A fronteira entre esporte com contato e violencia e ambigua no proprio
  dataset (boxe rotulado como violencia).
- O teste tem cerca de 300 videos: diferencas de 1 ponto de F1 equivalem a
  2 ou 3 videos.
- Os atalhos de formato e de ambiente (Etapa 2) existem no dataset; a analise
  por subconjunto mostra que o modelo nao depende so deles, mas eles limitam a
  generalizacao para cameras brasileiras.
