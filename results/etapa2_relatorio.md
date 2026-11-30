# Etapa 2 - Auditoria e divisao 70/15/15: resultados

Scripts: `src/auditoria.py` (hashes, grupos, exclusoes, formato),
`src/mosaicos.py` (conferencia visual) e `src/dividir.py` (divisao).
Rotulos manuais de ambiente: `data/ambiente_rotulos.csv`.

## Criterios de "Pronto quando"

| Criterio | Situacao |
|---|---|
| `train/val/test.csv` existem | `splits/`: 1.399 / 299 / 298 videos (70,1 / 15,0 / 14,9%) |
| `assert` de grupos passa | nenhum grupo aparece em dois conjuntos |
| Tabela por conjunto, classe e ambiente | `results/divisao_resumo.md` |
| Grupos e duplicatas conferidos a mao | sim, com mosaicos (abaixo) |
| Coluna `ambiente` (pelo menos no teste) | 298/298 videos de teste rotulados |

## Exclusoes (4 videos; restam 1.996)

| video | motivo |
|---|---|
| Violence/V_789 | 375,7 s: compilacao de brigas com cartelas |
| NonViolence/NV_992 | 179,9 s: aula com slides |
| Violence/V_398 | 137,0 s: briga com longos trechos sem acao |
| Violence/V_504 | rotulo conflitante: arquivo identico (md5) a NonViolence/NV_226, uma partida de tenis |

## Duplicatas e grupos

**Assinatura:** pHash de 64 bits de 3 quadros por video (25%, 50% e 75% da
duracao, lidos em sequencia para ser reproduzivel). A distancia entre dois
videos e a mediana das 3 distancias de Hamming entre quadros alinhados.

**Calibracao do limiar (o roteiro sugeria 6 a 12):**

| limiar | grupos com >1 video | videos nesses grupos | maior grupo | grupos com as 2 classes |
|---:|---:|---:|---:|---:|
| 8  | 56  | 136 | 9   | 1  |
| 12 | 84  | 250 | 10  | 1  |
| **16** | **108** | **381** | **25** | **1** |
| 18 | 113 | 524 | 42  | 20 |
| 20 | 113 | 993 | 692 | 39 |

Os mosaicos mostram que os pares com distancia 9 a 18 ainda sao, quase
sempre, **trechos consecutivos do mesmo video do YouTube**: o mesmo jogo de
tenis, o mesmo episodio de Mr. Bean, o mesmo filme, a mesma aula. Isso e
vazamento se cair em conjuntos diferentes. A partir de 18 aparecem grupos
mistos de cenas diferentes, e em 20 tudo vira um grupo de 692 videos. Por
isso o limiar escolhido foi **16**.

Como os grupos sao unidos transitivamente, alguns juntam cenas diferentes (por
exemplo, Mr. Bean e um vlog no grupo NV_429). Agrupar demais so torna a
divisao mais conservadora, sem gerar vazamento.

**Resultado:** 1.723 grupos; 108 tem mais de um video (381 videos). 14 pares
sao arquivos identicos byte a byte, todos dentro do mesmo grupo. Unico grupo
com as duas classes: V_877 e NV_590, o mesmo incidente de transito (um trecho
rotulado como violento e outro nao), que ficam juntos no mesmo conjunto.

**Limitacao:** o pHash pega copias e trechos da mesma gravacao, mas nao a
mesma briga filmada de outro angulo.

## Formato tecnico (atalho possivel)

Na Etapa 1 a hipotese era que os videos 224x224 fossem "cenas encenadas".
A inspecao mostrou que nao: eles formam blocos longos de numeracao com
conteudo variado (filmes, TV, esportes, cameras de rua). Sao um **lote
re-codificado pelos autores** em 224x224/FMP4. A coluna `formato` marca isso:

| | 224_fmp4 | original |
|---|---:|---:|
| NonViolence | 749 (75%) | 250 |
| Violence | 199 (20%) | 798 |

Um modelo pode aprender "formato" (nitidez, artefatos de compressao) em vez de
violencia. A divisao foi **estratificada por classe x formato**, e a Etapa 7
deve reportar o desempenho separado por formato.

## Divisao

StratifiedGroupKFold(20 dobras, semente 42): 14 treino, 3 validacao, 3 teste.

| conjunto | NonViolence | Violence | total | % |
|---|---:|---:|---:|---:|
| train | 699 | 700 | 1.399 | 70,1 |
| val   | 151 | 148 | 299 | 15,0 |
| test  | 149 | 149 | 298 | 14,9 |

| conjunto | NV 224_fmp4 | NV original | V 224_fmp4 | V original |
|---|---:|---:|---:|---:|
| train | 525 | 174 | 141 | 559 |
| val   | 113 | 38  | 29  | 119 |
| test  | 111 | 38  | 29  | 120 |

## Ambiente (rotulado a mao no teste)

Rotulado olhando 4 quadros de cada um dos 298 videos de teste. Arenas,
ginasios, estudios e transporte publico contam como interno; videos que
misturam cenas ou estao escuros demais, como indefinido.

| ambiente | NonViolence | Violence | total |
|---|---:|---:|---:|
| externo | 36 | 99 | 135 |
| interno | 103 | 38 | 141 |
| indefinido | 10 | 12 | 22 |

**Mais um atalho possivel:** 66% dos violentos de teste sao externos, contra
24% dos nao violentos. A coluna "F1 so cenas externas" da Etapa 7 (135 videos)
mede justamente se o modelo distingue violencia dentro do mesmo tipo de cena.

## Observacoes para as proximas etapas

- O grupo NV_429 (14 trechos quase identicos de Mr. Bean) caiu inteiro no
  teste: cerca de 5% do teste e uma unica cena. Erros ali pesam em bloco.
  Vale citar na analise de erros.
- O teste esta trancado a partir daqui: nenhuma escolha das Etapas 3 a 6 olha
  para `splits/test.csv`.
