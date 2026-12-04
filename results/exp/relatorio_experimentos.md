# Experimentos comparativos (branch `exp-vit`): resultados

Protocolo pré-registrado em `docs/protocolo_experimentos.md` (commit `a75ea4e`,
2026-12-04 15:43 UTC, antes de qualquer resultado dos modelos novos). Modelos
finais registrados antes do teste em `results/exp/modelo_final_*.json`
(commit `ebc6445`, 18:36 UTC). Execução em CPU nesta máquina; a workstation02
saiu do ar durante o experimento (ver "Execução").

## Desenho

- **2 extratores congelados**, ambos pré-treinados no ImageNet-1k (torchvision
  `IMAGENET1K_V1`): ResNet-18 (CNN, 512 valores por quadro) e ViT-B/16
  (autoatenção, token CLS, 768 valores por quadro).
- **5 classificadores**, com o mesmo orçamento de 4 configurações cada:
  regressão logística e Random Forest (sobre a média dos 16 quadros); LSTM, GRU
  e Transformer temporal (sobre a sequência de 16 quadros).
- **Validação cruzada aninhada, repetida e por grupo:** 5 dobras × 3
  repetições = 15 avaliações por modelo, as mesmas dobras para todos. A
  seleção de configuração e de limiar acontece dentro de cada partição de
  treino (divisão interna 80/20 por grupo); a dobra externa só mede.
- **Estatística:** teste t corrigido para CV repetida (Nadeau & Bengio, 2003),
  Holm-Bonferroni nas comparações confirmatórias (α = 0,05); no teste, McNemar
  exato e IC 95% por bootstrap por grupo de duplicatas (10.000 reamostragens).

## P1 — É possível distinguir agressão física de movimento não violento?

**Sim.** O modelo final (escolhido só pela CV) é **ViT-B/16 + regressão
logística**:

| | F1 | IC 95% | AUC | F1 só cenas externas |
|---|---:|---|---:|---:|
| Validação cruzada (15 dobras) | 0,968 | [0,954; 0,983] | 0,995 | – |
| **Teste (298 vídeos, uma vez)** | **0,966** | **[0,943; 0,986]** | **0,996** | **0,970** |

O limite inferior do IC no teste (0,943) fica bem acima da meta de 0,80. O
modelo comete **10 erros em 298 vídeos**, contra 15 da ResNet-18 + GRU oficial.

## P2 — Que combinação distingue melhor?

### Validação cruzada (F1 médio, IC 95% corrigido)

| Classificador | ResNet-18 | ViT-B/16 |
|---|---:|---:|
| Regressão logística | 0,955 [0,943; 0,967] | **0,968** [0,954; 0,983] |
| Random Forest | 0,944 [0,927; 0,961] | 0,959 [0,947; 0,971] |
| LSTM | 0,958 [0,945; 0,971] | 0,965 [0,952; 0,977] |
| GRU | 0,955 [0,935; 0,975] | 0,963 [0,949; 0,977] |
| Transformer temporal | 0,949 [0,931; 0,968] | 0,961 [0,942; 0,980] |

### Teste (F1, IC 95% por bootstrap por grupo)

| Classificador | ResNet-18 | ViT-B/16 |
|---|---:|---:|
| Regressão logística | 0,963 [0,938; 0,984] | **0,966** [0,943; 0,986] |
| Random Forest | 0,939 [0,908; 0,965] | 0,954 [0,926; 0,977] |
| LSTM | 0,963 [0,938; 0,984] | 0,964 [0,939; 0,985] |
| GRU | 0,949 [0,920; 0,974] | 0,952 [0,926; 0,975] |
| Transformer temporal | 0,953 [0,925; 0,977] | 0,959 [0,933; 0,982] |

### As 13 comparações confirmatórias

- **ViT × ResNet (H2a):** a ViT fica à frente com os 5 classificadores na CV
  (+0,7 a +1,5 ponto de F1), mas **nenhuma diferença é significativa após
  Holm** (menor p corrigido = 0,59; sem correção, só o Random Forest dá
  p = 0,046). No teste, McNemar com p ≥ 0,27 em todas.
- **Classificador × regressão logística (H2b):** nenhum dos 8 contrastes é
  significativo. Os modelos temporais (LSTM, GRU, Transformer) **não superam**
  o classificador linear sobre a média dos quadros, com nenhum dos dois
  extratores. O Random Forest tende a ficar abaixo (ResNet no teste: −2,5
  pontos, IC [−5,0; −0,3], McNemar p = 0,057, p de Holm 0,75).

**Leitura:** com 1.698 vídeos de desenvolvimento, todos os modelos ficam entre
0,94 e 0,97 de F1, e as diferenças entre eles são menores que a incerteza.
Nem a atenção espacial (ViT) nem a atenção ou recorrência temporal
(Transformer temporal, LSTM, GRU) trazem ganho **estatisticamente
demonstrável**. A tendência a favor da ViT é consistente (5 de 5), mas não
passa no critério pré-registrado.

## Análise exploratória dos erros (não confirmatória)

Dos 15 erros da ResNet-18 + GRU oficial (Etapa 7), quantos cada modelo acerta:

| Modelo | Acertos dos 15 |
|---|---:|
| **ViT + regressão logística** | **12** |
| ViT + GRU / LSTM / Random Forest | 10 |
| ViT + Transformer | 9 |
| ResNet + Random Forest | 8 |
| ResNet + regressão logística | 7 |
| ResNet + LSTM / Transformer / GRU | 5 / 4 / 3 |

A ViT corrige **todos os casos de "atalho de cenário"** da análise anterior:
o boxe (V_408: P passa de 0,16 para 0,96), a largada de 100 m (NV_20: de 0,92
para 0,19) e o homem sentado na sala das encenações (NV_359: de 0,71 para
0,00). Continuam errados: V_33 (cena noturna escura), V_671 (empurra-empurra
no futebol australiano) e NV_565 (jogadores agrupados).

**Cuidado:** os 15 erros foram escolhidos por serem erros da ResNet; parte da
"correção" é regressão à média. O número que compara os modelos de forma
justa é o total de erros no teste (10 × 15) e os testes acima, que não são
significativos.

## Mapas: onde cada modelo se apoia (`fig_mapas_resnet_vit.png`)

- **Grad-CAM da ViT** (tokens 14×14 na entrada do último bloco, comparação
  justa com o Grad-CAM 7×7 da ResNet): mais espalhado e com resolução maior.
  Em V_906 e V_1 cai sobre as pessoas em luta. No boxe, cobre o corpo dos
  lutadores e parte do ringue, e a ViT decide "violência" (P = 0,96), ao
  contrário da ResNet, que se apoiava no tablado.
- **Atenção da ViT (rollout):** difusa e muitas vezes no fundo, inclusive em
  vídeos de briga. É uma limitação conhecida do rollout: ele mostra para onde a
  informação flui ao montar o token CLS, não o que decide a classe. Por isso,
  o Grad-CAM é o mapa que deve ser usado para comparar os modelos.
- **Correção registrada:** a primeira versão do Grad-CAM da ViT usava os tokens
  na saída do último bloco, onde o token CLS já não depende dos tokens de
  imagem (gradiente zero, mapas vazios). Foi corrigido para a entrada do último
  bloco, conferindo que a característica recalculada é idêntica à extraída
  (diferença máxima 0,0).

## P3 — Dado que há violência, é esporte ou não?

**Rótulos:** 997 vídeos violentos rotulados pelo anotador A (250 esporte, 746
fora, 1 indefinido). Concordância com o anotador B numa amostra cega de 100
vídeos: **κ = 0,974** [0,913; 1,000], 99 de 100 iguais (critério do
protocolo: κ ≥ 0,60). Sem os 3 códigos que o anotador A tinha visto (desvio 1):
κ = 0,974.

| | Acurácia balanceada | IC 95% |
|---|---:|---|
| Controle: classe majoritária | 0,500 | – |
| Controle: regra "só pelo formato" | 0,827 | – |
| **ViT + regressão logística, CV** | **0,996** | [0,990; 1,001] |
| **ViT + regressão logística, teste (149 violentos, 37 de esporte)** | **0,996** | [0,986; 1,000] |

- Contra o melhor controle: **+0,169** na CV (IC [0,161; 0,176], p de Holm
  < 0,001) e **+0,230** no teste (McNemar: 22 × 1, p < 0,001).
- **Não é atalho de formato:** dentro dos vídeos de formato original, onde o
  formato não ajuda, a acurácia balanceada continua em 0,996 (CV) e 0,995
  (teste).
- **Sim:** dado que há violência, o modelo distingue quase perfeitamente se ela
  acontece num contexto esportivo. O esporte deixa marcas visuais fortes
  (campo, quadra, uniformes, árbitro, placar, transmissão).

## Execução e desvios

- Extração da ViT na CPU desta máquina (cerca de 1h10). Na workstation02 a
  extração derrubou a máquina (provável pico de energia ou temperatura da GPU),
  e ela ficou fora do ar. Todo o experimento foi feito aqui; a reprodução na
  workstation02 fica pendente.
- O único desvio do protocolo está registrado na Seção 9 dele (exposição
  parcial de metadados do anotador B), sem efeito no κ.
- Relato completo: todos os 20 modelos (10 por tarefa) aparecem nos arquivos
  `cv_*_resumo.csv`, `teste_*_metricas.csv` e `*_comparacoes.csv`.

## Arquivos

| Arquivo | Conteúdo |
|---|---|
| `cv_violencia.csv`, `cv_contexto.csv` | 150 linhas cada: métricas por dobra |
| `cv_*_resumo.csv`, `cv_*_comparacoes.csv` | médias, IC e testes corrigidos |
| `teste_*_metricas.csv`, `teste_*_comparacoes.csv`, `teste_*_predicoes.csv` | teste com bootstrap e McNemar |
| `modelo_final_*.json` | registro antes do teste |
| `concordancia.json` | κ entre anotadores |
| `fig_mapas_resnet_vit.png`, `mapas/` | mapas comparativos |
