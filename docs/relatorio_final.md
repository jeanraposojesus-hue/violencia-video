# Detecção de violência em vídeos por visão computacional

**CEFET/RJ — Processamento de Sinais II** · Professor: Gabriel Matos Araújo<br>
Aluno: _(preencher)_ · Matrícula: _(preencher)_

> Todos os números vêm dos arquivos em `results/` e podem ser reproduzidos com os
> comandos do `README.md`. Os experimentos comparativos seguem um protocolo
> pré-registrado (`docs/protocolo_experimentos.md`).

---

## 1. Introdução e pergunta de pesquisa

A análise manual de imagens de câmeras exige atenção contínua, e agressões físicas
podem durar poucos segundos e se confundir com movimentos comuns, como corridas,
esportes e aglomerações. Este trabalho desenvolve, em Python, um protótipo que
classifica vídeos curtos em **com indícios de violência física** e **sem indícios
de violência**, e que sinaliza trechos suspeitos em vídeos mais longos para
revisão humana.

**Pergunta de pesquisa (P1):** é possível distinguir indícios de agressões físicas
de movimentos não violentos usando apenas informações visuais e temporais?

Duas perguntas complementares orientam os experimentos:

- **P2.** Que combinação de extrator visual (uma CNN ou um Vision Transformer, com
  atenção) e classificador (sem ordem temporal, ou com recorrência ou atenção no
  tempo) distingue melhor?
- **P3.** Dado que há violência, é possível distinguir violência em **contexto
  esportivo** de violência **fora do esporte**? A análise de erros mostrou que o
  esporte é a principal fonte de confusão.

## 2. Dataset

**Real Life Violence Situations (RLVS)**, Kaggle, versão 1 (Soliman et al., 2019):
1.000 vídeos de violência e 1.000 sem violência, coletados do YouTube. Licença:
"Data files © Original Authors"; uso estritamente acadêmico, sem redistribuição
(`docs/dataset.md`).

### 2.1 Inventário

- 2.000 vídeos legíveis, nenhum excluído por erro de leitura. A contagem de quadros
  foi feita lendo cada vídeo até o fim e bateu com o cabeçalho em todos.
- Duração mediana de **5,0 s** nas duas classes (Q1–Q3: 4,9–5,0 s).
- 7 vídeos com erros leves de decodificação H.264 (NV_355 a NV_363), mantidos.

![Figura 1 — Duração dos vídeos por classe (valores acima de 7 s somados na última barra).](../results/fig_duracao.png)

### 2.2 Auditoria de duplicatas

Cada vídeo recebeu uma assinatura de 3 *perceptual hashes* (quadros a 25%, 50% e
75% da duração). Pares com distância mediana de Hamming ≤ 16 foram agrupados por
union-find. O limiar foi calibrado inspecionando mosaicos: até 16, os pares eram
trechos consecutivos de um mesmo vídeo do YouTube; a partir de 18 surgiam grupos
de cenas diferentes.

Resultado: 1.723 grupos, 108 deles com mais de um vídeo (381 vídeos), e 14 pares
de arquivos idênticos byte a byte.

**Exclusões (4 vídeos, restam 1.996):** três compilações com mais de 60 s e o
V_504, cópia idêntica do NV_226 (uma partida de tênis) com o rótulo oposto.

### 2.3 Divisão sem vazamento

Divisão 70/15/15 **por grupo** (nenhum grupo em dois conjuntos), estratificada
por classe e formato (`StratifiedGroupKFold`, semente 42). Treino e validação
formam o **desenvolvimento** (1.698 vídeos), usado na validação cruzada; o
**teste** (298 vídeos) ficou separado.

| conjunto | não violentos | violentos | total |
|---|---:|---:|---:|
| treino | 699 | 700 | 1.399 |
| validação | 151 | 148 | 299 |
| teste | 149 | 149 | 298 |

### 2.4 Representatividade e atalhos

Dois desequilíbrios entre as classes podem servir de atalho para o modelo:

- **Formato técnico:** 75% dos não violentos, contra 20% dos violentos, são um
  lote re-codificado em 224×224 (FMP4).
- **Ambiente** (rotulado à mão nos 298 vídeos de teste): 66% dos violentos são
  cenas externas, contra 24% dos não violentos.

Por isso, os resultados também são reportados por formato e só em cenas externas
(135 vídeos de teste).

### 2.5 Rótulo de contexto (esporte × fora do esporte)

O RLVS não tem esse rótulo. Os 997 vídeos violentos foram rotulados a partir de 4
quadros por vídeo, seguindo um guia escrito antes da anotação: **esporte** é a
violência num contexto esportivo organizado (partida, ringue, quadra, campo, com
uniformes, árbitro, torcida ou placar); **fora do esporte** é rua, escola, loja,
transporte, festa ou filme.

- Anotador A (assistente): 997 vídeos, em ordem aleatória → **250 esporte, 746
  fora, 1 indefinido**.
- Anotador B (aluno): uma amostra aleatória de 100 vídeos, **às cegas** (códigos
  anônimos, sem ver os rótulos de A).
- **Concordância: κ de Cohen = 0,974** (IC 95%: 0,913 a 1,000), 99 de 100 vídeos
  iguais, acima do critério pré-registrado (κ ≥ 0,60).

O esporte se concentra no lote 224×224: 85% desses vídeos violentos são de
esporte, contra 10% nos originais. Esse atalho é controlado na Seção 4.4.

## 3. Método

### 3.1 O vídeo como sinal amostrado no tempo

Cada vídeo é reduzido a **16 quadros igualmente espaçados**, redimensionados para
224×224, convertidos para RGB e normalizados com a média e o desvio do ImageNet.

A taxa efetiva de amostragem é 16 dividido pela duração: **3,2 quadros/s** na
mediana (intervalo de 0,33 s entre amostras), contra cerca de 29 quadros/s no
original. É uma subamostragem temporal forte: eventos mais curtos que o intervalo
entre amostras, como um soco, podem não ser capturados. A taxa também varia entre
vídeos, de 1,4 a 8,0 quadros/s.

![Figura 2 — Os 16 quadros amostrados de um vídeo violento (V_1) e de um não violento (NV_1), filmados na mesma sala, com as mesmas pessoas.](../results/fig_16_quadros.png)

### 3.2 Extratores visuais (congelados)

Os dois extratores foram pré-treinados com os mesmos dados (ImageNet-1k,
torchvision) e ficam congelados. Assim, a diferença entre eles vem da arquitetura:

| Extrator | Como olha a imagem | Saída por quadro |
|---|---|---|
| **ResNet-18** (CNN) | filtros convolucionais locais, que só nas últimas camadas cobrem a imagem toda | 512 valores |
| **ViT-B/16** (Vision Transformer) | divide a imagem em 196 blocos de 16×16 pixels; a **autoatenção** relaciona qualquer bloco com qualquer outro desde a primeira camada | 768 valores (token CLS) |

A hipótese para a ViT: violência é **interação entre pessoas** (a mão de uma
atingindo a outra), e a atenção relaciona regiões distantes da imagem diretamente.

As características foram extraídas uma única vez por vídeo; cada vídeo vira uma
matriz 16×512 (ResNet) ou 16×768 (ViT).

### 3.3 Classificadores

Cinco classificadores, sobre as mesmas características, com o mesmo orçamento de
ajuste (4 configurações cada):

- **Sem ordem temporal:** regressão logística e Random Forest (500 árvores),
  sobre a **média** dos 16 vetores. A média é a mesma em qualquer ordem dos
  quadros.
- **Com ordem temporal:** LSTM e GRU (recorrentes) e um **Transformer temporal**
  (2 camadas de atenção entre os 16 quadros, com posição aprendida e token CLS).
  As redes usam Adam, BCE e parada antecipada.

### 3.4 Protocolo de avaliação

O protocolo foi escrito e registrado no git **antes** de qualquer resultado:

- **Validação cruzada k-fold aninhada, repetida e por grupo:** 5 dobras × 3
  repetições = **15 avaliações por modelo**, as mesmas dobras para todos, sem que
  um grupo de duplicatas apareça em duas dobras. Dentro de cada partição de
  treino, uma divisão interna (80/20) escolhe a configuração e o limiar de
  decisão; a dobra avaliada nunca participa do ajuste.
- **Estatística:** teste t corrigido para validação cruzada repetida (Nadeau &
  Bengio, 2003), porque as 15 avaliações compartilham dados; correção de
  Holm-Bonferroni para as 13 comparações confirmatórias (α = 0,05).
- **Modelo final:** o de maior F1 médio na validação cruzada, registrado no git
  antes de abrir o teste.
- **Teste:** cada modelo é avaliado **uma única vez**, com IC 95% por bootstrap por
  grupo de duplicatas (10.000 reamostragens) e McNemar exato entre pares.

A primeira análise do trabalho (ResNet-18 com baseline e GRU, sem validação
cruzada) foi mantida e aparece na Seção 4.3.

## 4. Resultados

### 4.1 Validação cruzada: os 10 modelos

![Figura 3 — F1 na validação cruzada dos 10 modelos (média de 15 dobras e IC 95% corrigido).](../results/exp/fig_cv_f1.png)

| Classificador | ResNet-18 | ViT-B/16 |
|---|---:|---:|
| Regressão logística | 0,955 [0,943; 0,967] | **0,968** [0,954; 0,983] |
| Random Forest | 0,944 [0,927; 0,961] | 0,959 [0,947; 0,971] |
| LSTM | 0,958 [0,945; 0,971] | 0,965 [0,952; 0,977] |
| GRU | 0,955 [0,935; 0,975] | 0,963 [0,949; 0,977] |
| Transformer temporal | 0,949 [0,931; 0,968] | 0,961 [0,942; 0,980] |

- **ViT × ResNet:** a ViT fica à frente com os 5 classificadores (+0,7 a +1,5
  ponto de F1), mas **nenhuma diferença é significativa após Holm** (menor p
  corrigido = 0,59).
- **Classificadores × regressão logística:** nenhum dos 8 contrastes é
  significativo. LSTM, GRU e Transformer temporal **não superam** o classificador
  linear sobre a média dos quadros, com nenhum dos dois extratores.

### 4.2 Teste: o modelo final

O modelo de maior F1 na validação cruzada, **ViT-B/16 + regressão logística**, foi
registrado e avaliado no teste uma única vez:

| | Acurácia | Precisão | Recall | F1 | F1 só cenas externas | AUC |
|---|---:|---:|---:|---:|---:|---:|
| **ViT + regressão logística** | 0,966 | 0,966 | 0,966 | **0,966** [0,943; 0,986] | 0,970 | 0,996 |
| ResNet + regressão logística | 0,963 | 0,954 | 0,973 | 0,963 [0,938; 0,984] | 0,965 | 0,991 |
| ResNet + GRU (análise inicial) | 0,944 | 0,950 | 0,937 | 0,944 | 0,947 | – |

- O modelo final erra **10 dos 298 vídeos** (5 violentos perdidos e 5 alarmes
  falsos), contra 15 da ResNet + GRU da análise inicial.
- No teste, nenhuma das 13 comparações é significativa (McNemar, p ≥ 0,27 em ViT ×
  ResNet), o que confirma a validação cruzada.

### 4.3 O papel da ordem temporal (análise inicial)

Antes dos experimentos comparativos, a ResNet-18 foi usada com dois modelos e uma
versão de controle, ajustados numa única divisão treino/validação:

| Modelo (ResNet-18, teste) | F1 |
|---|---:|
| Baseline sem ordem (média + logística) | 0,942 |
| GRU (3 sementes) | 0,944 ± 0,003 |
| GRU com os quadros embaralhados | 0,956 ± 0,006 |

A GRU empata com o baseline (McNemar p = 0,625), e embaralhar os quadros não
piora o resultado. A validação cruzada confirma esse padrão: nos dois extratores,
os modelos temporais (LSTM, GRU, Transformer) não superam a média dos quadros.

![Figura 4 — Matrizes de confusão no teste da análise inicial: baseline e GRU (voto da maioria das 3 sementes).](../results/fig_matrizes_confusao.png)

### 4.4 Esporte × fora do esporte (P3)

Mesmos 10 modelos e o mesmo protocolo, só com os vídeos violentos (847 no
desenvolvimento e 149 no teste, 37 deles de esporte). Métrica: acurácia
balanceada, porque as classes são desequilibradas.

| | Acurácia balanceada |
|---|---:|
| Controle: classe majoritária | 0,500 |
| Controle: regra "só pelo formato" | 0,827 |
| ViT + regressão logística, validação cruzada | 0,996 [0,990; 1,001] |
| **ViT + regressão logística, teste** | **0,996** [0,986; 1,000] |

- O modelo supera o melhor controle em **+0,169** na validação cruzada (IC
  [0,161; 0,176], p de Holm < 0,001) e acerta 22 vídeos de teste que a regra do
  formato erra, contra 1 no sentido oposto (McNemar p < 0,001).
- Dentro dos vídeos de **formato original**, onde o atalho não ajuda, a acurácia
  balanceada continua em 0,995 no teste.

### 4.5 Demonstração

`python src/demo.py video.mp4` divide o vídeo em janelas de 5 s (a mediana do
RLVS) com passo de 2,5 s. Cada janela passa pela ResNet-18 e pela média das 3
GRUs da análise inicial, com limiar de 0,53 escolhido na validação. O script
imprime os intervalos, por exemplo `00:23-00:26 prob. máx. 0,90`, gera o gráfico e
grava o vídeo anotado. Num vídeo de 32 s montado com clipes difíceis do teste, a
demonstração reproduziu os acertos e os erros da avaliação.

![Figura 5 — Demonstração: probabilidade por janela de 5 s, trechos sinalizados (vermelho) e violência real (verde).](../results/demo/montagem_2_probabilidade.png)

## 5. Análise de erros e explicabilidade

### 5.1 Os erros da análise inicial

Os 15 erros da ResNet + GRU no teste foram assistidos e classificados
(`data/erros_causas_teste.csv`):

| Causa provável | Falsos positivos | Falsos negativos |
|---|---:|---:|
| Cena noturna ou escura | 0 | 2 |
| Esporte ou brincadeira parecida com briga | 2 | 5 |
| Aglomeração ou corrida | 2 | 0 |
| Outra | 2 | 2 |

O esporte foi a principal confusão (7 de 15), nos dois sentidos: o RLVS rotula
brigas em jogos e até boxe em ringue como violência, e jogadas com contato como
não violência. Houve também **atalhos de cenário**: um homem apenas sentado na
sala onde foram encenadas brigas recebeu P = 0,71.

![Figura 6 — Exemplos de erros da análise inicial. Em cima, violentos perdidos: boxe em ringue e cena de filme escura. Embaixo, alarmes falsos: largada de 100 m e jogadores de futebol australiano.](../results/fig_erros_exemplos.jpg)

### 5.2 Onde cada modelo olha: Grad-CAM ResNet × ViT

O **Grad-CAM** (Selvaraju et al., 2017) propaga o gradiente da decisão até a última
camada do extrator e mostra, em cada quadro, as regiões que mais levaram à
decisão. Foi aplicado aos dois modelos: na ResNet, à última camada convolucional
(grade 7×7); na ViT, aos 196 tokens de imagem na entrada do último bloco de
atenção (grade 14×14).

![Figura 7 — Grad-CAM no quadro mais decisivo: ResNet-18 × ViT-B/16, e a atenção da ViT (rollout). Em cima, um acerto dos dois; no meio e embaixo, dois erros da ResNet que a ViT corrige.](../results/exp/fig_mapas_3.png)

- **Nos acertos, os dois modelos olham para as pessoas em luta.**
- **Nos erros da ResNet, o cenário pesava mais que a ação:** no boxe, a ResNet se
  apoiou no tablado e no ringue e decidiu "não violência" (P = 0,16); a ViT
  cobre o corpo dos lutadores e decide "violência" (P = 0,96). Na largada de
  100 m, a ResNet tomou os corpos borrados em close por briga (P = 0,92); a ViT
  decide "não violência" (P = 0,19).
- **A ViT corrige 12 dos 15 erros da análise inicial**, inclusive todos os
  atalhos de cenário (boxe, largada e homem sentado: P passa de 0,71 para 0,00).
  Continuam errados uma cena noturna escura e dois lances de futebol australiano.
- **Cuidado:** esses 15 vídeos foram escolhidos por serem erros da ResNet; parte
  da melhora é regressão à média. A comparação justa é a da Seção 4, em que a
  diferença não é significativa.
- O mapa de atenção da ViT (*attention rollout*) é difuso e muitas vezes cai no
  fundo, mesmo em vídeos de briga: ele mostra como a informação flui até o token
  CLS, não o que decide a classe. Por isso, a comparação usa o Grad-CAM.

## 6. Limitações e ética

- **Origem dos dados:** os vídeos do YouTube têm direitos dos autores originais, e
  as pessoas filmadas não consentiram com este uso. O trabalho é estritamente
  acadêmico: os vídeos não são redistribuídos e apenas quadros reduzidos ilustram
  o relatório.
- **Generalização:** formato técnico e ambiente estão desequilibrados entre as
  classes, e o dataset não representa câmeras de vigilância brasileiras (ângulo
  alto, baixa resolução, noite).
- **Rótulos por vídeo inteiro:** a agressão pode ocupar só parte do clipe. A
  fronteira entre esporte com contato e violência é ambígua no próprio dataset.
- **Duplicatas:** o hash perceptual não detecta a mesma briga filmada de outro
  ângulo.
- **Tamanho:** com 298 vídeos de teste, 1 ponto de F1 equivale a 2 ou 3 vídeos; as
  diferenças entre modelos ficaram menores que essa incerteza.
- **Rótulo de contexto:** feito a partir de 4 quadros por vídeo; a concordância
  foi medida numa amostra de 100 vídeos.
- **Explicabilidade:** os mapas cobrem 7 vídeos escolhidos a dedo; são indícios
  do comportamento do modelo, não uma estatística.
- **Execução:** os experimentos comparativos rodaram em CPU (4 núcleos). A
  reprodução em GPU ficou pendente porque a máquina do laboratório ficou
  indisponível; as etapas anteriores reproduziram de forma idêntica entre as duas
  máquinas.
- **Uso:** a saída é uma estimativa para **revisão humana obrigatória**. O sistema
  não identifica pessoas, não faz reconhecimento facial e não comprova crimes.

## 7. Conclusão

**Sim, é possível distinguir indícios de agressão física de movimentos não
violentos usando informações visuais e temporais.** O modelo final, escolhido só
pela validação cruzada, chega a **F1 = 0,966 no teste** (IC 95%: 0,943 a 0,986),
0,970 nas cenas externas, muito acima da meta de 0,80. Os 10 modelos testados
ficam entre 0,94 e 0,97.

Sobre como chegar lá (P2), a análise rigorosa mostrou que:

1. O **extrator com atenção (ViT)** fica à frente da CNN com os 5 classificadores
   e corrige os erros de cenário, mas a vantagem (cerca de 1 ponto de F1) não é
   estatisticamente demonstrável com este dataset.
2. **Modelar a ordem dos quadros não acrescentou desempenho:** LSTM, GRU e
   Transformer temporal empatam com uma regressão logística sobre a média dos
   quadros. Um único quadro de briga já é muito característico, e a subamostragem
   a cerca de 3 quadros/s perde os movimentos rápidos.

E, dado que há violência (P3), o modelo distingue **quase perfeitamente** se ela
acontece num contexto esportivo (acurácia balanceada de 0,996), sem depender do
atalho de formato.

**Trabalhos futuros:** características de movimento (fluxo óptico, CNNs 3D,
transformers de vídeo com atenção entre quadros), amostragem mais densa, ajuste
fino do extrator e avaliação em vídeos de câmeras reais com rótulos por trecho.

## Referências

- M. Soliman, M. Kamal, M. Nashed, Y. Mostafa, B. Chawky, D. Khattab. "Violence
  Recognition from Videos using Deep Learning Techniques". Proc. 9th ICICIS,
  Cairo, pp. 79–84, 2019.
- K. He, X. Zhang, S. Ren, J. Sun. "Deep Residual Learning for Image
  Recognition". CVPR, 2016.
- A. Dosovitskiy et al. "An Image is Worth 16x16 Words: Transformers for Image
  Recognition at Scale". ICLR, 2021.
- K. Cho et al. "Learning Phrase Representations using RNN Encoder–Decoder for
  Statistical Machine Translation". EMNLP, 2014.
- S. Hochreiter, J. Schmidhuber. "Long Short-Term Memory". Neural Computation,
  9(8), 1997.
- A. Vaswani et al. "Attention Is All You Need". NeurIPS, 2017.
- L. Breiman. "Random Forests". Machine Learning, 45, 2001.
- C. Nadeau, Y. Bengio. "Inference for the Generalization Error". Machine
  Learning, 52, 2003.
- S. Holm. "A Simple Sequentially Rejective Multiple Test Procedure".
  Scandinavian Journal of Statistics, 6(2), 1979.
- J. Cohen. "A Coefficient of Agreement for Nominal Scales". Educational and
  Psychological Measurement, 20(1), 1960.
- R. R. Selvaraju et al. "Grad-CAM: Visual Explanations from Deep Networks via
  Gradient-based Localization". ICCV, 2017.
- S. Abnar, W. Zuidema. "Quantifying Attention Flow in Transformers". ACL, 2020.
- Q. McNemar. "Note on the sampling error of the difference between correlated
  proportions or percentages". Psychometrika, 12(2), 1947.
