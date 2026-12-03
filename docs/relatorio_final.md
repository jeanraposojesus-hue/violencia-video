# Detecção de violência em vídeos por visão computacional

**CEFET/RJ — Processamento de Sinais II** · Professor: Gabriel Matos Araújo<br>
Aluno: _(preencher)_ · Matrícula: _(preencher)_

> Rascunho montado a partir dos relatórios de cada etapa (`results/etapa*_relatorio.md`).
> Todos os números vêm dos arquivos em `results/` e podem ser reproduzidos com os
> comandos do `README.md`.

---

## 1. Introdução e pergunta de pesquisa

A análise manual de imagens de câmeras exige atenção contínua, e agressões físicas
podem durar poucos segundos e se confundir com movimentos comuns, como corridas,
esportes e aglomerações. Este trabalho desenvolve, em Python, um protótipo que
classifica vídeos curtos em **com indícios de violência física** e **sem indícios
de violência**, e que sinaliza trechos suspeitos em vídeos mais longos para
revisão humana.

**Pergunta:** é possível distinguir indícios de agressões físicas de movimentos
não violentos usando apenas informações visuais e temporais?

Para isolar o papel do tempo, o trabalho compara dois modelos que usam
**exatamente as mesmas características visuais**:

- um **baseline** que ignora a ordem dos quadros;
- uma **GRU** que lê os quadros em sequência.

## 2. Dataset

**Real Life Violence Situations (RLVS)**, Kaggle, versão 1 (Soliman et al., 2019):
1.000 vídeos de violência e 1.000 sem violência, coletados do YouTube. Licença:
"Data files © Original Authors"; uso estritamente acadêmico, sem redistribuição
(`docs/dataset.md`).

### 2.1 Inventário (Etapa 1)

- 2.000 vídeos legíveis, nenhum excluído por erro de leitura. A contagem de quadros
  foi feita lendo cada vídeo até o fim e bateu com o cabeçalho em todos.
- Duração mediana de **5,0 s** nas duas classes (Q1–Q3: 4,9–5,0 s).
- 7 vídeos com erros leves de decodificação H.264 (NV_355 a NV_363), mantidos.
- Figuras: `results/fig_duracao.png` e `results/fig_resolucao.png`.

![Figura 1 — Duração dos vídeos por classe (valores acima de 7 s somados na última barra).](../results/fig_duracao.png)

### 2.2 Auditoria de duplicatas (Etapa 2)

Cada vídeo recebeu uma assinatura de 3 *perceptual hashes* (quadros a 25%, 50% e
75% da duração). Pares com distância mediana de Hamming ≤ 16 foram agrupados por
union-find.

O limiar foi calibrado inspecionando mosaicos. Até 16, os pares encontrados eram
trechos consecutivos de um mesmo vídeo do YouTube (o mesmo jogo, episódio ou
aula). A partir de 18 surgiam grupos de cenas diferentes.

Resultado: 1.723 grupos, 108 deles com mais de um vídeo (381 vídeos). Foram
achados 14 pares de arquivos idênticos byte a byte.

**Exclusões (4 vídeos, restam 1.996):**

- três compilações longas, com mais de 60 s;
- V_504, cópia idêntica de NV_226 (uma partida de tênis) com o rótulo oposto.

### 2.3 Divisão sem vazamento

Divisão 70/15/15 **por grupo** (nenhum grupo em dois conjuntos), estratificada
por classe e formato (`StratifiedGroupKFold`, semente 42).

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

## 3. Método

### 3.1 O vídeo como sinal amostrado no tempo (Etapa 3)

Cada vídeo é reduzido a **16 quadros igualmente espaçados**, redimensionados para
224×224, convertidos para RGB e normalizados com a média e o desvio do ImageNet
(`results/fig_16_quadros.png`).

A taxa efetiva de amostragem é 16 dividido pela duração: **3,2 quadros/s** na
mediana (intervalo de 0,33 s entre amostras), contra cerca de 29 quadros/s no
original. É uma subamostragem temporal forte: eventos mais curtos que o intervalo
entre amostras, como um soco, podem não ser capturados. A taxa também varia entre
vídeos, de 1,4 a 8,0 quadros/s, de modo que cada passo da GRU corresponde a um
intervalo de tempo diferente.

![Figura 2 — Os 16 quadros amostrados de um vídeo violento (V_1) e de um não violento (NV_1), filmados na mesma sala, com as mesmas pessoas.](../results/fig_16_quadros.png)

### 3.2 Características visuais (Etapa 4)

Uma **ResNet-18 pré-treinada no ImageNet e congelada** (`fc = Identity`, modo
`eval`) transforma cada quadro em um vetor de 512 valores. Cada vídeo vira uma
matriz 16×512. As características foram extraídas uma única vez: 19 s numa RTX
5090, cerca de 9 min em CPU, com resultados equivalentes.

### 3.3 Modelos (Etapas 5 e 6)

- **Baseline sem ordem:** média dos 16 vetores, seguida de padronização e
  regressão logística. Como a média não depende da ordem dos quadros, o modelo
  descarta o tempo. C = 0,01, escolhido pelo F1 de validação.
- **GRU:** GRU(512→128), dropout 0,3, camada linear e saída por vídeo. Treino com
  BCEWithLogitsLoss, Adam (lr 1e-3, weight decay 1e-4), lotes de 32 e parada
  antecipada pelo F1 de validação (paciência 8), em **3 sementes**.
- **GRU com quadros embaralhados:** a mesma GRU, mas com a ordem dos 16 quadros
  sorteada em cada vídeo, no treino e na avaliação. Se a GRU usasse a ordem, o
  desempenho deveria cair.

Os hiperparâmetros, as épocas e os limiares de decisão foram escolhidos **apenas
na validação**. O teste foi aberto uma única vez, na Etapa 7.

## 4. Resultados

### 4.1 Validação

| modelo | F1 val |
|---|---:|
| Baseline | 0,973 |
| GRU | 0,973 ± 0,004 |
| GRU embaralhada | 0,974 ± 0,005 |

A GRU sobreajusta rápido: o F1 de treino chega a 1,0 por volta da época 8
(`results/fig_curvas_gru.png`). Variações com oculto 64 e dropout 0,5 não
melhoraram o resultado.

![Figura 3 — Curvas de perda e F1 da GRU nas 3 sementes (tracejado: treino; contínuo: validação).](../results/fig_curvas_gru.png)

### 4.2 Teste (tabela principal)

| Modelo | Acurácia | Precisão | Recall | F1 | F1 só cenas externas |
|---|---:|---:|---:|---:|---:|
| Baseline (média temporal) | 0,943 | 0,965 | 0,919 | 0,942 | 0,944 |
| GRU (3 sementes) | 0,944 ± 0,004 | 0,950 ± 0,014 | 0,937 ± 0,008 | 0,944 ± 0,003 | 0,947 ± 0,005 |
| GRU com quadros embaralhados | 0,956 ± 0,006 | 0,962 ± 0,013 | 0,951 ± 0,015 | 0,956 ± 0,006 | 0,948 ± 0,010 |

- **Meta:** todos os modelos superam a meta exploratória de F1 0,80.
- **Teste de McNemar** (baseline × GRU): p = 0,625 para o voto da maioria das 3
  sementes e p = 1,0 para cada semente. Nenhuma diferença é significativa; os
  modelos discordam em 4 a 9 vídeos de 298.
- **Matrizes de confusão** (`results/fig_matrizes_confusao.png`):
  - baseline: 12 violentos perdidos e 5 alarmes falsos;
  - GRU (voto): 9 violentos perdidos e 6 alarmes falsos.
- **Por formato:** a acurácia é igual nos dois (GRU: 95,0% e 94,9%). O F1 mais
  baixo no subconjunto 224×224 (0,85) vem de ele ter só 29 violentos em 140
  vídeos, não de mais erros.

![Figura 4 — Matrizes de confusão no teste: baseline e GRU (voto da maioria das 3 sementes).](../results/fig_matrizes_confusao.png)

### 4.3 Demonstração (Etapa 8)

`python src/demo.py video.mp4` divide o vídeo em janelas de 5 s (a mediana do
RLVS) com passo de 2,5 s. Cada janela passa pela ResNet-18 e pela média das 3
GRUs, e o limiar de 0,53 foi escolhido na validação. O script imprime os
intervalos, por exemplo `00:23-00:26 prob. máx. 0,90`, gera o gráfico
(`results/demo/*_probabilidade.png`) e, como opção, grava o vídeo anotado.

Ele foi testado em dois vídeos de cerca de 32 s montados com clipes do teste:

- **Montagem 1:** os 3 trechos violentos foram sinalizados. Um clipe não violento
  de 5 s entre dois violentos ficou dentro do intervalo, porque as janelas
  vizinhas misturam as cenas.
- **Montagem 2** (casos difíceis): V_381 e V_906 foram sinalizados; V_667 (choque
  no futebol australiano) passou despercebido; o trecho de NV_20 (largada de
  corrida) e parte de NV_565 geraram alerta, os mesmos erros da Etapa 7.

![Figura 5 — Demonstração na montagem 2: probabilidade por janela de 5 s, trechos sinalizados (vermelho) e violência real (verde).](../results/demo/montagem_2_probabilidade.png)

## 5. Análise de erros

Todos os 15 erros da GRU no teste foram assistidos e classificados
(`data/erros_causas_teste.csv`; `results/fig_erros_teste_1.jpg` e `_2.jpg`):

| Causa provável | Falsos positivos | Falsos negativos |
|---|---:|---:|
| Cena noturna ou escura | 0 | 2 |
| Baixa resolução | 0 | 0 |
| Oclusão no enquadramento | 0 | 0 |
| Esporte ou brincadeira parecida com briga | 2 | 5 |
| Aglomeração ou corrida | 2 | 0 |
| Câmera tremida ou em movimento | 0 | 0 |
| Outra | 2 | 2 |

- **Esporte é a principal confusão, nos dois sentidos (7 de 15).** O RLVS rotula
  brigas em jogos e até boxe em ringue como violência, e jogadas com contato
  físico como não violência.
- **Escuridão:** em cenas noturnas de filme, a ação fica quase invisível.
- **Violência breve ou parada:** em V_381, a agressão ocupa só os últimos
  segundos; em V_3, um agarramento quase não tem movimento.
- **Atalho de cenário:** um homem apenas sentado na sala onde foram encenadas
  brigas recebeu P = 0,71.

![Figura 6 — Exemplos de erros da GRU. Em cima, violentos perdidos: boxe em ringue e cena de filme escura. Embaixo, alarmes falsos: largada de 100 m e jogadores de futebol australiano.](../results/fig_erros_exemplos.jpg)

### 5.1 Onde o modelo olha (Grad-CAM)

Para ver em que o modelo se apoia, aplicou-se **Grad-CAM** (Selvaraju et al.,
2017) ao modelo completo: o gradiente da decisão final (média dos logits das 3
GRUs) atravessa a GRU e chega à última camada convolucional da ResNet-18
(7×7×512) em cada um dos 16 quadros. Os pesos congelados não impedem esse
cálculo, então o mapa explica a decisão da GRU, e não só o que a CNN reconhece.
A importância de cada quadro foi medida por **oclusão**: o vetor do quadro é
trocado pela média do vídeo e mede-se a queda do logit. Gradiente × entrada foi
testado e descartado, porque, sendo a GRU muito não linear, a aproximação
contradizia a própria probabilidade. Foram analisados 7 vídeos, entre acertos e
erros típicos (`src/gradcam.py`; figuras em `results/gradcam/`).

![Figura 7 — Grad-CAM em três vídeos: em laranja, as regiões que mais levaram à decisão do modelo.](../results/fig_gradcam_painel.png)

- **Nos acertos, o modelo olha para as pessoas e a interação.** Em V_1, os
  quadros da agressão e da queda sustentam "violência", com o mapa sobre os dois
  homens atracados.
- **Nos erros, o contexto pesa mais que a ação.** No boxe (V_408), o que levou a
  "não violência" foi o ringue (tablado, cordas, logotipos), não os lutadores;
  nos quadros do nocaute a evidência de violência sobe, mas não vence. Na
  largada de 100 m (NV_20), os corpos agachados e borrados em close sustentam
  "violência". No homem sentado (NV_359), o mapa fica nas pernas, na cadeira e no
  chão da sala das encenações, nunca no rosto, o que reforça o atalho de cenário.
- **"Não violência" é o padrão do modelo:** em vídeos normais com P perto de 0
  (sinuca, NV_1), quase nenhum quadro tem região a favor dessa classe. O modelo
  decide pela ausência de pistas de briga.
- **O fim do clipe pesa mais:** nos casos com P intermediária, retirar o último
  quadro é o que mais muda a decisão. A GRU usa o tempo dessa forma, dando mais
  peso aos quadros recentes, mas sem captar movimento.

## 6. Limitações e ética

- **Origem dos dados:** os vídeos do YouTube têm direitos dos autores originais, e
  as pessoas filmadas não consentiram com este uso. O trabalho é estritamente
  acadêmico: os vídeos não são redistribuídos e apenas quadros reduzidos
  ilustram o relatório.
- **Generalização:** formato técnico e ambiente estão desequilibrados entre as
  classes, e o dataset não representa câmeras de vigilância brasileiras (ângulo
  alto, baixa resolução, noite). Os resultados não podem ser generalizados para
  essas câmeras sem nova avaliação.
- **Rótulos por vídeo inteiro:** a agressão pode ocupar só parte do clipe. A
  fronteira entre esporte com contato e violência é ambígua no próprio dataset.
- **Duplicatas:** o hash perceptual não detecta a mesma briga filmada de outro
  ângulo.
- **Tamanho do teste:** com 298 vídeos, 1 ponto de F1 equivale a 2 ou 3 vídeos.
- **Explicabilidade:** os mapas do Grad-CAM têm resolução 7×7, ficam fracos
  quando P está perto de 0 ou 1 e cobrem 7 vídeos escolhidos a dedo. São
  indícios do comportamento do modelo, não uma estatística.
- **Demonstração:** o modelo foi treinado com clipes curtos inteiros; em vídeos
  longos, as janelas de 5 s são uma aproximação.
- **Uso:** a saída é uma estimativa para **revisão humana obrigatória**. O sistema
  não identifica pessoas, não faz reconhecimento facial e não comprova crimes.

## 7. Conclusão

É possível distinguir indícios de agressão física de movimentos não violentos com
informação visual: **F1 ≈ 0,94 no teste**, também em cenas externas, acima da
meta de 0,80.

**A informação temporal, na forma usada aqui, não trouxe ganho mensurável.** A
GRU (F1 0,944 ± 0,003) empata com o baseline sem ordem (0,942), com McNemar
p ≥ 0,6. Treinar com os quadros embaralhados não piorou o resultado (0,956 ±
0,006).

Três fatores explicam esse resultado:

1. Um único quadro de briga já é muito característico.
2. A subamostragem a cerca de 3,2 quadros/s perde movimentos rápidos.
3. A ResNet-18 congelada descreve objetos, não movimento.

O Grad-CAM confirma essa leitura: nos acertos o modelo olha para as pessoas, mas
nos erros o cenário (ringue, sala, close de corpos) decide mais que a ação.

**Trabalhos futuros:** características de movimento (fluxo óptico, CNNs 3D),
amostragem mais densa (comparar 8, 16 e 32 quadros), *fine-tuning* da CNN e
avaliação em vídeos de câmeras reais com rótulos por trecho.

## Referências

- M. Soliman, M. Kamal, M. Nashed, Y. Mostafa, B. Chawky, D. Khattab. "Violence
  Recognition from Videos using Deep Learning Techniques". Proc. 9th ICICIS,
  Cairo, pp. 79–84, 2019.
- K. He, X. Zhang, S. Ren, J. Sun. "Deep Residual Learning for Image
  Recognition". CVPR, 2016.
- K. Cho et al. "Learning Phrase Representations using RNN Encoder–Decoder for
  Statistical Machine Translation". EMNLP, 2014.
- R. R. Selvaraju, M. Cogswell, A. Das, R. Vedantam, D. Parikh, D. Batra.
  "Grad-CAM: Visual Explanations from Deep Networks via Gradient-based
  Localization". ICCV, 2017.
- Q. McNemar. "Note on the sampling error of the difference between correlated
  proportions or percentages". Psychometrika, 12(2), 1947.
