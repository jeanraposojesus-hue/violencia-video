# Protocolo pré-registrado — experimentos comparativos (branch `exp-vit`)

Registrado no git **antes** de qualquer resultado dos modelos novos. Toda
mudança posterior entra na seção "Desvios do protocolo", com data e motivo.

## 1. Perguntas e hipóteses

- **P1 (principal).** É possível distinguir indícios de agressão física de
  movimentos não violentos usando apenas informações visuais e temporais?
  - Critério: o modelo final escolhido na Seção 6.2 tem **F1 no teste com
    limite inferior do IC de 95% acima de 0,80** (a meta da proposta).
- **P2.** Que combinação de extrator visual e classificador distingue melhor?
  - H2a: o extrator com atenção (ViT-B/16) difere da ResNet-18 em F1, com o
    mesmo classificador (teste bilateral).
  - H2b: cada classificador difere da regressão logística em F1, com o mesmo
    extrator (teste bilateral).
- **P3.** Dado que há violência, é possível distinguir violência **em
  contexto esportivo** de violência **fora do esporte**?
  - Critério: acurácia balanceada na validação cruzada acima da do melhor
    classificador trivial (classe majoritária e regra "só pelo formato"), com
    diferença significativa (Seção 7).

## 2. Dados

- RLVS, 1.996 vídeos válidos após as exclusões da Etapa 2.
- **Desenvolvimento** = treino + validação da Etapa 2 (1.698 vídeos).
  **Teste** = 298 vídeos, já separados na Etapa 2.
- O teste foi usado uma vez, na Etapa 7, para três modelos sobre a ResNet-18:
  baseline, GRU e GRU embaralhada. Esses modelos não são alterados. Os modelos
  novos são avaliados no teste **uma única vez**, depois do congelamento
  descrito na Seção 6.2.
- Grupos de duplicatas (pHash, limiar 16) e coluna `formato` da Etapa 2;
  `ambiente` rotulado à mão só no teste.

## 3. Extratores visuais (congelados)

| Nome | Arquitetura | Pré-treino | Saída por quadro |
|---|---|---|---|
| resnet18 | CNN (convolução) | ImageNet-1k, torchvision `IMAGENET1K_V1` | 512 (média global da layer4) |
| vit_b_16 | Transformer (autoatenção, blocos de 16×16 pixels) | ImageNet-1k, torchvision `IMAGENET1K_V1` | 768 (token CLS após o último bloco) |

Mesma entrada para os dois: 16 quadros igualmente espaçados, 224×224
(INTER_AREA, sem corte), RGB, normalização do ImageNet. O mesmo pré-treino
isola o efeito da arquitetura.

## 4. Classificadores e orçamento de ajuste

Os 5 classificadores usam as mesmas características. Cada um testa **4
configurações**, o mesmo orçamento para todos.

| Classificador | Entrada | Grade (4 configurações) | Fixos |
|---|---|---|---|
| Regressão logística (baseline) | média dos 16 vetores, padronizada | C ∈ {0,001; 0,01; 0,1; 1} | `max_iter=5000` |
| Random Forest | média dos 16 vetores | max_features ∈ {sqrt; 0,1} × min_samples_leaf ∈ {1; 5} | 500 árvores |
| LSTM | sequência 16 × D | oculto ∈ {64; 128} × dropout ∈ {0,3; 0,5} | 1 camada; saída do último estado |
| GRU | sequência 16 × D | oculto ∈ {64; 128} × dropout ∈ {0,3; 0,5} | 1 camada; saída do último estado |
| Transformer temporal | sequência 16 × D | d_model ∈ {64; 128} × dropout ∈ {0,1; 0,3} | projeção linear D→d_model; posição aprendida; token CLS; 2 camadas; 4 cabeças; FFN = 2×d_model |

Redes (LSTM, GRU, Transformer): BCEWithLogitsLoss, Adam (lr 1e-3, weight
decay 1e-4), lotes de 32, até 60 épocas, parada antecipada pelo F1 da
validação interna (paciência 8, guarda a melhor época).

## 5. Seleção, limiar e sementes (dentro de cada partição de treino)

1. A partição de treino é dividida, por grupo e estratificada por classe ×
   formato, em 80% para ajuste e 20% para validação interna.
2. Cada uma das 4 configurações é treinada no ajuste (redes: semente 0) e
   avaliada pelo F1 da validação interna. Vence a de maior F1; empates vão
   para a configuração mais simples, a primeira da tabela.
3. A configuração vencedora é treinada de novo no ajuste: redes com sementes
   0, 1 e 2, tomando a **média das probabilidades** das 3; modelos
   determinísticos uma vez. Para o Random Forest, a semente é 0.
4. O **limiar** é o de maior F1 na validação interna, numa grade de 0,05 a
   0,95 com passo 0,01.
5. O modelo do passo 3, com o limiar do passo 4, é aplicado aos dados
   avaliados.

## 6. Avaliação

### 6.1 Validação cruzada (P2, confirmatória)

- Desenvolvimento, StratifiedGroupKFold com 5 dobras, estratos classe ×
  formato, grupos de duplicatas; **3 repetições** (sementes 0, 1 e 2), ou
  seja, **15 dobras externas por modelo**, as mesmas para todos.
- A Seção 5 roda dentro de cada partição de treino externa; a dobra externa
  só é usada para medir.
- Métrica primária: **F1 da classe violência**. Secundárias: AUC-ROC (sem
  limiar), acurácia, precisão, recall.
- **Comparações confirmatórias (13):** 5 de ViT × ResNet, uma por
  classificador (H2a); 8 de classificador × regressão logística, 4 por
  extrator (H2b).
- **Teste:** t corrigido para validação cruzada repetida (Nadeau & Bengio,
  2003; Bouckaert & Frank, 2004) sobre as 15 diferenças de F1 por dobra,
  com a correção n_teste/n_treino = 1/4. Relata-se a diferença média, o IC
  de 95% corrigido e o p.
- **Múltiplas comparações:** Holm-Bonferroni sobre as 13, α = 0,05.

### 6.2 Teste (P1 e confirmação da P2)

- Para cada um dos 10 modelos (2 extratores × 5 classificadores), a Seção 5
  roda uma vez sobre o desenvolvimento inteiro (ajuste 80% e validação
  interna 20%). O modelo resultante é **congelado** e avaliado no teste
  **uma única vez**.
- Métricas com **IC de 95% por bootstrap por grupo** (10.000 reamostragens
  de grupos de duplicatas, percentis): F1, AUC, acurácia, precisão, recall e
  F1 só nas cenas externas.
- As mesmas 13 comparações por **McNemar exato**, com Holm; diferença de F1
  com IC por bootstrap pareado.
- **Modelo final da P1:** o de maior F1 médio na validação cruzada (6.1),
  escolhido **antes** de abrir o teste e registrado em
  `results/exp/modelo_final.json`.

### 6.3 Exploratório (não confirmatório)

- Quantos dos 15 erros da ResNet-18 + GRU (Etapa 7) cada modelo corrige.
- Mapas nos mesmos 7 vídeos da análise Grad-CAM: Grad-CAM da ResNet,
  Grad-CAM da ViT (tokens 14×14 do último bloco) e *attention rollout* da ViT
  (Abnar & Zuidema, 2020).
- Resultados por formato e por ambiente.

## 7. P3 — violência em esporte × fora do esporte

- **Rótulo** (`contexto`) para os 1.000 vídeos violentos, segundo o guia
  abaixo. Os vídeos marcados "indefinido" são excluídos da tarefa.
  - **esporte:** a violência acontece num contexto esportivo organizado
    (partida, luta em ringue ou octógono, quadra, campo, pista), com sinais
    como uniformes, árbitro, torcida, placar ou transmissão. Inclui brigas
    entre jogadores e lutas de artes marciais em competição.
  - **fora do esporte:** rua, escola, loja, casa, transporte, festa, cena de
    filme ou série fora de contexto esportivo.
  - **indefinido:** não é possível decidir pelos quadros, ou o vídeo mistura
    os dois contextos.
- **Anotador A** (assistente) rotula os 1.000 vídeos com 4 quadros por vídeo.
  **Anotador B** (aluno) rotula, **sem ver os rótulos de A**, uma amostra
  aleatória de 100 vídeos violentos (semente 42), estratificada por formato.
  Relata-se o **kappa de Cohen** com IC de 95% por bootstrap. Se o kappa
  ficar abaixo de 0,60, o rótulo é considerado pouco confiável e a P3 é
  relatada como exploratória.
- **Tarefa:** classificar `contexto` (esporte = 1) entre os vídeos violentos
  rotulados. Mesmos 2 extratores × 5 classificadores, mesmas grades e mesma
  Seção 5. O critério de seleção e de limiar é a **acurácia balanceada**,
  porque as classes devem ser desequilibradas.
- **Avaliação:** validação cruzada repetida por grupo, como na 6.1, sobre os
  vídeos violentos do desenvolvimento, com estratos `contexto` × formato. Os
  vídeos violentos do teste são avaliados uma única vez, no fim, como na
  6.2.
- **Controles obrigatórios:** classe majoritária e regra "só pelo formato",
  porque esporte deve se concentrar no lote 224_fmp4. A comparação
  confirmatória é a do melhor modelo da validação cruzada contra o melhor
  controle (t corrigido). Resultados também separados por formato.
- Métricas: acurácia balanceada (primária), F1 de esporte, AUC, matriz de
  confusão.

## 8. Reprodutibilidade

- Sementes fixas: 0, 1 e 2 para as redes e as repetições; 42 para as
  amostragens.
- Versões: torch 2.11, torchvision 0.26, scikit-learn 1.9. Execução em CPU
  neste ambiente; a reprodução na workstation02 (GPU) pode variar na
  terceira casa decimal.
- Todos os modelos e configurações testados são relatados, inclusive os
  piores.

## 9. Desvios do protocolo

1. **2026-12-04: exposição parcial de metadados do anotador B ao anotador
   A.** Ao salvar os rótulos de B (sem ler o conteúdo), a listagem da
   ferramenta exibiu o tamanho em bytes de cada arquivo, o que indica o
   comprimento do rótulo, para os códigos A001–A050. O anotador A só conhece
   a correspondência código → vídeo de A001–A003 (vista ao testar o script
   de sorteio). Mitigação: A anota os 997 vídeos violentos em **ordem
   aleatória**, identificados apenas por um índice de página, sem consultar
   `data/anotacao/amostra_anotador_B.csv`; o kappa é calculado só depois de
   A terminar. Relata-se também o kappa sem A001–A003, como análise de
   sensibilidade.
