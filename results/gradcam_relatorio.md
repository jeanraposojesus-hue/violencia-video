# Grad-CAM: onde o modelo olha

Script: `src/gradcam.py`. Figuras: `results/gradcam/` (uma por video mais
`gradcam_resumo.png`). Modelo explicado: a media das 3 GRUs da Etapa 6 sobre a
ResNet-18 congelada, com o mesmo limiar da demonstracao (0,53). As
probabilidades reproduzem exatamente as do teste (por exemplo NV_20: 0,92;
NV_359: 0,71; V_408: 0,16).

## Metodo

- **Onde (Grad-CAM):** o gradiente da decisao final atravessa a GRU e chega a
  ultima camada convolucional da ResNet (7x7x512) em cada um dos 16 quadros.
  Os pesos congelados nao impedem isso, entao o mapa explica a decisao da GRU,
  nao so o que a CNN reconhece. Ele mostra as regioes que levaram a classe
  prevista e e normalizado dentro de cada quadro.
- **Quando (oclusao):** o vetor de um quadro e trocado pela media dos 16 e
  mede-se a queda do logit (a evidencia antes da sigmoide, que nao satura).
- **Descartado:** gradiente x entrada para a importancia temporal. A GRU e
  muito nao linear, e essa aproximacao contradizia a probabilidade (no V_1,
  P = 0,93, os quadros da queda apareciam empurrando para "nao violencia").

## O que os mapas mostram

| Video | Decisao | O que se ve |
|---|---|---|
| V_1 (treino, violento) | violencia, P = 0,93 | Os quadros da agressao e da queda (3,5–6,6 s) sustentam a decisao; o mapa cai sobre os dois homens atracados. O inicio (conversa) puxa levemente para nao violencia. |
| NV_1 (treino, mesma sala) | nao violencia, P = 0,01 | Na maioria dos quadros nao ha regiao a favor de "nao violencia": a decisao vem da **ausencia** de pistas de briga. |
| V_906 (teste, briga em escola) | violencia, P = 1,00 | Saturado: retirar qualquer quadro quase nao muda nada. A evidencia esta espalhada por muitos quadros. |
| NV_311 (teste, sinuca) | nao violencia, P = 0,01 | O mapa fica na mesa verde e no cenario. Como no NV_1, quase todos os quadros estao "sem evidencia". |
| V_408 (teste, boxe, perdido) | nao violencia, P = 0,16 | A favor de "nao violencia", o mapa cai no **ringue**: tablado azul, cordas, logotipos e espaco vazio, nao nos lutadores. Nos quadros do nocaute (1,6–3,2 s) a evidencia de violencia sobe, mas o contexto esportivo vence. |
| NV_20 (teste, largada de 100 m, alarme falso) | violencia, P = 0,92 | Os quadros iniciais, com corpos borrados e agachados em close, sustentam "violencia"; o mapa cai nos corpos e pernas. O ultimo quadro, com os corredores ao longe, puxa forte para "nao violencia", mas nao basta. |
| NV_359 (teste, sala das encenacoes, alarme falso) | violencia, P = 0,71 | O mapa fica na parte de baixo do quadro (pernas, cadeira e chao da sala) e nunca no rosto. A evidencia cresce nos ultimos quadros, quando o homem se mexe. E coerente com o atalho de cenario e postura apontado na Etapa 7. |

## Conclusoes

1. **Nos acertos, o modelo olha para as pessoas e a interacao** (V_1), nao
   para elementos aleatorios.
2. **Nos erros, o contexto pesa mais que a acao.** O ringue "vence" o nocaute
   (V_408); corpos borrados em close parecem briga (NV_20); a sala e a postura
   das encenacoes geram alerta (NV_359). E a mesma conclusao da analise de
   erros, agora com evidencia visual.
3. **"Nao violencia" e o padrao do modelo:** em videos normais com P perto de
   0, quase nao ha regiao a favor dessa classe. O modelo decide pela ausencia
   de pistas de briga.
4. **Peso maior no fim do clipe:** nos videos com P intermediario (NV_20,
   NV_359, V_1), o ultimo quadro costuma ter o maior efeito na oclusao. A GRU
   decide pelo estado final e da mais peso aos quadros recentes, uma forma de
   uso do tempo que nao envolve movimento.

## Limitacoes

- O mapa tem resolucao 7x7, ampliada: indica regioes, nao contornos.
- Em P saturado (perto de 0 ou 1), gradientes e oclusao ficam pequenos;
  "sem evidencia" quer dizer que nenhuma regiao favorece a classe naquele
  quadro.
- Grad-CAM e oclusao sao aproximacoes da explicacao, nao provas; a oclusao
  depende da escolha do substituto (aqui, a media do video).
- Sao 7 videos escolhidos a dedo (acertos e erros tipicos), nao uma
  estatistica sobre o teste.
