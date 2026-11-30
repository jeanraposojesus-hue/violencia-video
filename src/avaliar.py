"""Etapa 7 - Avaliacao no teste (uma unica vez) e analise de erros.

1. Limiar de decisao fixado SO pela validacao: para cada modelo (e cada
   semente da GRU), o limiar entre 0,05 e 0,95 que maximiza o F1 de validacao.
2. Teste: acuracia, precisao, recall, F1, matriz de confusao; F1 so em cenas
   externas e F1 por formato. GRU: media +- desvio nas 3 sementes.
3. Teste de McNemar (exato) entre o baseline e a GRU (cada semente e voto da
   maioria das 3 sementes).
4. Grava results/teste_metricas.json, results/teste_tabela.md,
   results/teste_predicoes.csv e results/fig_matrizes_confusao.png.

A GRU embaralhada foi treinada com a ordem dos quadros sorteada; no teste ela
recebe os quadros tambem sorteados (permutacao fixa, semente 300).

Uso (a partir da raiz do projeto):
    python src/avaliar.py
"""
import json
import sys
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import binomtest
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score)

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))
from modelo_gru import ClassificadorGRU  # noqa: E402
from treinar_gru import carregar, embaralhar_quadros  # noqa: E402

FEAT = RAIZ / "data" / "features"
RES = RAIZ / "results"
SEMENTES = [0, 1, 2]
LIMIARES = np.round(np.arange(0.05, 0.96, 0.01), 2)


def escolher_limiar(y_val, p_val):
    f1s = [f1_score(y_val, p_val >= t) for t in LIMIARES]
    return float(LIMIARES[int(np.argmax(f1s))]), float(max(f1s))


def metricas(y, pred, meta):
    m = {"acuracia": accuracy_score(y, pred), "precisao": precision_score(y, pred),
         "recall": recall_score(y, pred), "f1": f1_score(y, pred),
         "matriz": confusion_matrix(y, pred, labels=[0, 1]).tolist()}
    ext = (meta.ambiente == "externo").values
    m["f1_externo"] = f1_score(y[ext], pred[ext])
    m["acuracia_externo"] = accuracy_score(y[ext], pred[ext])
    m["acuracia_interno"] = accuracy_score(y[(meta.ambiente == "interno").values],
                                           pred[(meta.ambiente == "interno").values])
    for f in ("224_fmp4", "original"):
        i = (meta.formato == f).values
        m[f"f1_{f}"] = f1_score(y[i], pred[i])
    return m


def prob_gru(arquivo, X):
    m = ClassificadorGRU()
    m.load_state_dict(torch.load(arquivo))
    m.eval()
    with torch.no_grad():
        return torch.sigmoid(m(X)).numpy()


def mcnemar(y, pred_a, pred_b):
    """McNemar exato: so os videos em que um modelo acerta e o outro erra."""
    a_certo, b_certo = pred_a == y, pred_b == y
    so_a, so_b = int((a_certo & ~b_certo).sum()), int((~a_certo & b_certo).sum())
    p = binomtest(so_a, so_a + so_b, 0.5).pvalue if so_a + so_b else 1.0
    return {"so_baseline_acerta": so_a, "so_gru_acerta": so_b, "p_valor": round(float(p), 4)}


def main():
    meta = pd.read_csv(RAIZ / "splits" / "test.csv")
    Xva, yva = carregar(FEAT, "val")
    Xte, yte = carregar(FEAT, "test")
    yva, yte = yva.numpy().astype(int), yte.numpy().astype(int)
    assert (np.load(FEAT / "test.npz")["ids"] == meta.video_id.values).all()

    modelos = {}  # nome -> lista de (limiar, f1_val, prob_teste) por semente
    clf = joblib.load(RES / "baseline.joblib")
    pv = clf.predict_proba(Xva.numpy().mean(1))[:, 1]
    pt = clf.predict_proba(Xte.numpy().mean(1))[:, 1]
    modelos["Baseline (media temporal)"] = [(*escolher_limiar(yva, pv), pt)]

    for nome, prefixo, emb in [("GRU (3 sementes)", "gru", False),
                               ("GRU com quadros embaralhados", "gru_emb", True)]:
        Xv = embaralhar_quadros(Xva, 200) if emb else Xva
        Xt = embaralhar_quadros(Xte, 300) if emb else Xte
        modelos[nome] = []
        for s in SEMENTES:
            arq = RES / f"{prefixo}_s{s}.pt"
            modelos[nome].append((*escolher_limiar(yva, prob_gru(arq, Xv)), prob_gru(arq, Xt)))

    # Metricas no teste
    resultado, pred_salvas = {}, {"video_id": meta.video_id, "rotulo": yte}
    for nome, rodadas in modelos.items():
        por_rodada = []
        for k, (lim, f1v, pt) in enumerate(rodadas):
            pred = (pt >= lim).astype(int)
            m = metricas(yte, pred, meta)
            m.update(limiar=lim, f1_val_no_limiar=f1v)
            por_rodada.append(m)
            tag = nome.split(" ")[0].lower() + ("_emb" if "embaralh" in nome else "")
            pred_salvas[f"prob_{tag}_s{k}" if len(rodadas) > 1 else "prob_baseline"] = pt.round(4)
            pred_salvas[f"pred_{tag}_s{k}" if len(rodadas) > 1 else "pred_baseline"] = pred
        chaves = [c for c in por_rodada[0] if c != "matriz"]
        resumo = {c: {"media": float(np.mean([r[c] for r in por_rodada])),
                      "desvio": float(np.std([r[c] for r in por_rodada], ddof=1)) if len(por_rodada) > 1 else 0.0}
                  for c in chaves}
        resultado[nome] = {"resumo": resumo, "por_semente": por_rodada}

    # Voto da maioria das 3 sementes da GRU (para McNemar, matriz e analise de erros)
    pred_df = pd.DataFrame(pred_salvas)
    pred_df["pred_gru_voto"] = (pred_df[[f"pred_gru_s{s}" for s in SEMENTES]].sum(axis=1) >= 2).astype(int)
    pred_df["prob_gru_media"] = pred_df[[f"prob_gru_s{s}" for s in SEMENTES]].mean(axis=1).round(4)
    resultado["GRU voto da maioria"] = {"resumo": {k: {"media": v, "desvio": 0.0} for k, v in
                                                   metricas(yte, pred_df.pred_gru_voto.values, meta).items()
                                                   if k != "matriz"},
                                        "matriz": confusion_matrix(yte, pred_df.pred_gru_voto).tolist()}
    pred_df = pred_df.merge(meta[["video_id", "formato", "ambiente", "duracao_s", "caminho", "n_quadros"]],
                            on="video_id")
    pred_df.to_csv(RES / "teste_predicoes.csv", index=False)

    testes = {f"baseline x GRU s{s}": mcnemar(yte, pred_df.pred_baseline.values,
                                              pred_df[f"pred_gru_s{s}"].values) for s in SEMENTES}
    testes["baseline x GRU voto"] = mcnemar(yte, pred_df.pred_baseline.values, pred_df.pred_gru_voto.values)
    resultado["mcnemar"] = testes

    (RES / "teste_metricas.json").write_text(json.dumps(resultado, indent=1, default=float))

    # Tabela principal
    def fmt(r, c):
        v = r["resumo"][c]
        return f"{v['media']:.3f}" + (f" +- {v['desvio']:.3f}" if v["desvio"] else "")

    cols = [("acuracia", "Acuracia"), ("precisao", "Precisao"), ("recall", "Recall"), ("f1", "F1"),
            ("f1_externo", "F1 so cenas externas"), ("f1_224_fmp4", "F1 224_fmp4"),
            ("f1_original", "F1 original")]
    linhas = ["| Modelo | Limiar | " + " | ".join(n for _, n in cols) + " |",
              "|---|---|" + "---:|" * len(cols)]
    for nome in ["Baseline (media temporal)", "GRU (3 sementes)", "GRU com quadros embaralhados",
                 "GRU voto da maioria"]:
        r = resultado[nome]
        lim = "/".join(f"{x['limiar']:.2f}" for x in r.get("por_semente", [])) or "-"
        linhas.append(f"| {nome} | {lim} | " + " | ".join(fmt(r, c) for c, _ in cols) + " |")
    n_ext = int((meta.ambiente == "externo").sum())
    tabela = ("# Etapa 7 - Teste (aberto uma unica vez)\n\n"
              f"{len(meta)} videos de teste; {n_ext} em cenas externas. Limiares fixados na validacao.\n\n"
              + "\n".join(linhas) + "\n\n## McNemar (exato)\n\n| Comparacao | so baseline acerta | so GRU acerta | p |\n|---|---:|---:|---:|\n"
              + "\n".join(f"| {k} | {v['so_baseline_acerta']} | {v['so_gru_acerta']} | {v['p_valor']} |"
                          for k, v in testes.items()) + "\n")
    (RES / "teste_tabela.md").write_text(tabela, encoding="utf-8")
    print(tabela)

    # Matrizes de confusao lado a lado
    fig, eixos = plt.subplots(1, 2, figsize=(9, 4))
    for ax, (titulo, pred) in zip(eixos, [("Baseline (media temporal)", pred_df.pred_baseline),
                                          ("GRU (voto da maioria, 3 sementes)", pred_df.pred_gru_voto)]):
        cm = confusion_matrix(yte, pred, labels=[0, 1])
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.sum() / 2)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=16,
                        color="white" if cm[i, j] > cm.sum() / 4 else "black")
        ax.set_xticks([0, 1], ["Nao violento", "Violento"])
        ax.set_yticks([0, 1], ["Nao violento", "Violento"])
        ax.set(xlabel="Predito", ylabel="Real", title=titulo)
    fig.suptitle(f"Matrizes de confusao no teste ({len(meta)} videos)")
    fig.tight_layout()
    fig.savefig(RES / "fig_matrizes_confusao.png", dpi=150)


if __name__ == "__main__":
    main()
