"""Avaliacao no teste, uma unica vez por modelo (protocolo, Secao 6.2 e 7).

1. Exige results/exp/modelo_final_<tarefa>.json (escolhido pela CV, antes do
   teste) e se recusa a rodar sem ele.
2. Para cada um dos 10 modelos: selecao da Secao 5 sobre o desenvolvimento
   inteiro, modelo congelado, aplicado ao teste uma vez.
3. Metricas com IC 95% por bootstrap por grupo de duplicatas (10.000
   reamostragens); F1 so nas cenas externas (violencia); por formato.
4. Comparacoes confirmatorias por McNemar exato com Holm e diferenca de F1 com
   IC por bootstrap pareado.

Saidas: results/exp/teste_<tarefa>_metricas.csv, _comparacoes.csv, _predicoes.csv
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))
from exp_cv import EXTRATORES, dados  # noqa: E402
from exp_estatistica import CLFS, holm  # noqa: E402
from exp_modelos import selecionar_e_treinar  # noqa: E402

N_BOOT = 10000


def dados_teste(tarefa, extrator):
    pasta = RAIZ / "data" / EXTRATORES[extrator]
    d = np.load(pasta / "test.npz")
    meta = pd.read_csv(RAIZ / "splits" / "test.csv")
    assert (meta.video_id.values == d["ids"]).all()
    X, y = d["X"].astype(np.float32), meta.rotulo.values
    if tarefa == "contexto":
        ctx = pd.read_csv(RAIZ / "data" / "anotacao" / "contexto_anotador_A.csv")
        meta = meta.merge(ctx, on="video_id", how="left")
        sel = (meta.rotulo == 1).values & meta.contexto_A.isin(["esporte", "fora"]).values
        X, meta = X[sel], meta[sel].reset_index(drop=True)
        y = (meta.contexto_A == "esporte").astype(int).values
    return X, y.astype(int), meta


def medir(y, p, pred):
    return {"f1": f1_score(y, pred, zero_division=0), "acuracia": accuracy_score(y, pred),
            "acuracia_balanceada": balanced_accuracy_score(y, pred),
            "precisao": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred, zero_division=0),
            "auc": roc_auc_score(y, p) if len(set(y)) > 1 else np.nan}


def bootstrap_grupos(grupos, n=N_BOOT, semente=42):
    """Indices de reamostragem de grupos inteiros (com reposicao)."""
    rng = np.random.default_rng(semente)
    ug, inv = np.unique(grupos, return_inverse=True)
    membros = [np.where(inv == g)[0] for g in range(len(ug))]
    for _ in range(n):
        esc = rng.integers(0, len(ug), len(ug))
        yield np.concatenate([membros[g] for g in esc])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tarefa", choices=["violencia", "contexto"], required=True)
    a = ap.parse_args()
    reg = RAIZ / "results" / "exp" / f"modelo_final_{a.tarefa}.json"
    if not reg.exists():
        raise SystemExit(f"Registre o modelo final antes de abrir o teste: {reg}")
    final = json.loads(reg.read_text())
    metrica = "f1" if a.tarefa == "violencia" else "acuracia_balanceada"

    preds, probs, info = {}, {}, {}
    for e in EXTRATORES:
        X, y, estrato, grupos, _ = dados(a.tarefa, e)
        Xt, yt, meta = dados_teste(a.tarefa, e)
        for c in CLFS:
            prob, lim, cfg, vint = selecionar_e_treinar(c, X, y, estrato, grupos, a.tarefa)
            p = prob(Xt)
            nome = f"{e}/{c}"
            probs[nome], preds[nome] = p, (p >= lim).astype(int)
            info[nome] = {"limiar": lim, "config": cfg}
            print(f"{nome}: {cfg} limiar={lim} {metrica}={medir(yt, p, preds[nome])[metrica]:.3f}", flush=True)

    gr = meta.grupo.values
    amostras = list(bootstrap_grupos(gr))
    linhas = []
    for nome in preds:
        base = medir(yt, probs[nome], preds[nome])
        boot = {k: [] for k in base}
        for i in amostras:
            if len(set(yt[i])) < 2:
                continue
            for k, v in medir(yt[i], probs[nome][i], preds[nome][i]).items():
                boot[k].append(v)
        linha = {"modelo": nome, **info[nome], "final": nome == final["modelo"]}
        for k, v in base.items():
            lo, hi = np.nanpercentile(boot[k], [2.5, 97.5])
            linha[k], linha[f"{k}_ic95"] = v, f"[{lo:.3f}; {hi:.3f}]"
        if a.tarefa == "violencia":
            ext = (meta.ambiente == "externo").values
            linha["f1_externo"] = f1_score(yt[ext], preds[nome][ext])
        for f in ("224_fmp4", "original"):
            m = meta.formato.values == f
            linha[f"{metrica}_{f}"] = (f1_score if metrica == "f1" else balanced_accuracy_score)(
                yt[m], preds[nome][m]) if len(set(yt[m])) > 1 else np.nan
        linhas.append(linha)
    tab = pd.DataFrame(linhas).sort_values(metrica, ascending=False)
    tab.to_csv(RAIZ / "results" / "exp" / f"teste_{a.tarefa}_metricas.csv", index=False)
    pd.DataFrame({"video_id": meta.video_id, "y": yt, **{f"pred_{k}": v for k, v in preds.items()},
                  **{f"prob_{k}": np.round(v, 4) for k, v in probs.items()}}).to_csv(
        RAIZ / "results" / "exp" / f"teste_{a.tarefa}_predicoes.csv", index=False)

    pares = []
    if a.tarefa == "violencia":
        pares += [(f"vit_b_16/{c}", f"resnet18/{c}") for c in CLFS]
        pares += [(f"{e}/{c}", f"{e}/logistica") for e in EXTRATORES for c in CLFS[1:]]
    else:
        fmt = (meta.formato.values == "224_fmp4").astype(int)
        X, y, _, _, mdev = dados("contexto", "resnet18")
        fdev = (mdev.formato.values == "224_fmp4").astype(int)
        regra = {f: int(y[fdev == f].mean() >= 0.5) for f in (0, 1)}
        preds["controle/so_formato"] = np.array([regra[f] for f in fmt])
        pares.append((final["modelo"], "controle/so_formato"))
    comp = []
    for m1, m2 in pares:
        c1, c2 = preds[m1] == yt, preds[m2] == yt
        b, c = int((c1 & ~c2).sum()), int((~c1 & c2).sum())
        p = binomtest(b, b + c, 0.5).pvalue if b + c else 1.0
        fn = f1_score if metrica == "f1" else balanced_accuracy_score
        dif = fn(yt, preds[m1]) - fn(yt, preds[m2])
        db = [fn(yt[i], preds[m1][i]) - fn(yt[i], preds[m2][i]) for i in amostras if len(set(yt[i])) > 1]
        lo, hi = np.percentile(db, [2.5, 97.5])
        comp.append({"comparacao": f"{m1} - {m2}", "so_1_acerta": b, "so_2_acerta": c,
                     "p_mcnemar": p, f"dif_{metrica}": dif, "ic95_inf": lo, "ic95_sup": hi})
    comp = pd.DataFrame(comp)
    comp["p_holm"] = holm(comp.p_mcnemar.values)
    comp.to_csv(RAIZ / "results" / "exp" / f"teste_{a.tarefa}_comparacoes.csv", index=False)
    pd.set_option("display.width", 220)
    print(tab.drop(columns=["config"]).round(3).to_string(index=False))
    print(comp.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
