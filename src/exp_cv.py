"""Validacao cruzada aninhada, repetida e por grupo (protocolo, Secao 6.1 e 7).

Para cada tarefa, extrator e classificador: StratifiedGroupKFold(5) externo,
3 repeticoes (sementes 0, 1, 2) = 15 dobras, as mesmas para todos os modelos.
Dentro de cada particao de treino roda a selecao da Secao 5
(exp_modelos.selecionar_e_treinar); a dobra externa so mede.

Tarefas:
  violencia  todos os videos de desenvolvimento (treino + validacao da Etapa 2),
             estratos classe x formato
  contexto   so os violentos de desenvolvimento com rotulo esporte/fora do
             anotador A, estratos contexto x formato (esporte = 1)

Saida: results/exp/cv_<tarefa>.csv, uma linha por (extrator, classificador,
repeticao, dobra), com as metricas e a configuracao escolhida. O arquivo e
retomavel: linhas ja calculadas sao puladas.

Uso:
    python src/exp_cv.py --tarefa violencia
    python src/exp_cv.py --tarefa contexto
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))
from exp_modelos import CLASSIFICADORES, selecionar_e_treinar  # noqa: E402

EXTRATORES = {"resnet18": "features", "vit_b_16": "features_vit"}


def dados(tarefa, extrator):
    """Matriz de desenvolvimento (treino + validacao) com rotulo, estrato e grupo."""
    pasta = RAIZ / "data" / EXTRATORES[extrator]
    X = np.concatenate([np.load(pasta / f"{s}.npz")["X"] for s in ("train", "val")])
    ids = np.concatenate([np.load(pasta / f"{s}.npz")["ids"] for s in ("train", "val")])
    meta = pd.concat([pd.read_csv(RAIZ / "splits" / f"{s}.csv") for s in ("train", "val")])
    assert (meta.video_id.values == ids).all()
    meta = meta.reset_index(drop=True)
    if tarefa == "violencia":
        y = meta.rotulo.values
        sel = np.ones(len(meta), bool)
    else:
        ctx = pd.read_csv(RAIZ / "data" / "anotacao" / "contexto_anotador_A.csv")
        meta = meta.merge(ctx, on="video_id", how="left")
        sel = (meta.rotulo == 1).values & meta.contexto_A.isin(["esporte", "fora"]).values
        y = (meta.contexto_A == "esporte").astype(int).values
    meta, X, y = meta[sel].reset_index(drop=True), X[sel], y[sel]
    estrato = pd.Series(y).astype(str).values + "_" + meta.formato.values
    return X.astype(np.float32), y.astype(int), estrato, meta.grupo.values, meta


def metricas(y, p, limiar):
    pred = (p >= limiar).astype(int)
    return {"f1": f1_score(y, pred, zero_division=0), "acuracia": accuracy_score(y, pred),
            "acuracia_balanceada": balanced_accuracy_score(y, pred),
            "precisao": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred, zero_division=0),
            "auc": roc_auc_score(y, p) if len(set(y)) > 1 else np.nan}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tarefa", choices=["violencia", "contexto"], required=True)
    ap.add_argument("--extratores", nargs="+", default=list(EXTRATORES))
    ap.add_argument("--classificadores", nargs="+", default=list(CLASSIFICADORES))
    a = ap.parse_args()
    saida = RAIZ / "results" / "exp" / f"cv_{a.tarefa}.csv"
    saida.parent.mkdir(parents=True, exist_ok=True)
    feitas = pd.read_csv(saida) if saida.exists() else pd.DataFrame()
    chave = lambda e, c, r, k: f"{e}|{c}|{r}|{k}"  # noqa: E731
    ja = set(feitas.apply(lambda r: chave(r.extrator, r.classificador, r.repeticao, r.dobra), axis=1)) \
        if len(feitas) else set()

    for extrator in a.extratores:
        X, y, estrato, grupos, meta = dados(a.tarefa, extrator)
        print(f"[{a.tarefa}] {extrator}: {len(y)} videos, positivos={int(y.sum())}", flush=True)
        for rep in (0, 1, 2):
            sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=rep)
            for k, (itr, ite) in enumerate(sgkf.split(X, estrato, grupos)):
                for clf in a.classificadores:
                    if chave(extrator, clf, rep, k) in ja:
                        continue
                    t0 = time.time()
                    prob, lim, cfg, vint = selecionar_e_treinar(
                        clf, X[itr], y[itr], estrato[itr], grupos[itr], a.tarefa)
                    p = prob(X[ite])
                    linha = {"extrator": extrator, "classificador": clf, "repeticao": rep, "dobra": k,
                             "n_treino": len(itr), "n_teste": len(ite), "limiar": lim,
                             "config": json.dumps(cfg), "valor_interno": vint,
                             **metricas(y[ite], p, lim),
                             **{f"f1_{f}": f1_score(y[ite][meta.formato.values[ite] == f],
                                                     (p >= lim)[meta.formato.values[ite] == f],
                                                     zero_division=0)
                                for f in ("224_fmp4", "original")},
                             **{f"ba_{f}": balanced_accuracy_score(
                                 y[ite][meta.formato.values[ite] == f],
                                 (p >= lim)[meta.formato.values[ite] == f])
                                if len(set(y[ite][meta.formato.values[ite] == f])) > 1 else np.nan
                                for f in ("224_fmp4", "original")},
                             "segundos": round(time.time() - t0, 1)}
                    feitas = pd.concat([feitas, pd.DataFrame([linha])], ignore_index=True)
                    feitas.to_csv(saida, index=False)
                    print(f"  {extrator:9s} {clf:13s} rep{rep} dobra{k}: F1={linha['f1']:.3f} "
                          f"BA={linha['acuracia_balanceada']:.3f} AUC={linha['auc']:.3f} "
                          f"({linha['segundos']}s)", flush=True)


if __name__ == "__main__":
    main()
