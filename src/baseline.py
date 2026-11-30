"""Etapa 5 - Baseline sem ordem temporal.

Faz a MEDIA dos 16 vetores de cada video ((16, 512) -> (512,)): a media da o
mesmo resultado em qualquer ordem dos quadros, entao descarta o tempo. Treina
uma regressao logistica com padronizacao e escolhe C pela validacao (F1).

O teste NAO e usado aqui (so na Etapa 7).

Grava results/baseline.joblib e results/baseline.json.

Uso (a partir da raiz do projeto):
    python src/baseline.py [--pasta data/features]
"""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

RAIZ = Path(__file__).resolve().parent.parent
VALORES_C = [0.0001, 0.001, 0.01, 0.1, 1, 10]


def carregar(pasta, split):
    d = np.load(Path(pasta) / f"{split}.npz")
    return d["X"].mean(axis=1), d["y"]  # media temporal


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pasta", default=str(RAIZ / "data" / "features"))
    a = ap.parse_args()

    Xtr, ytr = carregar(a.pasta, "train")
    Xva, yva = carregar(a.pasta, "val")
    print(f"treino {Xtr.shape}, validacao {Xva.shape}")

    resultados, melhor = [], None
    for C in VALORES_C:
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000))
        clf.fit(Xtr, ytr)
        p_tr, p_va = clf.predict(Xtr), clf.predict(Xva)
        r = {"C": C, "f1_treino": f1_score(ytr, p_tr), "f1_val": f1_score(yva, p_va),
             "acuracia_val": accuracy_score(yva, p_va)}
        resultados.append(r)
        print(f"C={C:<7}: F1 treino = {r['f1_treino']:.3f} | F1 val = {r['f1_val']:.3f}")
        if melhor is None or r["f1_val"] > melhor[0]["f1_val"]:
            melhor = (r, clf)

    r, clf = melhor
    p_va = clf.predict(Xva)
    resumo = {
        "modelo": "StandardScaler + LogisticRegression sobre a media dos 16 vetores (512)",
        "C_escolhido": r["C"],
        "validacao": {"f1": round(f1_score(yva, p_va), 4),
                      "acuracia": round(accuracy_score(yva, p_va), 4),
                      "precisao": round(precision_score(yva, p_va), 4),
                      "recall": round(recall_score(yva, p_va), 4)},
        "busca_C": [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in x.items()}
                    for x in resultados],
        "features": str(Path(a.pasta).resolve().relative_to(RAIZ)) if Path(a.pasta).resolve().is_relative_to(RAIZ) else a.pasta,
    }
    joblib.dump(clf, RAIZ / "results" / "baseline.joblib")
    (RAIZ / "results" / "baseline.json").write_text(json.dumps(resumo, indent=2))
    print(f"\nC escolhido = {r['C']}  |  validacao: {resumo['validacao']}")


if __name__ == "__main__":
    main()
