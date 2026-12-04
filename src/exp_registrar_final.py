"""Registra o modelo final de cada tarefa ANTES de abrir o teste (protocolo, 6.2).

Regra pre-registrada: o modelo (extrator/classificador) de maior media da
metrica primaria nas 15 dobras da CV (F1 em violencia; acuracia balanceada em
contexto). Empate: o mais simples, na ordem logistica, random_forest, lstm,
gru, transformer, e resnet18 antes de vit_b_16.

Grava results/exp/modelo_final_<tarefa>.json com data/hora. Se o arquivo ja
existir, nao sobrescreve: o registro e feito uma unica vez.

Uso:
    python src/exp_registrar_final.py --tarefa violencia
"""
import argparse
import datetime as dt
import json
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
ORDEM_CLF = ["logistica", "random_forest", "lstm", "gru", "transformer"]
ORDEM_EXT = ["resnet18", "vit_b_16"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tarefa", choices=["violencia", "contexto"], required=True)
    a = ap.parse_args()
    saida = RAIZ / "results" / "exp" / f"modelo_final_{a.tarefa}.json"
    if saida.exists():
        print(f"Ja registrado (nao sobrescrevo): {saida.read_text()}")
        return
    metrica = "f1" if a.tarefa == "violencia" else "acuracia_balanceada"
    cv = pd.read_csv(RAIZ / "results" / "exp" / f"cv_{a.tarefa}.csv")
    g = cv.groupby(["extrator", "classificador"])[metrica].agg(["mean", "count"]).reset_index()
    incompletos = g[g["count"] != 15]
    if len(incompletos):
        raise SystemExit(f"CV incompleta, nao registro:\n{incompletos}")
    g["o_clf"] = g.classificador.map(ORDEM_CLF.index)
    g["o_ext"] = g.extrator.map(ORDEM_EXT.index)
    g = g.sort_values(["mean", "o_clf", "o_ext"], ascending=[False, True, True])
    v = g.iloc[0]
    reg = {"tarefa": a.tarefa, "modelo": f"{v.extrator}/{v.classificador}", "metrica": metrica,
           "media_cv": round(float(v["mean"]), 4),
           "registrado_em": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
           "regra": "maior media da metrica primaria nas 15 dobras; empate -> mais simples"}
    saida.write_text(json.dumps(reg, indent=1, ensure_ascii=False))
    print(json.dumps(reg, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
