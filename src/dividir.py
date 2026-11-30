"""Etapa 2 - Divisao 70/15/15 sem vazamento.

Le data/auditoria.csv, descarta os excluidos e divide por GRUPO de duplicatas
(nenhum grupo em dois conjuntos), estratificando por classe x formato.
StratifiedGroupKFold com 20 dobras: 14 -> treino, 3 -> validacao, 3 -> teste.

Grava splits/train.csv, splits/val.csv, splits/test.csv e
results/divisao_resumo.md.

Uso (a partir da raiz do projeto):
    python src/dividir.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

RAIZ = Path(__file__).resolve().parent.parent
SEMENTE = 42


def main():
    df = pd.read_csv(RAIZ / "data" / "auditoria.csv")
    df = df[~df.excluido].reset_index(drop=True)
    rotulos_amb = RAIZ / "data" / "ambiente_rotulos.csv"  # rotulado a mao (so o teste)
    if rotulos_amb.exists():
        df = df.merge(pd.read_csv(rotulos_amb), on="video_id", how="left")
    estrato = df.rotulo.astype(str) + "_" + df.formato

    sgkf = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=SEMENTE)
    dobra = np.zeros(len(df), dtype=int)
    for k, (_, idx) in enumerate(sgkf.split(df, estrato, df.grupo)):
        dobra[idx] = k
    df["split"] = np.select([dobra < 14, dobra < 17], ["train", "val"], "test")

    assert df.groupby("grupo").split.nunique().max() == 1, "grupo dividido entre conjuntos"
    assert df.video_id.is_unique

    (RAIZ / "splits").mkdir(exist_ok=True)
    for s in ["train", "val", "test"]:
        df[df.split == s].to_csv(RAIZ / "splits" / f"{s}.csv", index=False)

    ordem = ["train", "val", "test"]
    t1 = pd.crosstab(df.split, df.classe, margins=True, margins_name="Total").reindex(ordem + ["Total"])
    t1["% do total"] = (100 * t1.Total / len(df)).round(1)
    t2 = pd.crosstab([df.split], [df.classe, df.formato]).reindex(ordem)
    t3 = df.groupby("split").agg(grupos=("grupo", "nunique"),
                                 videos_em_grupos_multiplos=("tamanho_grupo", lambda s: int((s > 1).sum()))
                                 ).reindex(ordem)
    texto = ("# Divisao 70/15/15 (por grupo, estratificada por classe x formato)\n\n"
             f"{len(df)} videos validos, semente {SEMENTE}.\n\n"
             "## Videos por conjunto e classe\n\n" + t1.to_markdown() +
             "\n\n## Por classe e formato\n\n" + t2.to_markdown() +
             "\n\n## Grupos\n\n" + t3.to_markdown() + "\n")
    if "ambiente" in df.columns:
        t4 = pd.crosstab([df.split], [df.ambiente.fillna("nao rotulado")]).reindex(ordem)
        texto += "\n## Ambiente\n\n" + t4.to_markdown() + "\n"
    (RAIZ / "results" / "divisao_resumo.md").write_text(texto, encoding="utf-8")
    print(texto)


if __name__ == "__main__":
    main()
