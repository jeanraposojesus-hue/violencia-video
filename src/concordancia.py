"""P3 - Concordancia entre anotadores (protocolo, Secao 7 e desvio 1).

Le os rotulos do anotador B (pagina de anotacao, codigos A001..A100), liga cada
codigo ao video pelo arquivo da amostra e compara com o anotador A.

Relata: matriz de confusao, concordancia bruta, kappa de Cohen com IC de 95%
por bootstrap (10.000 reamostragens de videos), o mesmo sem A001-A003
(sensibilidade do desvio 1) e o kappa binario esporte x fora (sem os
indefinidos de qualquer anotador).

Saidas: data/anotacao/contexto_anotador_B.csv, results/exp/concordancia.json
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix

RAIZ = Path(__file__).resolve().parent.parent
CLASSES = ["esporte", "fora", "indefinido"]


def kappa_ic(a, b, n_boot=10000, semente=42):
    a, b = np.asarray(a), np.asarray(b)
    k = cohen_kappa_score(a, b, labels=sorted(set(a) | set(b)))
    rng = np.random.default_rng(semente)
    ks = []
    for _ in range(n_boot):
        i = rng.integers(0, len(a), len(a))
        if len(set(a[i]) | set(b[i])) > 1:
            ks.append(cohen_kappa_score(a[i], b[i], labels=sorted(set(a) | set(b))))
    lo, hi = np.percentile(ks, [2.5, 97.5])
    return {"kappa": round(float(k), 4), "ic95": [round(float(lo), 4), round(float(hi), 4)],
            "concordancia_bruta": round(float((a == b).mean()), 4), "n": int(len(a))}


def main():
    pasta_b = RAIZ / "data" / "anotacao" / "anotador_B_bruto" / "rotulos"
    b = pd.DataFrame([{"codigo": p.stem, "contexto_B": json.loads(p.read_text())["rotulo"]}
                      for p in sorted(pasta_b.glob("*.json"))])
    b["contexto_B"] = b.contexto_B.replace({"fora": "fora"})
    amostra = pd.read_csv(RAIZ / "data" / "anotacao" / "amostra_anotador_B.csv")
    a = pd.read_csv(RAIZ / "data" / "anotacao" / "contexto_anotador_A.csv")
    df = amostra.merge(b, on="codigo").merge(a, on="video_id")
    assert len(df) == 100, len(df)
    df[["codigo", "video_id", "formato", "contexto_B"]].to_csv(
        RAIZ / "data" / "anotacao" / "contexto_anotador_B.csv", index=False)

    res = {"tres_classes": kappa_ic(df.contexto_A, df.contexto_B),
           "sem_A001_A003": kappa_ic(df[~df.codigo.isin(["A001", "A002", "A003"])].contexto_A,
                                     df[~df.codigo.isin(["A001", "A002", "A003"])].contexto_B)}
    bin_ = df[(df.contexto_A != "indefinido") & (df.contexto_B != "indefinido")]
    res["binario_esporte_fora"] = kappa_ic(bin_.contexto_A, bin_.contexto_B)
    for f, g in df.groupby("formato"):
        res[f"formato_{f}"] = kappa_ic(g.contexto_A, g.contexto_B)
    cm = confusion_matrix(df.contexto_A, df.contexto_B, labels=CLASSES)
    res["matriz_A_linhas_B_colunas"] = {"classes": CLASSES, "valores": cm.tolist()}
    res["discordancias"] = df[df.contexto_A != df.contexto_B][
        ["codigo", "video_id", "formato", "contexto_A", "contexto_B"]].to_dict("records")
    res["criterio_protocolo"] = "kappa >= 0,60 para a P3 ser confirmatoria"
    (RAIZ / "results" / "exp").mkdir(parents=True, exist_ok=True)
    (RAIZ / "results" / "exp" / "concordancia.json").write_text(
        json.dumps(res, indent=1, ensure_ascii=False))

    print(pd.DataFrame(cm, index=[f"A:{c}" for c in CLASSES], columns=[f"B:{c}" for c in CLASSES]))
    for k in ("tres_classes", "sem_A001_A003", "binario_esporte_fora", "formato_224_fmp4", "formato_original"):
        r = res[k]
        print(f"{k:22s} kappa={r['kappa']:.3f} IC95=[{r['ic95'][0]:.3f}; {r['ic95'][1]:.3f}] "
              f"concordancia={r['concordancia_bruta']:.2f} n={r['n']}")
    print("discordancias:", len(res["discordancias"]))


if __name__ == "__main__":
    main()
