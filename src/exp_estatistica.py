"""Analise estatistica da validacao cruzada (protocolo, Secao 6.1 e 7).

- Resumo por modelo: media, desvio e IC 95% (t corrigido) de cada metrica nas
  15 dobras.
- Comparacoes confirmatorias:
    violencia (metrica F1): 5 ViT x ResNet (mesmo classificador) +
                            8 classificador x logistica (mesmo extrator) = 13
    contexto (acuracia balanceada): melhor modelo da CV x melhor controle
                            (classe majoritaria e regra so pelo formato)
- Teste t corrigido para CV repetida (Nadeau & Bengio, 2003; Bouckaert & Frank,
  2004): var_corr = (1/n + n_teste/n_treino) * var(d), com n = 15 diferencas.
- Holm-Bonferroni sobre as comparacoes confirmatorias, alfa = 0,05.

Saidas: results/exp/cv_<tarefa>_resumo.csv, results/exp/cv_<tarefa>_comparacoes.csv
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))
from exp_cv import dados  # noqa: E402

EXTRATORES = ["resnet18", "vit_b_16"]
CLFS = ["logistica", "random_forest", "lstm", "gru", "transformer"]


def t_corrigido(d, razao):
    """d: diferencas por dobra (n = 15); razao = n_teste / n_treino."""
    d = np.asarray(d, float)
    n = len(d)
    media, var = d.mean(), d.var(ddof=1)
    ep = np.sqrt((1 / n + razao) * var)
    if ep == 0:
        return media, (media, media), 1.0 if media == 0 else 0.0
    t = media / ep
    p = 2 * stats.t.sf(abs(t), df=n - 1)
    q = stats.t.ppf(0.975, df=n - 1)
    return media, (media - q * ep, media + q * ep), p


def holm(ps):
    ps = np.asarray(ps)
    ordem = np.argsort(ps)
    ajust = np.empty_like(ps)
    acum = 0.0
    for r, i in enumerate(ordem):
        acum = max(acum, min(1.0, (len(ps) - r) * ps[i]))
        ajust[i] = acum
    return ajust


def controles_contexto():
    """Classe majoritaria e regra so pelo formato, nas mesmas 15 dobras externas."""
    X, y, estrato, grupos, meta = dados("contexto", "resnet18")
    fmt = (meta.formato.values == "224_fmp4").astype(int)
    linhas = []
    for rep in (0, 1, 2):
        sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=rep)
        for k, (itr, ite) in enumerate(sgkf.split(X, estrato, grupos)):
            maj = int(y[itr].mean() >= 0.5)
            # regra pelo formato aprendida no treino: prever esporte se a taxa de esporte
            # naquele formato (no treino) passa de 0,5
            taxa = {f: y[itr][fmt[itr] == f].mean() for f in (0, 1)}
            pred_fmt = np.array([int(taxa[f] >= 0.5) for f in fmt[ite]])
            linhas.append({"repeticao": rep, "dobra": k,
                           "majoritaria": balanced_accuracy_score(y[ite], np.full(len(ite), maj)),
                           "so_formato": balanced_accuracy_score(y[ite], pred_fmt)})
    return pd.DataFrame(linhas)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tarefa", choices=["violencia", "contexto"], required=True)
    a = ap.parse_args()
    cv = pd.read_csv(RAIZ / "results" / "exp" / f"cv_{a.tarefa}.csv")
    cv = cv.sort_values(["repeticao", "dobra"])
    metrica = "f1" if a.tarefa == "violencia" else "acuracia_balanceada"
    razao = (cv.n_teste / cv.n_treino).mean()

    resumo = []
    for (e, c), g in cv.groupby(["extrator", "classificador"]):
        assert len(g) == 15, (e, c, len(g))
        linha = {"extrator": e, "classificador": c}
        for m in ("f1", "acuracia_balanceada", "auc", "acuracia", "precisao", "recall"):
            md, ic, _ = t_corrigido(g[m].values, razao)
            linha[m] = md
            linha[f"{m}_ic95"] = f"[{ic[0]:.3f}; {ic[1]:.3f}]"
            linha[f"{m}_dp"] = g[m].std(ddof=1)
        linha["configs_escolhidas"] = json.dumps(g.config.value_counts().to_dict())
        resumo.append(linha)
    resumo = pd.DataFrame(resumo).sort_values(metrica, ascending=False)
    resumo.to_csv(RAIZ / "results" / "exp" / f"cv_{a.tarefa}_resumo.csv", index=False)

    serie = lambda e, c: cv[(cv.extrator == e) & (cv.classificador == c)][metrica].values  # noqa: E731
    comps = []
    if a.tarefa == "violencia":
        for c in CLFS:
            comps.append(("ViT x ResNet", f"{c}: vit_b_16 - resnet18", serie("vit_b_16", c) - serie("resnet18", c)))
        for e in EXTRATORES:
            for c in CLFS[1:]:
                comps.append(("classificador x logistica", f"{e}: {c} - logistica",
                              serie(e, c) - serie(e, "logistica")))
    else:
        ctrl = controles_contexto().sort_values(["repeticao", "dobra"])
        ctrl.to_csv(RAIZ / "results" / "exp" / "cv_contexto_controles.csv", index=False)
        melhor = resumo.iloc[0]
        melhor_ctrl = max(("majoritaria", "so_formato"), key=lambda k: ctrl[k].mean())
        comps.append(("modelo x controle",
                      f"{melhor.extrator}/{melhor.classificador} - {melhor_ctrl}",
                      serie(melhor.extrator, melhor.classificador) - ctrl[melhor_ctrl].values))
        print(ctrl[["majoritaria", "so_formato"]].agg(["mean", "std"]).round(3))

    linhas = []
    for familia, nome, d in comps:
        md, ic, p = t_corrigido(d, razao)
        linhas.append({"familia": familia, "comparacao": nome, "diferenca_media": md,
                       "ic95_inf": ic[0], "ic95_sup": ic[1], "p": p,
                       "d_padronizado": md / d.std(ddof=1) if d.std(ddof=1) > 0 else np.nan})
    comp = pd.DataFrame(linhas)
    comp["p_holm"] = holm(comp.p.values)
    comp["significativo"] = comp.p_holm < 0.05
    comp.to_csv(RAIZ / "results" / "exp" / f"cv_{a.tarefa}_comparacoes.csv", index=False)

    pd.set_option("display.width", 200)
    print(resumo[["extrator", "classificador", metrica, f"{metrica}_ic95", "auc", "auc_ic95"]]
          .round(4).to_string(index=False))
    print(comp.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
