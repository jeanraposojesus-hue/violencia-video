"""Etapa 1 - Resumo do inventario.

Le data/inventario.csv e gera em results/:
- inventario_resumo.md    tabela por classe (para o relatorio)
- inventario_resumo.json  numeros-chave, incluindo a mediana da duracao (Etapa 8)
- inventario_ilegiveis.csv  videos que serao excluidos
- fig_duracao.png         histograma de duracao por classe
- fig_resolucao.png       resolucoes mais comuns por classe

Uso (a partir da raiz do projeto):
    python src/resumo_inventario.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
RESULTS = RAIZ / "results"
CORES = {"Violence": "#c0392b", "NonViolence": "#2471a3"}


def resumo_classe(g):
    d = g.duracao_s.dropna()
    res = (g.largura.astype(str) + "x" + g.altura.astype(str)).value_counts()
    return pd.Series({
        "videos": len(g),
        "ilegiveis": int((~g.legivel).sum()),
        "contagem_divergente": int(g.contagem_divergente.sum()),
        "duracao_mediana_s": round(d.median(), 2),
        "duracao_q1_s": round(d.quantile(0.25), 2),
        "duracao_q3_s": round(d.quantile(0.75), 2),
        "duracao_min_s": round(d.min(), 2),
        "duracao_max_s": round(d.max(), 2),
        "fps_mediano": round(g.fps.median(), 2),
        "altura_mediana_px": int(g.altura.median()),
        "resolucoes_distintas": int(res.size),
        "resolucao_mais_comum": f"{res.index[0]} ({res.iloc[0]})",
        "tamanho_total_mb": round(g.bytes.sum() / 2**20, 1),
    })


def main():
    RESULTS.mkdir(exist_ok=True)
    df = pd.read_csv(RAIZ / "data" / "inventario.csv")
    ok = df[df.legivel]

    tab = ok.groupby("classe").apply(resumo_classe, include_groups=False)
    tab.loc["Total"] = resumo_classe(ok)
    # ilegiveis contados sobre o inventario completo
    tab["ilegiveis"] = [int((~df[df.classe == c].legivel).sum()) for c in tab.index[:-1]] \
        + [int((~df.legivel).sum())]
    tab["videos"] = [int((df.classe == c).sum()) for c in tab.index[:-1]] + [len(df)]
    tab = tab.loc[["Violence", "NonViolence", "Total"]]

    (RESULTS / "inventario_resumo.md").write_text(
        "# Resumo do inventario (RLVS)\n\n"
        "Duracao e resolucao calculadas so sobre os videos legiveis.\n\n"
        + tab.T.to_markdown() + "\n", encoding="utf-8")
    df[~df.legivel].to_csv(RESULTS / "inventario_ilegiveis.csv", index=False)

    chave = {
        "videos_total": len(df),
        "videos_legiveis": int(df.legivel.sum()),
        "ilegiveis": df.loc[~df.legivel, "video_id"].tolist(),
        "contagem_divergente": int(df.contagem_divergente.sum()),
        "duracao_mediana_s": float(ok.duracao_s.median()),
        "duracao_mediana_por_classe_s": ok.groupby("classe").duracao_s.median().round(3).to_dict(),
        "fps_mediano": float(ok.fps.median()),
        "taxa_efetiva_16_quadros_hz_mediana": float((16 / ok.duracao_s).median()),
    }
    (RESULTS / "inventario_resumo.json").write_text(json.dumps(chave, indent=2, ensure_ascii=False))

    # Histograma de duracao
    fig, ax = plt.subplots(figsize=(8, 4.5))
    lim = np.ceil(ok.duracao_s.quantile(0.99))
    bins = np.linspace(0, lim, 40)
    for c in ["Violence", "NonViolence"]:
        d = ok[ok.classe == c].duracao_s.clip(upper=lim)
        ax.hist(d, bins=bins, alpha=0.6, color=CORES[c],
                label=f"{c} (mediana {d.median():.1f} s)")
    ax.axvline(chave["duracao_mediana_s"], color="k", ls="--", lw=1,
               label=f"mediana geral {chave['duracao_mediana_s']:.1f} s")
    ax.set(xlabel=f"duracao (s) - valores acima de {lim:.0f} s somados na ultima barra",
           ylabel="videos", title="RLVS - duracao dos videos por classe")
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "fig_duracao.png", dpi=150)

    # Resolucoes mais comuns
    res = ok.assign(res=ok.largura.astype(str) + "x" + ok.altura.astype(str))
    top = res.res.value_counts().index[:10]
    cont = (res[res.res.isin(top)].groupby(["res", "classe"]).size()
            .unstack(fill_value=0).reindex(top[::-1]))
    outros = res[~res.res.isin(top)].groupby("classe").size()
    cont.loc["outras"] = outros.reindex(cont.columns, fill_value=0)
    cont = cont.reindex(["outras"] + list(top[::-1]))
    fig, ax = plt.subplots(figsize=(8, 5))
    esq = np.zeros(len(cont))
    for c in ["Violence", "NonViolence"]:
        v = cont.get(c, pd.Series(0, index=cont.index)).values
        ax.barh(cont.index, v, left=esq, color=CORES[c], label=c)
        esq += v
    ax.set(xlabel="videos", title="RLVS - 10 resolucoes mais comuns (largura x altura)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "fig_resolucao.png", dpi=150)

    print(tab.T.to_string())
    print(json.dumps({k: v for k, v in chave.items() if k != "ilegiveis"}, indent=2))


if __name__ == "__main__":
    main()
