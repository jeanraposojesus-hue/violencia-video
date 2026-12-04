"""Figuras dos experimentos para o relatorio e os slides.

- results/exp/fig_cv_f1.png: F1 na validacao cruzada (media e IC 95% corrigido)
  dos 10 modelos, ResNet-18 x ViT-B/16 lado a lado por classificador.
- results/exp/fig_mapas_3.png: mapas de 3 videos (acerto e dois erros da
  ResNet), sem o video com rosto em close.
- results/exp/fig_kfold_hist.png: histogramas do F1 nas 15 dobras, por modelo.
- results/exp/fig_atencao_vit.png: Grad-CAM da ResNet (que nao tem atencao) x
  atencao da ViT (ultimo bloco e rollout).
"""
import re
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
EXP = RAIZ / "results" / "exp"
COR = {"resnet18": "#2F6DA3", "vit_b_16": "#C2551F"}  # validadas para daltonismo
NOME_EXT = {"resnet18": "ResNet-18 (CNN)", "vit_b_16": "ViT-B/16 (atenção)"}
NOME_CLF = {"logistica": "Regressão logística", "random_forest": "Random Forest", "lstm": "LSTM",
            "gru": "GRU", "transformer": "Transformer temporal"}
TINTA, SUAVE, FUNDO = "#1C2433", "#5E6878", "#F7F6F2"


def fig_cv():
    r = pd.read_csv(EXP / "cv_violencia_resumo.csv")
    ic = r.f1_ic95.str.extract(r"\[([\d.]+); ([\d.]+)\]").astype(float)
    r["lo"], r["hi"] = ic[0], ic[1]
    fig, ax = plt.subplots(figsize=(9, 5.0), facecolor=FUNDO)
    ax.set_facecolor(FUNDO)
    clfs = list(NOME_CLF)
    for j, e in enumerate(["resnet18", "vit_b_16"]):
        for i, c in enumerate(clfs):
            row = r[(r.extrator == e) & (r.classificador == c)].iloc[0]
            y = len(clfs) - 1 - i + (0.17 if j == 0 else -0.17)
            ax.plot([row.lo, row.hi], [y, y], color=COR[e], lw=2.2, solid_capstyle="round")
            ax.plot(row.f1, y, "o", ms=8, color=COR[e], mec=FUNDO, mew=2,
                    label=NOME_EXT[e] if i == 0 else None)
            ax.text(row.hi + 0.0015, y, f"{row.f1:.3f}", va="center", fontsize=9, color=TINTA)
    ax.set_yticks(range(len(clfs)))
    ax.set_yticklabels([NOME_CLF[c] for c in clfs[::-1]], fontsize=10, color=TINTA)
    ax.set_xlim(0.92, 1.0)
    ax.set_xlabel("F1 na validação cruzada (média de 15 dobras, IC 95% corrigido)", fontsize=9.5, color=SUAVE)
    ax.axvline(0.80, color=SUAVE, lw=0)
    ax.grid(axis="x", color="#D9D6CE", lw=0.8)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="x", colors=SUAVE, labelsize=9)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=False, fontsize=9.5)
    ax.set_title("A ViT fica à frente com os 5 classificadores, mas os intervalos se sobrepõem",
                 loc="left", fontsize=11.5, color=TINTA, pad=10)
    fig.tight_layout()
    fig.savefig(EXP / "fig_cv_f1.png", dpi=150, facecolor=FUNDO)
    plt.close(fig)


def fig_mapas():
    pecas = [cv2.imread(str(EXP / "mapas" / f"mapas_{v}.png"))
             for v in ("Violence_V_1", "Violence_V_408", "NonViolence_NV_20")]
    w = max(p.shape[1] for p in pecas)
    pecas = [cv2.copyMakeBorder(p, 0, 0, 0, w - p.shape[1], cv2.BORDER_CONSTANT, value=(242, 246, 247))
             for p in pecas]
    cv2.imwrite(str(EXP / "fig_mapas_3.png"), np.vstack(pecas))




def fig_kfold_hist():
    """Histogramas do F1 nas 15 dobras do k-fold, ResNet x ViT, um painel por classificador."""
    cv = pd.read_csv(EXP / "cv_violencia.csv")
    clfs = list(NOME_CLF)
    fig, eixos = plt.subplots(1, 5, figsize=(16, 4.2), sharey=True, facecolor=FUNDO)
    bins = np.arange(0.900, 1.0001, 0.010)
    for ax, c in zip(eixos, clfs):
        ax.set_facecolor(FUNDO)
        for e in ("resnet18", "vit_b_16"):
            v = cv[(cv.extrator == e) & (cv.classificador == c)].f1.values
            ax.hist(v, bins=bins, color=COR[e], alpha=0.55, edgecolor=FUNDO, linewidth=1.5,
                    label=NOME_EXT[e])
            ax.axvline(v.mean(), color=COR[e], lw=2.2)
        ax.set_title(NOME_CLF[c], fontsize=12, color=TINTA)
        ax.set_xlim(0.90, 1.0)
        ax.set_xticks([0.90, 0.95, 1.0])
        ax.tick_params(colors=SUAVE, labelsize=10)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.set_xlabel("F1 na dobra", fontsize=10, color=SUAVE)
    eixos[0].set_ylabel("nº de dobras (de 15)", fontsize=10, color=SUAVE)
    eixos[0].legend(loc="upper left", frameon=False, fontsize=9.5)
    fig.suptitle("Distribuição do F1 nas 15 dobras do k-fold (5 dobras × 3 repetições); linha = média",
                 x=0.01, ha="left", fontsize=13, color=TINTA)
    fig.tight_layout()
    fig.savefig(EXP / "fig_kfold_hist.png", dpi=150, facecolor=FUNDO)
    plt.close(fig)


def fig_atencao():
    """ResNet-18 (so Grad-CAM, nao tem atencao) x mecanismo de atencao da ViT."""
    import sys
    import torch
    sys.path.insert(0, str(RAIZ / "src"))
    import gradcam as gc
    from amostragem import LADO, indices_alvo, normalizar
    from exp_mapas import rollout, tokens_e_atencao, vit_congelada
    corpo, grus, lim = gc.carregar_modelos()
    vit = vit_congelada()
    inv = pd.read_csv(RAIZ / "data" / "inventario.csv").set_index("video_id")
    linhas = []
    for vid, rot in (("Violence/V_1", "Briga (V_1)"), ("Violence/V_408", "Boxe (V_408)")):
        r = inv.loc[vid]
        quadros = gc.ler_originais(RAIZ / r.caminho, indices_alvo(r.n_quadros))
        _, v_r, cam_r, delta = gc.gradcam(corpo, grus, lim, quadros)
        t = int(np.argmax(delta if v_r else -delta))
        q = quadros[t]
        rgb = cv2.cvtColor(cv2.resize(q, (LADO, LADO), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        with torch.no_grad():
            _, at = tokens_e_atencao(vit, torch.from_numpy(normalizar(rgb[None])))
        ult = at[-1][0, 0, 1:].reshape(14, 14).numpy()
        ult = ult / ult.max()
        rol = rollout(at)[0]
        # quadro com a grade de 14 x 14 blocos (como a ViT "corta" a imagem)
        h, w = q.shape[:2]
        orig = cv2.cvtColor(cv2.resize(q, (int(w * 240 / h), 240)), cv2.COLOR_BGR2RGB)
        grade = orig.copy()
        for k in range(1, 14):
            x = int(k * grade.shape[1] / 14); y = int(k * grade.shape[0] / 14)
            grade[:, x] = (255, 255, 255); grade[y, :] = (255, 255, 255)
        linhas.append((rot, [grade, gc.sobrepor(q, cam_r[t], 240), gc.sobrepor(q, ult, 240),
                             gc.sobrepor(q, rol, 240)]))
    tit = ["Quadro em 14×14 blocos\n(como a ViT vê a imagem)", "ResNet-18: Grad-CAM\n(sem atenção; via gradiente)",
           "ViT: atenção do token CLS\n(último bloco, média das 12 cabeças)", "ViT: atenção acumulada\n(rollout dos 12 blocos)"]
    fig, eixos = plt.subplots(2, 4, figsize=(15, 6.6), facecolor=FUNDO)
    for i, (rot, imgs) in enumerate(linhas):
        for j, im in enumerate(imgs):
            eixos[i, j].imshow(im)
            eixos[i, j].axis("off")
            if i == 0:
                eixos[i, j].set_title(tit[j], fontsize=11.5, color=TINTA)
        eixos[i, 0].text(-0.04, 0.5, rot, transform=eixos[i, 0].transAxes, rotation=90,
                         va="center", ha="right", fontsize=12, color=TINTA)
    fig.tight_layout()
    fig.savefig(EXP / "fig_atencao_vit.png", dpi=130, facecolor=FUNDO)
    plt.close(fig)


if __name__ == "__main__":
    fig_cv()
    fig_mapas()
    fig_kfold_hist()
    fig_atencao()
    print("ok")
