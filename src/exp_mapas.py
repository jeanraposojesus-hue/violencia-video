"""Mapas comparativos ResNet-18 x ViT-B/16 (protocolo, Secao 6.3, exploratorio).

Para cada video, no quadro mais decisivo, mostra lado a lado:
  1. o quadro original;
  2. Grad-CAM da ResNet-18 + GRU (o modelo oficial; mesma tecnica de
     src/gradcam.py, grade 7x7);
  3. Grad-CAM da ViT-B/16 + GRU: o gradiente da decisao chega aos 196 tokens
     de imagem na ENTRADA do ultimo bloco de atencao, grade 14x14; peso de
     cada canal = media do gradiente nos tokens. (Na saida do ultimo bloco o
     token CLS ja nao depende dos tokens de imagem: o gradiente ali e zero.
     E a atencao do ultimo bloco que leva os tokens de imagem ao CLS.);
  4. attention rollout da ViT (Abnar & Zuidema, 2020): produto das matrizes
     de atencao (media das 12 cabecas + identidade, normalizada) dos 12
     blocos; linha do token CLS sobre os 196 tokens. Independe da decisao:
     mostra para onde a ViT "olha" para montar o token CLS.

A GRU usada para a ViT e a do proprio experimento (selecao da Secao 5 sobre o
desenvolvimento, configuracao que a CV escolheu), treinada com 3 sementes.

Uso:
    python src/exp_mapas.py
Figuras: results/exp/mapas/mapas_<video>.png e results/exp/fig_mapas_resnet_vit.png
"""
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torchvision

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))
import gradcam as gc  # noqa: E402
from amostragem import LADO, indices_alvo, normalizar  # noqa: E402
from exp_cv import dados  # noqa: E402
from exp_modelos import REDES, _rede, divisao_interna, treinar_rede  # noqa: E402

SAIDA = RAIZ / "results" / "exp" / "mapas"
VIDEOS = [  # os mesmos 7 da analise Grad-CAM oficial
    ("Violence/V_1", "Treino · violento"),
    ("NonViolence/NV_1", "Treino · não violento"),
    ("Violence/V_906", "Teste · briga em escola"),
    ("NonViolence/NV_311", "Teste · sinuca"),
    ("Violence/V_408", "Teste · boxe (ResNet errou)"),
    ("NonViolence/NV_20", "Teste · largada (ResNet errou)"),
    ("NonViolence/NV_359", "Teste · sala das encenações (ResNet errou)"),
]


def vit_congelada():
    v = torchvision.models.vit_b_16(weights="IMAGENET1K_V1").eval()
    for p in v.parameters():
        p.requires_grad_(False)
    return v


def tokens_e_atencao(vit, x):
    """Roda a ViT guardando os tokens na entrada do ultimo bloco e as atencoes de todos."""
    h = vit._process_input(x)
    h = torch.cat([vit.class_token.expand(len(h), -1, -1), h], 1)
    h = h + vit.encoder.pos_embedding
    atencoes = []
    for i, bloco in enumerate(vit.encoder.layers):
        if i == len(vit.encoder.layers) - 1:
            entrada_ultimo = h
        z = bloco.ln_1(h)
        a, w = bloco.self_attention(z, z, z, need_weights=True, average_attn_weights=True)
        atencoes.append(w.detach())
        h = h + a
        h = h + bloco.mlp(bloco.ln_2(h))
    return entrada_ultimo, atencoes  # (n, 197, 768) na entrada do ultimo bloco


def rollout(atencoes):
    n, t, _ = atencoes[0].shape
    r = torch.eye(t).expand(n, t, t).clone()
    for a in atencoes:
        a = a + torch.eye(t)
        a = a / a.sum(-1, keepdim=True)
        r = a @ r
    m = r[:, 0, 1:].reshape(n, 14, 14).numpy()
    return m / (m.reshape(n, -1).max(1)[:, None, None] + 1e-8)


def treinar_gru_vit():
    """GRU sobre a ViT com a selecao interna da Secao 5 (3 sementes)."""
    from sklearn.metrics import f1_score
    X, y, estrato, grupos, _ = dados("violencia", "vit_b_16")
    cv = pd.read_csv(RAIZ / "results" / "exp" / "cv_violencia.csv")
    cfg = eval(cv[(cv.extrator == "vit_b_16") & (cv.classificador == "gru")].config.mode()[0])
    ia, iv = divisao_interna(y, estrato, grupos)
    return [treinar_rede("gru", cfg, X[ia], y[ia], X[iv], y[iv], s, f1_score)[0] for s in (0, 1, 2)], cfg


def gradcam_vit(vit, grus, x):
    h, atencoes = tokens_e_atencao(vit, x)
    h = h.detach().requires_grad_(True)
    ult = vit.encoder.layers[-1]
    z = ult.ln_1(h)
    o = h + ult.self_attention(z, z, z, need_weights=False)[0]
    o = o + ult.mlp(ult.ln_2(o))
    f = vit.encoder.ln(o)[:, 0]  # token CLS -> mesma caracteristica usada no experimento
    logits = torch.stack([g(f[None])[0] for g in grus])
    prob = float(torch.sigmoid(logits.detach()).mean())
    violento = prob >= 0.5
    (logits.mean() if violento else -logits.mean()).backward()
    A, G = h[:, 1:], h.grad[:, 1:]  # 196 tokens de imagem
    cam = torch.relu((G.mean(1, keepdim=True) * A).sum(-1)).reshape(-1, 14, 14).detach().numpy()
    cam = cam / (cam.reshape(len(cam), -1).max(1)[:, None, None] + 1e-8)
    return prob, violento, cam, rollout(atencoes)


def calor(q, mapa, alto=240):
    return gc.sobrepor(q, mapa, alto=alto)


def main():
    SAIDA.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    corpo, grus_r, lim_r = gc.carregar_modelos()
    vit = vit_congelada()
    grus_v, cfg = treinar_gru_vit()
    for g in grus_v:
        g.eval()
    print("GRU sobre ViT:", cfg)
    inv = pd.read_csv(RAIZ / "data" / "inventario.csv").set_index("video_id")
    linhas_fig = []
    for vid, legenda in VIDEOS:
        r = inv.loc[vid]
        alvo = indices_alvo(r.n_quadros)
        quadros = gc.ler_originais(RAIZ / r.caminho, alvo)
        p_r, v_r, cam_r, delta = gc.gradcam(corpo, grus_r, lim_r, quadros)
        rgb = [cv2.cvtColor(cv2.resize(q, (LADO, LADO), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
               for q in quadros]
        x = torch.from_numpy(normalizar(np.stack(rgb)))
        p_v, v_v, cam_v, roll = gradcam_vit(vit, grus_v, x)
        t = int(np.argmax(delta if v_r else -delta))  # mesmo quadro para os dois modelos
        q = quadros[t]
        h, w = q.shape[:2]
        orig = cv2.cvtColor(cv2.resize(q, (int(w * 240 / h), 240)), cv2.COLOR_BGR2RGB)
        painel = [orig, calor(q, cam_r[t]), calor(q, cam_v[t]), calor(q, roll[t])]
        linhas_fig.append((vid, legenda, p_r, p_v, painel))
        fig, eixos = plt.subplots(1, 4, figsize=(15, 3.6), facecolor="#F7F6F2")
        titulos = ["Quadro original", f"Grad-CAM ResNet-18 (P = {p_r:.2f})",
                   f"Grad-CAM ViT-B/16 (P = {p_v:.2f})", "Atenção da ViT (rollout)"]
        for ax, im, ti in zip(eixos, painel, titulos):
            ax.imshow(im)
            ax.set_title(ti, fontsize=11, color=gc.TINTA)
            ax.axis("off")
        fig.suptitle(f"{vid} — {legenda}", x=0.01, ha="left", fontsize=12, color=gc.TINTA, weight="bold")
        fig.tight_layout()
        fig.savefig(SAIDA / f"mapas_{vid.replace('/', '_')}.png", dpi=120, facecolor=fig.get_facecolor())
        plt.close(fig)
        print(f"{vid}: P ResNet={p_r:.2f}  P ViT={p_v:.2f}  quadro {t}")

    fig, eixos = plt.subplots(len(linhas_fig), 4, figsize=(14, 3.0 * len(linhas_fig)), facecolor="#F7F6F2")
    for i, (vid, leg, p_r, p_v, painel) in enumerate(linhas_fig):
        for j, im in enumerate(painel):
            eixos[i, j].imshow(im)
            eixos[i, j].axis("off")
        eixos[i, 0].set_title(f"{vid.split('/')[1]} · {leg.split(' · ')[1]}", fontsize=10, loc="left")
        eixos[i, 1].set_title(f"ResNet P = {p_r:.2f}", fontsize=10)
        eixos[i, 2].set_title(f"ViT P = {p_v:.2f}", fontsize=10)
        eixos[i, 3].set_title("atenção ViT", fontsize=10)
    fig.suptitle("Onde cada modelo se apoia: Grad-CAM ResNet-18 × Grad-CAM ViT-B/16 × atenção da ViT",
                 fontsize=13, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(RAIZ / "results" / "exp" / "fig_mapas_resnet_vit.png", dpi=110, facecolor=fig.get_facecolor())
    print("figura -> results/exp/fig_mapas_resnet_vit.png")


if __name__ == "__main__":
    main()
