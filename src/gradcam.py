"""Grad-CAM: onde o modelo olha para decidir.

O gradiente da decisao FINAL (media dos logits das 3 GRUs da Etapa 6) e
propagado de volta ate a ultima camada convolucional da ResNet-18 (layer4,
7x7x512) em cada um dos 16 quadros. Os pesos estao congelados, mas o gradiente
passa por eles normalmente, entao o mapa explica a decisao da GRU, nao so o
que a CNN reconhece.

ONDE o modelo olha (Grad-CAM, um mapa por quadro t):
  alpha_t,k = media espacial de dL/dA_t,k          (peso de cada canal)
  CAM_t     = ReLU( soma_k alpha_t,k * A_t,k )      (mapa 7x7, ampliado)
onde L e o logit da classe prevista: "violencia" se P >= limiar da demo,
"nao violencia" (logit negativo) caso contrario. Cada mapa e normalizado no
proprio quadro: mostra onde, dentro do quadro, estao as regioes decisivas.

QUANDO (oclusao, um numero por quadro): o vetor do quadro t e trocado pela
media dos 16 vetores do video e mede-se a queda da evidencia de violencia, o
logit medio das 3 GRUs (a escala antes da sigmoide, que nao satura perto de
P = 0 ou 1):
  delta_t = logit(original) - logit(sem o quadro t)
Positivo: o quadro sustentava "violencia"; negativo: sustentava "nao violencia".
Um quadro sem nenhuma regiao a favor da decisao (CAM toda zero) e mostrado sem
mapa e marcado "sem evidencia".
(Gradiente x entrada foi testado e descartado: a GRU e muito nao linear e a
aproximacao de primeira ordem contradizia a probabilidade.)

Uso (a partir da raiz do projeto):
    python src/gradcam.py --videos Violence/V_1 NonViolence/NV_1     # do dataset
    python src/gradcam.py --arquivo cena.mp4 --inicio 6.4 --fim 11.4  # qualquer video
    python src/gradcam.py --exemplos                                  # conjunto do relatorio
    python src/gradcam.py --painel                                    # painel de 3 quadros (relatorio/slides)
Figuras em results/gradcam/.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))
from amostragem import LADO, N_QUADROS, indices_alvo, normalizar  # noqa: E402
from modelo_gru import ClassificadorGRU  # noqa: E402

RES = RAIZ / "results"
SAIDA = RES / "gradcam"
COR_V, COR_NV = "#C2551F", "#2F6DA3"      # validadas para daltonismo (dataviz)
CALOR = np.array([31, 85, 194], np.float32)  # BGR de #C2551F, a cor do mapa
TINTA, SUAVE = "#1C2433", "#5E6878"

# Exemplos do relatorio: (video_id, rotulo da figura)
EXEMPLOS = [
    ("Violence/V_1", "Treino · violento · mesma sala de NV_1"),
    ("NonViolence/NV_1", "Treino · não violento · mesma sala de V_1"),
    ("Violence/V_906", "Teste · acerto · briga em escola"),
    ("NonViolence/NV_311", "Teste · acerto · sinuca"),
    ("Violence/V_408", "Teste · violento perdido · boxe em ringue"),
    ("NonViolence/NV_20", "Teste · alarme falso · largada de 100 m"),
    ("NonViolence/NV_359", "Teste · alarme falso · sala das encenações"),
]


def carregar_modelos():
    r = torchvision.models.resnet18(weights="IMAGENET1K_V1").eval()
    corpo = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool, r.layer1, r.layer2, r.layer3, r.layer4)
    for p in corpo.parameters():
        p.requires_grad_(False)
    grus = []
    for s in (0, 1, 2):
        g = ClassificadorGRU()
        g.load_state_dict(torch.load(RES / f"gru_s{s}.pt", map_location="cpu"))
        grus.append(g.eval())
    limiar = json.loads((RES / "limiar_demo.json").read_text())["limiar"]
    return corpo, grus, limiar


def ler_originais(caminho, alvo):
    """Quadros nos indices pedidos, no tamanho original (BGR), lidos em sequencia."""
    cap = cv2.VideoCapture(str(caminho))
    queridos, guardados, i = set(alvo.tolist()), {}, 0
    while i <= alvo[-1]:
        if i in queridos:
            ok, q = cap.read()
            if not ok:
                break
            guardados[i] = q
        elif not cap.grab():
            break
        i += 1
    cap.release()
    seq, anterior = [], guardados[min(guardados)]
    for j in alvo:
        anterior = guardados.get(j, anterior)
        seq.append(anterior)
    return seq


def gradcam(corpo, grus, limiar, quadros_bgr):
    # mesma entrada da Etapa 3: 224x224 (INTER_AREA), RGB, normalizacao do ImageNet
    rgb = [cv2.cvtColor(cv2.resize(q, (LADO, LADO), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
           for q in quadros_bgr]
    x = torch.from_numpy(normalizar(np.stack(rgb)))
    A = corpo(x)                       # (16, 512, 7, 7)
    A.requires_grad_(True)
    f = A.mean(dim=(2, 3))             # = avgpool da ResNet -> (16, 512)
    logits = torch.stack([g(f[None])[0] for g in grus])
    prob = float(torch.sigmoid(logits.detach()).mean())   # igual ao demo.py
    violento = prob >= limiar
    alvo = logits.mean() if violento else -logits.mean()
    alvo.backward()
    G = A.grad
    alpha = G.mean(dim=(2, 3))                                     # (16, 512)
    cam = torch.relu((alpha[:, :, None, None] * A).sum(1)).detach().numpy()  # (16, 7, 7)
    cam = cam / (cam.reshape(len(cam), -1).max(1)[:, None, None] + 1e-8)     # por quadro
    # oclusao temporal, na escala do logit
    f0 = f.detach()
    with torch.no_grad():
        l0 = float(logits.detach().mean())
        delta = []
        for t in range(len(f0)):
            f2 = f0.clone()
            f2[t] = f0.mean(0)
            delta.append(l0 - float(torch.stack([g(f2[None])[0] for g in grus]).mean()))
    return prob, violento, cam, np.array(delta)


def sobrepor(q_bgr, cam7, alto=200):
    h, w = q_bgr.shape[:2]
    larg = int(round(w * alto / h))
    q = cv2.resize(q_bgr, (larg, alto), interpolation=cv2.INTER_AREA).astype(np.float32)
    if cam7.max() < 1e-6:  # nenhuma regiao a favor da decisao neste quadro
        q = (0.55 * q + 0.45 * q.mean(axis=2, keepdims=True)).clip(0, 255).astype(np.uint8)
        cv2.rectangle(q, (0, alto - 30), (larg, alto), (40, 33, 20), -1)
        cv2.putText(q, "sem evidencia", (6, alto - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (225, 221, 214), 1, cv2.LINE_AA)
        return cv2.cvtColor(q, cv2.COLOR_BGR2RGB)
    m = cv2.resize(cam7.astype(np.float32), (larg, alto), interpolation=cv2.INTER_CUBIC).clip(0, 1)
    cinza = q.mean(axis=2, keepdims=True)
    base = (0.55 * q + 0.45 * cinza) * (0.55 + 0.45 * m[..., None])   # apaga o que nao pesou
    a = (0.75 * m)[..., None]
    out = base * (1 - a) + CALOR * a
    return cv2.cvtColor(out.clip(0, 255).astype(np.uint8), cv2.COLOR_BGR2RGB)


def figura(nome, legenda, quadros, cam, contrib, prob, violento, limiar, tempos, rotulo_real, saida):
    imgs = [sobrepor(q, c) for q, c in zip(quadros, cam)]
    fig = plt.figure(figsize=(16, 6.8), facecolor="#F7F6F2")
    gs = fig.add_gridspec(3, 8, height_ratios=[1, 1, 0.8], hspace=0.38, wspace=0.05)
    for t in range(N_QUADROS):
        ax = fig.add_subplot(gs[t // 8, t % 8])
        ax.imshow(imgs[t])
        ax.set_title(f"{tempos[t]:.1f} s", fontsize=9, color=SUAVE, pad=3)
        ax.axis("off")
    ax = fig.add_subplot(gs[2, :])
    cores = [COR_V if c >= 0 else COR_NV for c in contrib]
    ax.bar(range(1, N_QUADROS + 1), contrib, color=cores, width=0.62, edgecolor="#F7F6F2", linewidth=2)
    ax.axhline(0, color="#8A94A6", lw=1)
    ax.set_xticks(range(1, N_QUADROS + 1))
    ax.set_xticklabels([f"{t:.1f}" for t in tempos], fontsize=8, color=SUAVE)
    ax.set_xlabel("tempo do quadro (s)", fontsize=9, color=SUAVE)
    ax.set_ylabel("queda do logit", fontsize=9, color=SUAVE)
    ax.set_title("Quanto a evidência de violência (logit) cai se o quadro for retirado (oclusão)", loc="left",
                 fontsize=10, color=TINTA, pad=16)
    ax.set_facecolor("#F7F6F2")
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
    ax.tick_params(axis="y", labelsize=8, colors=SUAVE)
    lim = max(abs(contrib).max(), 0.05) * 1.15
    ax.set_ylim(-lim, lim)
    ax.text(1.0, 1.04, "■ sustentava “violência”", transform=ax.transAxes, ha="right",
            va="bottom", fontsize=9, color=COR_V)
    ax.text(0.80, 1.04, "■ sustentava “não violência”", transform=ax.transAxes, ha="right",
            va="bottom", fontsize=9, color=COR_NV)
    decisao = "violência" if violento else "não violência"
    real = "" if rotulo_real is None else f" · rótulo real: {'violência' if rotulo_real else 'não violência'}"
    fig.suptitle(f"{nome} — {legenda}", x=0.125, ha="left", y=0.995, fontsize=14,
                 color=TINTA, weight="bold")
    fig.text(0.125, 0.935, f"P(violência) = {prob:.2f} (limiar {limiar:.2f}) → decisão: {decisao}{real}. "
             f"Laranja = regiões que mais levaram a essa decisão (mapa normalizado em cada quadro).",
             fontsize=10, color=SUAVE)
    fig.savefig(saida, dpi=130, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def analisar(corpo, grus, limiar, caminho, nome, legenda, rotulo_real=None, inicio=None, fim=None):
    cap = cv2.VideoCapture(str(caminho))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = 0
    while cap.grab():
        n += 1
    cap.release()
    i0 = int(round(inicio * fps)) if inicio is not None else 0
    i1 = int(round(fim * fps)) - 1 if fim is not None else None
    alvo = indices_alvo(n, N_QUADROS, i0, i1)
    quadros = ler_originais(caminho, alvo)
    prob, violento, cam, contrib = gradcam(corpo, grus, limiar, quadros)
    SAIDA.mkdir(parents=True, exist_ok=True)
    arq = SAIDA / f"gradcam_{nome.replace('/', '_')}.png"
    figura(nome, legenda, quadros, cam, contrib, prob, violento, limiar, alvo / fps, rotulo_real, arq)
    sinal = contrib if violento else -contrib
    sinal = np.where(cam.reshape(len(cam), -1).max(1) > 1e-6, sinal, -np.inf)  # so quadros com mapa
    t_max = int(np.argmax(sinal)) if np.isfinite(sinal).any() else 0  # quadro que mais sustenta a decisao
    print(f"{nome}: P={prob:.2f} decisao={'violencia' if violento else 'nao violencia'}; "
          f"quadro mais decisivo {alvo[t_max] / fps:.1f} s -> {arq.relative_to(RAIZ)}")
    return {"nome": nome, "legenda": legenda, "prob": prob, "violento": violento, "cam": cam,
            "contrib": contrib, "quadros": quadros, "t_max": t_max}


def resumo(itens, saida):
    """Uma linha por video: o quadro mais decisivo, original e com o mapa."""
    fig, eixos = plt.subplots(2, len(itens), figsize=(2.6 * len(itens), 5.4), facecolor="#F7F6F2")
    for j, it in enumerate(itens):
        t = it["t_max"]
        q = it["quadros"][t]
        h, w = q.shape[:2]
        eixos[0, j].imshow(cv2.cvtColor(cv2.resize(q, (int(w * 200 / h), 200)), cv2.COLOR_BGR2RGB))
        eixos[1, j].imshow(sobrepor(q, it["cam"][t]))
        nome = it["nome"].split("/")[-1]
        eixos[0, j].set_title(f"{nome}\n{it['legenda'].split(' · ', 1)[-1]}\nP = {it['prob']:.2f}",
                              fontsize=9, color=TINTA)
        for i in (0, 1):
            eixos[i, j].axis("off")
    fig.suptitle("Grad-CAM: o quadro mais decisivo de cada vídeo (em cima) e onde o modelo olhou (embaixo)",
                 fontsize=12, color=TINTA, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(saida, dpi=130, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"resumo -> {saida.relative_to(RAIZ)}")


# (video_id, indice do quadro entre os 16, titulo, explicacao)
PAINEL = [
    ("Violence/V_1", 8, "Acerto · violência (P = 0,93)", "O mapa cai sobre os dois homens atracados"),
    ("Violence/V_408", 3, "Violento perdido · boxe (P = 0,16)",
     "Pró “não violência”: o ringue, não os lutadores"),
    ("NonViolence/NV_20", 5, "Alarme falso · largada (P = 0,92)",
     "Corpos agachados e borrados lembram briga"),
]


def painel():
    """Um quadro por video, com o mapa: PNGs avulsos (slides) e uma figura (relatorio)."""
    corpo, grus, limiar = carregar_modelos()
    inv = pd.read_csv(RAIZ / "data" / "inventario.csv").set_index("video_id")
    SAIDA.mkdir(parents=True, exist_ok=True)
    fig, eixos = plt.subplots(1, len(PAINEL), figsize=(4.4 * len(PAINEL), 3.9), facecolor="#F7F6F2")
    for ax, (vid, t, titulo, expl) in zip(eixos, PAINEL):
        r = inv.loc[vid]
        alvo = indices_alvo(r.n_quadros)
        quadros = ler_originais(RAIZ / r.caminho, alvo)
        prob, violento, cam, _ = gradcam(corpo, grus, limiar, quadros)
        img = sobrepor(quadros[t], cam[t], alto=480)
        h, w = img.shape[:2]  # caixa 4:3 (640x480), sem cortar o mapa
        caixa = np.full((480, 640, 3), (247, 246, 242), np.uint8)
        if w > 640:
            img = cv2.resize(img, (640, int(h * 640 / w)), interpolation=cv2.INTER_AREA)
            h, w = img.shape[:2]
        y0, x0 = (480 - h) // 2, (640 - w) // 2
        caixa[y0:y0 + h, x0:x0 + w] = img
        nome = vid.split("/")[-1]
        cv2.imwrite(str(SAIDA / f"painel_{nome}.png"), cv2.cvtColor(caixa, cv2.COLOR_RGB2BGR))
        ax.imshow(caixa)
        ax.set_title(f"{nome} — {titulo}\n{expl}", fontsize=11, color=TINTA, wrap=True)
        ax.axis("off")
        print(f"{nome}: P={prob:.2f}, quadro {alvo[t] / (r.n_quadros / r.duracao_s):.1f} s")
    fig.tight_layout(w_pad=0.6)
    fig.savefig(RES / "fig_gradcam_painel.png", dpi=150, facecolor=fig.get_facecolor(),
                bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print("painel -> results/fig_gradcam_painel.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", nargs="*", default=[], help="video_id do dataset, ex. Violence/V_1")
    ap.add_argument("--arquivo", help="qualquer video")
    ap.add_argument("--inicio", type=float, help="segundos (com --arquivo)")
    ap.add_argument("--fim", type=float, help="segundos (com --arquivo)")
    ap.add_argument("--exemplos", action="store_true", help="os exemplos do relatorio + figura resumo")
    ap.add_argument("--painel", action="store_true", help="painel de 3 quadros para relatorio e slides")
    a = ap.parse_args()
    if a.painel:
        return painel()
    torch.manual_seed(0)
    corpo, grus, limiar = carregar_modelos()
    inv = pd.read_csv(RAIZ / "data" / "inventario.csv").set_index("video_id")

    pedidos = list(EXEMPLOS) if a.exemplos else [(v, "") for v in a.videos]
    itens = []
    for vid, leg in pedidos:
        r = inv.loc[vid]
        itens.append(analisar(corpo, grus, limiar, RAIZ / r.caminho, vid, leg or r.classe,
                              rotulo_real=int(r.rotulo)))
    if a.arquivo:
        p = Path(a.arquivo)
        trecho = f"{a.inicio or 0:.1f}–{a.fim:.1f} s" if a.fim else "vídeo inteiro"
        itens.append(analisar(corpo, grus, limiar, p, p.stem, f"trecho {trecho}",
                              inicio=a.inicio, fim=a.fim))
    if a.exemplos:
        resumo(itens, SAIDA / "gradcam_resumo.png")


if __name__ == "__main__":
    main()
