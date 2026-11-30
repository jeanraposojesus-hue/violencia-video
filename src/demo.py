"""Etapa 8 - Demonstracao: marca trechos com possivel agressao em qualquer video.

1. Divide o video em janelas com a duracao mediana dos videos do RLVS (5,0 s,
   Etapa 1) e passo de metade da janela. Cada janela se parece com o que o
   modelo viu no treino.
2. Para cada janela: 16 quadros igualmente espacados -> ResNet-18 -> GRU ->
   probabilidade (media das 3 sementes da Etapa 6).
3. Limiar: escolhido para essa media das 3 sementes SO na validacao
   (results/limiar_demo.json, calculado na primeira execucao).
4. Junta janelas consecutivas acima do limiar em intervalos e imprime, por
   exemplo: 00:12-00:18 prob. max. 0,91
5. Salva o grafico de probabilidade ao longo do tempo (com o limiar e os
   intervalos sombreados) e, se pedido, uma copia do video com a probabilidade
   escrita no canto.

O video e lido uma unica vez: so os quadros usados por alguma janela passam
pela CNN.

Uso (a partir da raiz do projeto):
    python src/demo.py video.mp4
    python src/demo.py video.mp4 --video-saida results/demo/video_anotado.mp4
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))
from amostragem import LADO, N_QUADROS, indices_alvo, normalizar  # noqa: E402
from extrair_features import criar_cnn  # noqa: E402
from modelo_gru import ClassificadorGRU  # noqa: E402

SEMENTES = [0, 1, 2]
RES = RAIZ / "results"


def carregar_grus():
    grus = []
    for s in SEMENTES:
        m = ClassificadorGRU()
        m.load_state_dict(torch.load(RES / f"gru_s{s}.pt", map_location="cpu"))
        grus.append(m.eval())
    return grus


def prob_media(grus, X):
    with torch.no_grad():
        return np.mean([torch.sigmoid(g(X)).numpy() for g in grus], axis=0)


def limiar_validacao(grus):
    """Limiar de maior F1 na validacao para a media das 3 GRUs (nunca o teste)."""
    arq = RES / "limiar_demo.json"
    if arq.exists():
        return json.loads(arq.read_text())["limiar"]
    from sklearn.metrics import f1_score
    d = np.load(RAIZ / "data" / "features" / "val.npz")
    p = prob_media(grus, torch.tensor(d["X"]))
    lims = np.round(np.arange(0.05, 0.96, 0.01), 2)
    f1s = [f1_score(d["y"], p >= t) for t in lims]
    lim = float(lims[int(np.argmax(f1s))])
    arq.write_text(json.dumps({"limiar": lim, "f1_val": round(float(max(f1s)), 4),
                               "modelo": "media das GRUs s0, s1, s2"}, indent=1))
    return lim


def duracao_janela_padrao():
    try:
        return float(json.loads((RES / "inventario_resumo.json").read_text())["duracao_mediana_s"])
    except (OSError, KeyError, ValueError):
        return 5.0


def janelas(n_quadros, fps, dur_janela):
    """Lista de (inicio, fim) em quadros. Video curto = uma janela so."""
    tam = max(int(round(dur_janela * fps)), N_QUADROS)
    passo = max(tam // 2, 1)
    if n_quadros <= tam:
        return [(0, n_quadros - 1)]
    inicios = list(range(0, n_quadros - tam + 1, passo))
    if inicios[-1] + tam < n_quadros:  # cobre o final do video
        inicios.append(n_quadros - tam)
    return [(i, i + tam - 1) for i in inicios]


def contar_quadros(caminho):
    cap = cv2.VideoCapture(str(caminho))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = 0
    while cap.grab():
        n += 1
    cap.release()
    return n, fps


def extrair_por_quadro(caminho, indices, cnn, disp, lote=64):
    """Le o video uma vez e devolve {indice: vetor 512} para os indices pedidos."""
    queridos, feats, buf_idx, buf = set(indices), {}, [], []

    def processar():
        x = torch.from_numpy(normalizar(np.stack(buf))).to(disp)
        with torch.no_grad():
            f = cnn(x).cpu().numpy()
        feats.update(zip(buf_idx, f))
        buf_idx.clear()
        buf.clear()

    cap = cv2.VideoCapture(str(caminho))
    i, ultimo = 0, max(indices)
    while i <= ultimo:
        if i in queridos:
            ok, q = cap.read()
            if not ok:
                break
            q = cv2.resize(q, (LADO, LADO), interpolation=cv2.INTER_AREA)
            buf_idx.append(i)
            buf.append(cv2.cvtColor(q, cv2.COLOR_BGR2RGB))
            if len(buf) == lote:
                processar()
        elif not cap.grab():
            break
        i += 1
    cap.release()
    if buf:
        processar()
    return feats


def regioes(jan, n_quadros):
    """Regiao de responsabilidade de cada janela: entre os pontos medios dos centros vizinhos.

    Como as janelas se sobrepoem (passo = metade), marcar a janela inteira deixaria
    os intervalos grossos demais; cada janela responde so pelo seu trecho central.
    """
    centros = [(a + b) / 2 for a, b in jan]
    limites = [0] + [(c1 + c2) / 2 for c1, c2 in zip(centros, centros[1:])] + [n_quadros]
    return [(int(round(limites[k])), int(round(limites[k + 1]))) for k in range(len(jan))]


def intervalos(regs, probs, limiar, fps):
    """Junta regioes consecutivas acima do limiar: [(t_ini, t_fim, prob_max)] em segundos."""
    out = []
    for (a, b), p in zip(regs, probs):
        if p < limiar:
            continue
        if out and a <= out[-1][1]:
            out[-1] = [out[-1][0], b, max(out[-1][2], p)]
        else:
            out.append([a, b, p])
    return [(a / fps, b / fps, float(p)) for a, b, p in out]


def mmss(t):
    return f"{int(t // 60):02d}:{int(t % 60):02d}"


def grafico(jan, probs, limiar, ints, fps, duracao, titulo, saida, verdade=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    centros = [((a + b + 1) / 2) / fps for a, b in jan]
    fig, ax = plt.subplots(figsize=(10, 4))
    for a, b, _ in ints:
        ax.axvspan(a, b, color="#c0392b", alpha=0.18, lw=0)
    for k, (a, b) in enumerate(verdade or []):  # faixa verde embaixo = violencia real (rotulo)
        ax.axvspan(a, b, ymin=0, ymax=0.04, color="#27ae60", alpha=0.9, lw=0,
                   label="violencia real (rotulo)" if k == 0 else None)
    ax.plot(centros, probs, "o-", color="#2c3e50", ms=4, label="probabilidade (centro da janela)")
    ax.axhline(limiar, color="#c0392b", ls="--", lw=1.2, label=f"limiar {limiar:.2f} (validacao)")
    ax.set(xlim=(0, duracao), ylim=(0, 1.02), xlabel="tempo (s)", ylabel="P(violencia)", title=titulo)
    ax.grid(alpha=0.3)
    ax.axvspan(0, 0, color="#c0392b", alpha=0.18, label="trecho sinalizado")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=4, fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(saida, dpi=150)
    plt.close(fig)


def video_anotado(caminho, saida, regs, probs, limiar, fps):
    """Copia do video com a probabilidade da janela responsavel por cada quadro."""
    cap = cv2.VideoCapture(str(caminho))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out = cv2.VideoWriter(str(saida), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    i = 0
    while True:
        ok, q = cap.read()
        if not ok:
            break
        p = next((pk for (a, b), pk in zip(regs, probs) if a <= i < b), float(probs[-1]))
        alerta = p >= limiar
        cor = (0, 0, 255) if alerta else (0, 200, 0)
        esc = max(h / 480, 0.5)
        cv2.rectangle(q, (0, 0), (int(330 * esc), int(44 * esc)), (0, 0, 0), -1)
        cv2.putText(q, f"P(violencia) = {p:.2f}", (int(8 * esc), int(30 * esc)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8 * esc, cor, max(int(2 * esc), 1), cv2.LINE_AA)
        if alerta:
            cv2.rectangle(q, (0, 0), (w - 1, h - 1), (0, 0, 255), max(int(6 * esc), 2))
        out.write(q)
        i += 1
    cap.release()
    out.release()
    converter_h264(saida)


def converter_h264(saida):
    """Recodifica em H.264 (toca no VS Code e no navegador). Sem ffmpeg, mantem o mp4v."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        print("aviso: ffmpeg ausente; o video ficou em mp4v (abra no VLC)")
        return
    tmp = Path(saida).with_suffix(".tmp.mp4")
    r = subprocess.run([ffmpeg, "-v", "error", "-y", "-i", str(saida), "-c:v", "libx264",
                        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(tmp)])
    if r.returncode == 0:
        tmp.replace(saida)
    else:
        tmp.unlink(missing_ok=True)
        print("aviso: falha ao converter para H.264; o video ficou em mp4v (abra no VLC)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--janela", type=float, default=duracao_janela_padrao(), help="segundos")
    ap.add_argument("--saida", default=str(RES / "demo"), help="pasta do grafico")
    ap.add_argument("--video-saida", help="grava uma copia anotada do video (.mp4)")
    ap.add_argument("--verdade", help="JSON com os trechos violentos reais (video montado)")
    a = ap.parse_args()

    caminho = Path(a.video)
    disp = "cuda" if torch.cuda.is_available() else "cpu"
    grus = carregar_grus()
    limiar = limiar_validacao(grus)
    cnn = criar_cnn(disp)

    n, fps = contar_quadros(caminho)
    if n == 0:
        raise SystemExit(f"nao foi possivel ler {caminho}")
    duracao = n / fps
    jan = janelas(n, fps, a.janela)
    alvos = [indices_alvo(n, N_QUADROS, ini, fim) for ini, fim in jan]
    feats = extrair_por_quadro(caminho, sorted({int(i) for al in alvos for i in al}), cnn, disp)
    disponiveis = sorted(feats)

    def vetor(i):  # quadro ilegivel: usa o ultimo lido antes dele
        j = max([k for k in disponiveis if k <= i], default=disponiveis[0])
        return feats[j]

    X = torch.tensor(np.stack([np.stack([vetor(int(i)) for i in al]) for al in alvos]))
    probs = prob_media(grus, X)
    regs = regioes(jan, n)
    ints = intervalos(regs, probs, limiar, fps)

    print(f"{caminho.name}: {duracao:.1f} s, {fps:.1f} fps, {len(jan)} janelas de {a.janela:.1f} s "
          f"(passo {a.janela / 2:.1f} s), limiar {limiar:.2f}, dispositivo {disp}")
    if ints:
        print("Trechos com possivel agressao:")
        for t0, t1, p in ints:
            print(f"  {mmss(t0)}-{mmss(t1)}  prob. max. " + f"{p:.2f}".replace(".", ","))
    else:
        print("Nenhum trecho acima do limiar.")
    print("Lembrete: e uma estimativa para revisao humana, nao uma conclusao sobre o ocorrido.")

    saida = Path(a.saida)
    saida.mkdir(parents=True, exist_ok=True)
    png = saida / f"{caminho.stem}_probabilidade.png"
    grafico(jan, probs, limiar, ints, fps, duracao, f"{caminho.name} - P(violencia) por janela de "
            f"{a.janela:.0f} s", png,
            verdade=json.loads(Path(a.verdade).read_text())["violento_s"] if a.verdade else None)
    (saida / f"{caminho.stem}_janelas.json").write_text(json.dumps({
        "video": str(caminho), "duracao_s": round(duracao, 2), "fps": fps, "limiar": limiar,
        "janelas": [{"inicio_s": round(x / fps, 2), "fim_s": round((y + 1) / fps, 2), "prob": round(float(p), 4)}
                    for (x, y), p in zip(jan, probs)],
        "intervalos": [{"inicio_s": round(t0, 2), "fim_s": round(t1, 2), "prob_max": round(p, 4)}
                       for t0, t1, p in ints]}, indent=1))
    print(f"grafico: {png}")
    if a.video_saida:
        video_anotado(caminho, a.video_saida, regs, probs, limiar, fps)
        print(f"video anotado: {a.video_saida}")


if __name__ == "__main__":
    main()
