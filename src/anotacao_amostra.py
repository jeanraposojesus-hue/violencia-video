"""P3 - Amostra cega para o anotador B (protocolo, Secao 7).

Sorteia 100 videos violentos (semente 42), estratificados por formato, troca o
nome de cada um por um codigo anonimo (A001..A100, em ordem embaralhada) e
gera um mosaico 2x2 com os mesmos 4 quadros (10%, 37%, 63% e 90% da duracao)
que o anotador A usa.

Saidas:
  data/anotacao/amostra_anotador_B.csv  codigo -> video_id (versionado; a
                                        pagina de anotacao nao o recebe)
  <pasta>/A001.jpg ... A100.jpg         mosaicos (nao versionados: sao
                                        quadros do dataset)

Uso (a partir da raiz do projeto):
    python src/anotacao_amostra.py --imagens <pasta>
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
POSICOES = (0.10, 0.37, 0.63, 0.90)
CELULA = (400, 300)  # largura x altura de cada quadro no mosaico (4:3)
N_AMOSTRA, SEMENTE = 100, 42


def quadros(caminho, n_quadros):
    alvos = sorted({int((n_quadros - 1) * f) for f in POSICOES})
    cap = cv2.VideoCapture(str(caminho))
    lidos, i = {}, 0
    while i <= alvos[-1]:
        if i in alvos:
            ok, q = cap.read()
            if not ok:
                break
            lidos[i] = q
        elif not cap.grab():
            break
        i += 1
    cap.release()
    ultimo = lidos[max(lidos)]
    return [lidos.get(int((n_quadros - 1) * f), ultimo) for f in POSICOES]


def caber(q, w, h, fundo=(24, 24, 24)):
    """Encaixa o quadro numa celula w x h sem distorcer (faixas nas bordas)."""
    qh, qw = q.shape[:2]
    e = min(w / qw, h / qh)
    r = cv2.resize(q, (max(1, int(qw * e)), max(1, int(qh * e))), interpolation=cv2.INTER_AREA)
    cel = np.full((h, w, 3), fundo, np.uint8)
    y, x = (h - r.shape[0]) // 2, (w - r.shape[1]) // 2
    cel[y:y + r.shape[0], x:x + r.shape[1]] = r
    return cel


def mosaico(caminho, n_quadros):
    w, h = CELULA
    c = [caber(q, w, h) for q in quadros(caminho, n_quadros)]
    sep = np.full((h, 6, 3), 24, np.uint8)
    lin = [np.hstack([c[0], sep, c[1]]), np.hstack([c[2], sep, c[3]])]
    return np.vstack([lin[0], np.full((6, lin[0].shape[1], 3), 24, np.uint8), lin[1]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--imagens", required=True, help="pasta dos mosaicos (fora do git)")
    a = ap.parse_args()
    aud = pd.read_csv(RAIZ / "data" / "auditoria.csv")
    v = aud[(aud.rotulo == 1) & ~aud.excluido].reset_index(drop=True)
    rng = np.random.default_rng(SEMENTE)
    # estratificado por formato, proporcional (arredondamento pelo maior resto)
    prop = v.formato.value_counts() / len(v) * N_AMOSTRA
    n = prop.astype(int)
    for f in (prop - n).sort_values(ascending=False).index[: N_AMOSTRA - n.sum()]:
        n[f] += 1
    escolhidos = pd.concat([v[v.formato == f].sample(n=int(k), random_state=SEMENTE)
                            for f, k in n.items()])
    escolhidos = escolhidos.iloc[rng.permutation(len(escolhidos))].reset_index(drop=True)
    escolhidos["codigo"] = [f"A{i + 1:03d}" for i in range(len(escolhidos))]

    pasta = Path(a.imagens)
    pasta.mkdir(parents=True, exist_ok=True)
    for r in escolhidos.itertuples():
        cv2.imwrite(str(pasta / f"{r.codigo}.jpg"), mosaico(RAIZ / r.caminho, r.n_quadros),
                    [cv2.IMWRITE_JPEG_QUALITY, 82])
    saida = RAIZ / "data" / "anotacao"
    saida.mkdir(parents=True, exist_ok=True)
    escolhidos[["codigo", "video_id", "formato"]].to_csv(saida / "amostra_anotador_B.csv", index=False)
    print(f"{len(escolhidos)} videos ({n.to_dict()}) -> {pasta}")


if __name__ == "__main__":
    main()
