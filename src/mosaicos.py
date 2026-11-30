"""Etapa 2 - Mosaicos para conferencia visual.

Subcomandos:
  grupos   uma linha por grupo de duplicatas (um quadro de cada membro)
  pares    pares de videos com distancia pHash numa faixa (para calibrar o limiar)
  videos   4 quadros por video, 20 videos por imagem (rotulo de ambiente/fonte)

Uso (a partir da raiz do projeto):
  python src/mosaicos.py grupos --saida results/mosaicos/grupos
  python src/mosaicos.py pares --min 9 --max 12 --saida results/mosaicos/pares
  python src/mosaicos.py videos --split test --saida results/mosaicos/ambiente_test
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
LARG, ALT = 192, 144


def quadros(caminho_rel, n_quadros, posicoes):
    """Le os quadros nas posicoes relativas pedidas, em sequencia."""
    alvos = [int((n_quadros - 1) * f) for f in posicoes]
    cap = cv2.VideoCapture(str(RAIZ / caminho_rel))
    out, i = {}, 0
    while i <= max(alvos):
        if i in alvos:
            ok, q = cap.read()
            if not ok:
                break
            out[i] = cv2.resize(q, (LARG, ALT), interpolation=cv2.INTER_AREA)
        elif not cap.grab():
            break
        i += 1
    cap.release()
    vazio = np.zeros((ALT, LARG, 3), np.uint8)
    return [out.get(a, vazio) for a in alvos]


def rotular(img, texto, cor=(0, 255, 255)):
    cv2.rectangle(img, (0, 0), (LARG, 16), (0, 0, 0), -1)
    cv2.putText(img, texto, (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, cor, 1, cv2.LINE_AA)
    return img


def salvar_paginas(linhas, saida, por_pagina, prefixo):
    saida.mkdir(parents=True, exist_ok=True)
    larg = max(l.shape[1] for l in linhas)
    linhas = [np.pad(l, ((0, 0), (0, larg - l.shape[1]), (0, 0))) for l in linhas]
    for k in range(0, len(linhas), por_pagina):
        cv2.imwrite(str(saida / f"{prefixo}_{k // por_pagina:03d}.jpg"),
                    np.vstack(linhas[k:k + por_pagina]), [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(f"{(len(linhas) + por_pagina - 1) // por_pagina} paginas em {saida}")


def cmd_grupos(df, a):
    multi = df[df.tamanho_grupo > 1].sort_values(["tamanho_grupo", "grupo"], ascending=[False, True])
    linhas = []
    for g, m in multi.groupby("grupo", sort=False):
        tiles = [rotular(quadros(r.caminho, r.n_quadros, [0.5])[0],
                         r.video_id.replace("NonViolence/", "NV/").replace("Violence/", "V/"),
                         (0, 255, 255) if r.rotulo else (255, 200, 0))
                 for r in m.itertuples()][:8]
        linhas.append(np.hstack(tiles))
    salvar_paginas(linhas, Path(a.saida), 10, "grupos")


def cmd_pares(df, a):
    dist = np.load(RAIZ / "data" / "dist_phash.npy")
    ids = pd.read_csv(RAIZ / "data" / "dist_phash_ids.csv").video_id.values
    ii, jj = np.where(np.triu((dist >= a.min) & (dist <= a.max), k=1))
    por_id = df.set_index("video_id")
    linhas = []
    for i, j in sorted(zip(ii, jj), key=lambda p: dist[p]):
        tiles = []
        for v in (ids[i], ids[j]):
            r = por_id.loc[v]
            qs = quadros(r.caminho, r.n_quadros, [0.25, 0.5, 0.75])
            qs[0] = rotular(qs[0], f"{v} d={dist[i, j]}")
            tiles += qs
        linhas.append(np.hstack(tiles[:3] + [np.full((ALT, 8, 3), 255, np.uint8)] + tiles[3:]))
    salvar_paginas(linhas, Path(a.saida), 8, "pares")


def cmd_videos(df, a):
    sel = df[~df.excluido]
    if a.split:
        sel = sel[sel.split == a.split]
    linhas = []
    for n, r in enumerate(sel.itertuples()):
        qs = quadros(r.caminho, r.n_quadros, [0.1, 0.37, 0.63, 0.9])
        qs[0] = rotular(qs[0], f"#{n} {r.video_id}")
        linhas.append(np.hstack(qs))
    # 2 videos por linha, 10 linhas = 20 videos por pagina
    pares = [np.hstack([linhas[k], np.full((ALT, 8, 3), 255, np.uint8),
                        linhas[k + 1] if k + 1 < len(linhas) else np.zeros_like(linhas[k])])
             for k in range(0, len(linhas), 2)]
    salvar_paginas(pares, Path(a.saida), 10, "videos")
    sel.assign(indice_mosaico=range(len(sel)))[["indice_mosaico", "video_id"]].to_csv(
        Path(a.saida) / "indice.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("modo", choices=["grupos", "pares", "videos"])
    ap.add_argument("--saida", required=True)
    ap.add_argument("--min", type=int, default=9)
    ap.add_argument("--max", type=int, default=12)
    ap.add_argument("--split")
    a = ap.parse_args()
    df = pd.read_csv(RAIZ / "data" / "auditoria.csv")
    if a.split:
        df = df.merge(pd.concat([pd.read_csv(RAIZ / "splits" / f"{s}.csv")[["video_id", "split"]]
                                 for s in ("train", "val", "test")]), on="video_id", how="left")
    {"grupos": cmd_grupos, "pares": cmd_pares, "videos": cmd_videos}[a.modo](df, a)


if __name__ == "__main__":
    main()
