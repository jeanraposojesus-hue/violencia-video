"""P3 - Paginas para o anotador A (protocolo, Secao 7 e desvio 1).

Gera folhas de contato com os 997 videos violentos validos em ORDEM ALEATORIA
(semente 7), 24 por folha, cada um como uma faixa com os mesmos 4 quadros do
anotador B (10%, 37%, 63% e 90%). Cada faixa e identificada so por
"folha-posicao" (ex.: 05-17); a correspondencia indice -> video fica em
<pasta>/indice.csv, que o anotador nao consulta durante a anotacao.

Uso:
    python src/anotacao_paginas_A.py --pasta <pasta fora do git>
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))
from anotacao_amostra import caber, quadros  # noqa: E402

POR_FOLHA, COLS = 24, 2
W, H = 220, 165  # cada quadro


def faixa(caminho, n_quadros, rotulo):
    qs = [caber(q, W, H) for q in quadros(caminho, n_quadros)]
    sep = np.full((H, 4, 3), 24, np.uint8)
    f = np.hstack([qs[0], sep, qs[1], sep, qs[2], sep, qs[3]])
    barra = np.full((30, f.shape[1], 3), 245, np.uint8)
    cv2.putText(barra, rotulo, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (20, 20, 20), 2, cv2.LINE_AA)
    return np.vstack([barra, f])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pasta", required=True)
    a = ap.parse_args()
    aud = pd.read_csv(RAIZ / "data" / "auditoria.csv")
    v = aud[(aud.rotulo == 1) & ~aud.excluido].sample(frac=1, random_state=7).reset_index(drop=True)
    pasta = Path(a.pasta)
    pasta.mkdir(parents=True, exist_ok=True)
    linhas = []
    for k in range(0, len(v), POR_FOLHA):
        folha = k // POR_FOLHA + 1
        faixas = []
        for j, r in enumerate(v.iloc[k:k + POR_FOLHA].itertuples(), start=1):
            idx = f"{folha:02d}-{j:02d}"
            faixas.append(faixa(RAIZ / r.caminho, r.n_quadros, idx))
            linhas.append({"indice": idx, "video_id": r.video_id})
        vazia = np.full_like(faixas[0], 255)
        while len(faixas) % COLS:
            faixas.append(vazia)
        sepv = np.full((faixas[0].shape[0], 14, 3), 255, np.uint8)
        grade = [np.hstack([faixas[i], sepv, faixas[i + 1]]) for i in range(0, len(faixas), COLS)]
        seph = np.full((10, grade[0].shape[1], 3), 255, np.uint8)
        img = np.vstack([x for g in grade for x in (g, seph)][:-1])
        cv2.imwrite(str(pasta / f"folha_{folha:02d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 80])
    pd.DataFrame(linhas).to_csv(pasta / "indice.csv", index=False)
    print(f"{len(v)} videos em {folha} folhas -> {pasta}")


if __name__ == "__main__":
    main()
