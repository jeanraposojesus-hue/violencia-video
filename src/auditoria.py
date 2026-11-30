"""Etapa 2 - Auditoria: assinatura visual e grupos de duplicatas.

1. Para cada video legivel, calcula o perceptual hash (pHash 64 bits) de 3
   quadros, a 25%, 50% e 75% da duracao. Os quadros sao lidos em sequencia,
   que da o mesmo resultado em qualquer maquina; o seek do OpenCV nao garante isso.
2. Compara todos os pares de videos. A distancia entre dois videos e a MEDIANA
   das 3 distancias de Hamming entre quadros na mesma posicao (25-25, 50-50,
   75-75). Se for <= LIMIAR, os dois vao para o mesmo grupo (union-find).
3. Marca exclusoes (ilegivel, duracao > 60 s, rotulo conflitante) e o formato
   tecnico (224_fmp4 = lote re-codificado pelos autores em 224x224/FMP4;
   original = demais).
4. Grava data/auditoria.csv = inventario + hash_25/50/75, formato, grupo,
   tamanho_grupo e excluido/motivo_exclusao.

Limiar 16 (calibrado a mao com mosaicos, ver results/etapa2_relatorio.md):
ate 16 os pares ainda sao trechos da mesma fonte; a partir de 18 surgem grupos
mistos de cenas diferentes, e em 20 um grupo gigante de 692 videos.

Uso (a partir da raiz do projeto):
    python src/auditoria.py [--limiar 16]
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import imagehash
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

RAIZ = Path(__file__).resolve().parent.parent
POSICOES = (0.25, 0.50, 0.75)
DURACAO_MAX_S = 60.0  # decisao da Etapa 2: videos mais longos sao compilacoes
# Conferidos a mao: mesmo arquivo (md5 identico) com os dois rotulos.
ROTULO_CONFLITANTE = {
    "Violence/V_504": "rotulo conflitante (copia identica de NonViolence/NV_226, partida de tenis)",
}


def assinatura(args):
    """Devolve os 3 pHashes (hex) de um video, lendo os quadros em sequencia."""
    caminho_rel, n_quadros = args
    alvos = sorted({int((n_quadros - 1) * f) for f in POSICOES})
    cap = cv2.VideoCapture(str(RAIZ / caminho_rel))
    hashes, i = {}, 0
    while i <= alvos[-1]:
        if i in alvos:
            ok, q = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(q, cv2.COLOR_BGR2RGB)
            hashes[i] = str(imagehash.phash(Image.fromarray(rgb)))
        elif not cap.grab():
            break
        i += 1
    cap.release()
    return [hashes.get(int((n_quadros - 1) * f)) for f in POSICOES]


def hex_para_bits(hexes):
    """Converte uma lista de hashes hex (64 bits) numa matriz (N, 64) de 0/1."""
    return np.array([[int(b) for b in bin(int(h, 16))[2:].zfill(64)] for h in hexes], dtype=np.uint8)


def distancias_mediana(df):
    """Matriz (N, N) com a mediana das 3 distancias de Hamming entre quadros alinhados."""
    d = []
    for col in ("hash_25", "hash_50", "hash_75"):
        b = hex_para_bits(df[col]).astype(np.int32)
        # Hamming = bits diferentes = 64 - iguais; iguais = b.b' + (1-b).(1-b')'
        iguais = b @ b.T + (1 - b) @ (1 - b).T
        d.append(64 - iguais)
    return np.median(np.stack(d), axis=0)


def agrupar(dist, limiar):
    """Union-find sobre os pares com distancia <= limiar. Devolve o grupo de cada video."""
    n = len(dist)
    pai = list(range(n))

    def raiz(x):
        while pai[x] != x:
            pai[x] = pai[pai[x]]
            x = pai[x]
        return x

    ii, jj = np.where(np.triu(dist <= limiar, k=1))
    for i, j in zip(ii, jj):
        ri, rj = raiz(i), raiz(j)
        if ri != rj:
            pai[max(ri, rj)] = min(ri, rj)
    return np.array([raiz(i) for i in range(n)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limiar", type=int, default=16)
    a = ap.parse_args()

    inv = pd.read_csv(RAIZ / "data" / "inventario.csv")
    inv["excluido"] = False
    inv["motivo_exclusao"] = ""
    inv.loc[~inv.legivel, ["excluido", "motivo_exclusao"]] = [True, "ilegivel"]
    longo = inv.legivel & (inv.duracao_s > DURACAO_MAX_S)
    inv.loc[longo, ["excluido", "motivo_exclusao"]] = [True, f"duracao > {DURACAO_MAX_S:.0f} s"]
    for vid, motivo in ROTULO_CONFLITANTE.items():
        inv.loc[inv.video_id == vid, ["excluido", "motivo_exclusao"]] = [True, motivo]
    inv["formato"] = np.where((inv.largura == 224) & (inv.altura == 224) & (inv.codec == "FMP4"),
                              "224_fmp4", "original")

    cache = RAIZ / "data" / "hashes.csv"
    if cache.exists():
        hs = pd.read_csv(cache)
    else:
        leg = inv[inv.legivel]
        with ProcessPoolExecutor(max_workers=os.cpu_count()) as ex:
            res = list(tqdm(ex.map(assinatura, zip(leg.caminho, leg.n_quadros), chunksize=4),
                            total=len(leg), desc="pHash"))
        hs = pd.DataFrame(res, columns=["hash_25", "hash_50", "hash_75"])
        hs.insert(0, "video_id", leg.video_id.values)
        hs.to_csv(cache, index=False)
    df = inv.merge(hs, on="video_id", how="left")

    ok = df[~df.excluido & df.hash_25.notna() & df.hash_50.notna() & df.hash_75.notna()].copy()
    sem_hash = df.index.difference(ok.index).difference(df[df.excluido].index)
    df.loc[sem_hash, ["excluido", "motivo_exclusao"]] = [True, "sem hash"]

    dist = distancias_mediana(ok)
    raizes = agrupar(dist, a.limiar)
    ids = ok.video_id.values
    ok["grupo"] = [ids[r] for r in raizes]  # grupo = video_id do representante
    df = df.merge(ok[["video_id", "grupo"]], on="video_id", how="left")
    df["tamanho_grupo"] = df.groupby("grupo").video_id.transform("size")
    np.save(RAIZ / "data" / "dist_phash.npy", dist.astype(np.uint8))
    pd.Series(ids).to_csv(RAIZ / "data" / "dist_phash_ids.csv", index=False, header=["video_id"])

    df.to_csv(RAIZ / "data" / "auditoria.csv", index=False)
    g = df[df.grupo.notna()].groupby("grupo")
    multi = g.filter(lambda x: len(x) > 1)
    print(f"limiar={a.limiar}: {len(ok)} videos validos, {g.ngroups} grupos")
    print(f"grupos com >1 video: {multi.grupo.nunique()} ({len(multi)} videos); "
          f"maior grupo: {g.size().max()}")
    misto = multi.groupby("grupo").rotulo.nunique().gt(1).sum()
    print(f"grupos com as duas classes: {misto}")
    print("excluidos:", df[df.excluido].groupby("motivo_exclusao").size().to_dict())


if __name__ == "__main__":
    main()
