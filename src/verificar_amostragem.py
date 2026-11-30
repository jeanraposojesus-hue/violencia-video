"""Etapa 3 - Confere amostrar() em todos os videos validos e gera a figura.

1. Roda amostrar() em todos os videos dos splits de treino e validacao (o teste
   continua trancado; ele so e lido na Etapa 4) e confere formato, tipo e NaN.
2. Gera results/fig_16_quadros.png com os 16 quadros de um video violento e de
   um nao violento do treino, desfazendo a normalizacao para exibir.
3. Grava results/amostragem_resumo.json com a taxa efetiva de amostragem.

Uso (a partir da raiz do projeto):
    python src/verificar_amostragem.py
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))
from amostragem import N_QUADROS, amostrar, desnormalizar, indices_alvo  # noqa: E402

# Mesma sala e mesmas pessoas nas duas classes: a diferenca visivel e so a acao.
EXEMPLOS = {"Violence": "Violence/V_1", "NonViolence": "NonViolence/NV_1"}


def checar(args):
    caminho, n_quadros = args
    x = amostrar(RAIZ / caminho, n_quadros=n_quadros)
    return x.shape == (16, 3, 224, 224) and x.dtype == np.float32 and not np.isnan(x).any()


def main():
    df = pd.concat([pd.read_csv(RAIZ / "splits" / f"{s}.csv") for s in ("train", "val")])
    with ProcessPoolExecutor(max_workers=os.cpu_count()) as ex:
        ok = list(tqdm(ex.map(checar, zip(df.caminho, df.n_quadros), chunksize=4),
                       total=len(df), desc="amostrar"))
    falhas = df.video_id[~np.array(ok)].tolist()
    print(f"{sum(ok)}/{len(df)} videos com (16, 3, 224, 224) float32 sem NaN; falhas: {falhas}")

    # Figura: escolhe exemplos do treino (nunca do teste)
    treino = pd.read_csv(RAIZ / "splits" / "train.csv").set_index("video_id")
    fig, eixos = plt.subplots(4, 8, figsize=(16, 9.2))
    for linha, (classe, vid) in enumerate(EXEMPLOS.items()):
        assert vid in treino.index, f"{vid} nao esta no treino"
        r = treino.loc[vid]
        imgs = desnormalizar(amostrar(RAIZ / r.caminho, n_quadros=r.n_quadros))
        idx = indices_alvo(r.n_quadros)
        for k in range(N_QUADROS):
            ax = eixos[2 * linha + k // 8, k % 8]
            ax.imshow(imgs[k])
            ax.set_title(f"{idx[k] / r.fps:.2f} s", fontsize=8)
            ax.axis("off")
        eixos[2 * linha, 0].text(0, 1.25, f"{vid}  ({r.duracao_s:.1f} s, {r.fps:.0f} fps, "
                                 f"{16 / r.duracao_s:.1f} quadros/s amostrados)",
                                 transform=eixos[2 * linha, 0].transAxes, fontsize=11,
                                 ha="left", va="bottom", weight="bold")
    fig.suptitle("16 quadros igualmente espacados por video - o que o modelo 've'", fontsize=12)
    fig.tight_layout()
    fig.savefig(RAIZ / "results" / "fig_16_quadros.png", dpi=120)

    taxa = 16 / df.duracao_s
    resumo = {
        "videos_verificados": len(df), "falhas": falhas,
        "taxa_efetiva_hz": {"mediana": round(float(taxa.median()), 2),
                            "min": round(float(taxa.min()), 2), "max": round(float(taxa.max()), 2)},
        "intervalo_entre_amostras_s_mediana": round(float((df.duracao_s / 15).median()), 3),
        "fps_original_mediano": float(df.fps.median()),
        "exemplos_figura": EXEMPLOS,
    }
    (RAIZ / "results" / "amostragem_resumo.json").write_text(json.dumps(resumo, indent=2, ensure_ascii=False))
    print(json.dumps(resumo, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
