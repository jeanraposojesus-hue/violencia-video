"""Etapa 4 - Confere os arquivos de caracteristicas.

Para cada split: formato (N, 16, 512), sem NaN/inf, ids e rotulos na mesma
ordem do CSV. Mostra tambem estatisticas simples (o vetor da ResNet sai de uma
ReLU + media global, entao deve ser >= 0).

Uso (a partir da raiz do projeto):
    python src/conferir_features.py [--pasta data/features]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pasta", default=str(RAIZ / "data" / "features"))
    a = ap.parse_args()
    tudo_ok = True
    for split in ["train", "val", "test"]:
        p = Path(a.pasta) / f"{split}.npz"
        if not p.exists():
            print(f"{split}: arquivo ausente")
            tudo_ok = False
            continue
        d = np.load(p, allow_pickle=False)
        X, y, ids = d["X"], d["y"], d["ids"]
        dim = X.shape[-1] if X.shape[-1] in (512, 768) else 512  # 512 ResNet-18, 768 ViT-B/16
        df = pd.read_csv(RAIZ / "splits" / f"{split}.csv").head(len(ids))
        checks = {
            f"formato (N,16,{dim})": X.ndim == 3 and X.shape[1:] == (16, dim),
            "N igual ao CSV": len(X) == len(pd.read_csv(RAIZ / "splits" / f"{split}.csv")),
            "sem NaN/inf": bool(np.isfinite(X).all()),
            "ids na ordem do CSV": (ids == df.video_id.values).all(),
            "rotulos iguais ao CSV": (y == df.rotulo.values).all(),
            **({"valores >= 0 (saida de ReLU)": bool((X >= 0).all())} if dim == 512 else {}),
        }
        ok = all(checks.values())
        tudo_ok &= ok
        print(f"{split}: X={X.shape} media={X.mean():.3f} desvio={X.std():.3f} "
              f"{'OK' if ok else 'FALHOU'}")
        for nome, v in checks.items():
            if not v:
                print(f"   x {nome}")
    print("TUDO OK" if tudo_ok else "HA PROBLEMAS")


if __name__ == "__main__":
    main()
