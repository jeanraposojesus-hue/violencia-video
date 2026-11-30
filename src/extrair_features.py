"""Etapa 4 - Extrai caracteristicas com a ResNet-18 pre-treinada e congelada.

Cada video vira uma matriz (16, 512): um vetor de 512 valores por quadro
(ResNet-18 do ImageNet com a ultima camada trocada por identidade). Grava
data/features/{split}.npz com X (N, 16, 512) float32, y (N,) e ids (N,), na
mesma ordem dos CSVs de splits/.

A leitura dos videos (o gargalo) roda em paralelo num DataLoader; a CNN roda
na GPU se houver.

Uso (a partir da raiz do projeto, de preferencia dentro do tmux):
    python src/extrair_features.py                       # train, val e test
    python src/extrair_features.py --limite 8 --saida /tmp/teste   # teste rapido
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchvision
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))
from amostragem import amostrar  # noqa: E402


class Videos(Dataset):
    def __init__(self, df):
        self.caminhos = df.caminho.tolist()
        self.n_quadros = df.n_quadros.tolist()

    def __len__(self):
        return len(self.caminhos)

    def __getitem__(self, i):
        return torch.from_numpy(amostrar(RAIZ / self.caminhos[i], n_quadros=self.n_quadros[i]))


def criar_cnn(disp):
    cnn = torchvision.models.resnet18(weights="IMAGENET1K_V1")
    cnn.fc = torch.nn.Identity()  # 512 valores por imagem em vez de 1000 classes
    return cnn.eval().to(disp)  # eval(): BatchNorm e Dropout em modo de inferencia


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    ap.add_argument("--limite", type=int, help="so os N primeiros videos de cada split (teste)")
    ap.add_argument("--saida", default=str(RAIZ / "data" / "features"))
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--videos-por-lote", type=int, default=8)
    a = ap.parse_args()

    disp = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"dispositivo: {disp}" + (f" ({torch.cuda.get_device_name(0)})" if disp == "cuda" else ""))
    torch.manual_seed(0)
    cnn = criar_cnn(disp)
    saida = Path(a.saida)
    saida.mkdir(parents=True, exist_ok=True)
    tempos = {}

    for split in a.splits:
        df = pd.read_csv(RAIZ / "splits" / f"{split}.csv")
        if a.limite:
            df = df.head(a.limite)
        dl = DataLoader(Videos(df), batch_size=a.videos_por_lote, num_workers=a.workers,
                        shuffle=False, pin_memory=(disp == "cuda"))
        X = np.zeros((len(df), 16, 512), dtype=np.float32)
        t0, k = time.time(), 0
        with torch.no_grad():
            for lote in tqdm(dl, desc=split):  # lote: (B, 16, 3, 224, 224)
                b = lote.shape[0]
                f = cnn(lote.view(-1, 3, 224, 224).to(disp, non_blocking=True))
                X[k:k + b] = f.view(b, 16, 512).cpu().numpy()
                k += b
        assert k == len(df) and not np.isnan(X).any()
        np.savez(saida / f"{split}.npz", X=X, y=df.rotulo.values.astype(np.int64),
                 ids=np.array(df.video_id.tolist(), dtype="U"))
        tempos[split] = round(time.time() - t0, 1)
        print(f"{split}: X={X.shape} em {tempos[split]} s -> {saida / f'{split}.npz'}")

    info = {"dispositivo": disp, "torch": torch.__version__, "torchvision": torchvision.__version__,
            "modelo": "resnet18 IMAGENET1K_V1, fc=Identity, eval()", "tempo_s": tempos,
            "limite": a.limite}
    (saida / "extracao_info.json").write_text(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
