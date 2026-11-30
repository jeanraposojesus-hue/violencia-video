"""Etapa 3 - Amostragem temporal e pre-processamento com OpenCV.

amostrar(caminho) devolve um array float32 (16, 3, 224, 224): 16 quadros
igualmente espacados, em ordem, redimensionados para 224x224, em RGB e
normalizados com media e desvio do ImageNet (o formato que a ResNet espera).

Diferencas em relacao ao roteiro:
- n_quadros pode ser passado (contagem real do inventario), sem depender de
  CAP_PROP_FRAME_COUNT.
- Se um quadro pedido nao puder ser lido, usa o ultimo lido antes dele; se
  faltar logo o primeiro, usa o primeiro que existir. Nunca devolve None.
- inicio/fim (indices de quadro) permitem amostrar so um trecho (Etapa 8).

Uso como script (teste rapido):
    python src/amostragem.py data/raw/RLVS/Violence/V_1.mp4
"""
import sys

import cv2
import numpy as np

MEDIA = np.array([0.485, 0.456, 0.406], dtype=np.float32)  # ImageNet
DESVIO = np.array([0.229, 0.224, 0.225], dtype=np.float32)
N_QUADROS = 16
LADO = 224


def indices_alvo(total, n=N_QUADROS, inicio=0, fim=None):
    """n indices igualmente espacados entre inicio e fim (inclusive)."""
    fim = total - 1 if fim is None else min(fim, total - 1)
    return np.linspace(inicio, max(fim, inicio), n).round().astype(int)


def ler_quadros(caminho, alvo, lado=LADO):
    """Le o video em sequencia e guarda so os quadros em `alvo` (RGB, lado x lado)."""
    cap = cv2.VideoCapture(str(caminho))
    queridos, guardados, i = set(alvo.tolist()), {}, 0
    while i <= alvo[-1]:
        if i in queridos:
            ok, q = cap.read()
            if not ok:
                break
            q = cv2.resize(q, (lado, lado), interpolation=cv2.INTER_AREA)
            guardados[i] = cv2.cvtColor(q, cv2.COLOR_BGR2RGB)
        elif not cap.grab():
            break
        i += 1
    cap.release()
    if not guardados:
        raise RuntimeError(f"nenhum quadro lido de {caminho}")
    seq, anterior = [], guardados[min(guardados)]
    for j in alvo:  # se faltar quadro, repete o anterior
        anterior = guardados.get(j, anterior)
        seq.append(anterior)
    return np.stack(seq)  # (n, lado, lado, 3) uint8


def normalizar(quadros_rgb):
    """uint8 (n, H, W, 3) -> float32 (n, 3, H, W) normalizado pelo ImageNet."""
    x = quadros_rgb.astype(np.float32) / 255.0
    x = (x - MEDIA) / DESVIO
    return np.ascontiguousarray(x.transpose(0, 3, 1, 2))


def desnormalizar(x):
    """float32 (n, 3, H, W) -> uint8 (n, H, W, 3), para exibir."""
    img = x.transpose(0, 2, 3, 1) * DESVIO + MEDIA
    return (np.clip(img, 0, 1) * 255).round().astype(np.uint8)


def amostrar(caminho, n=N_QUADROS, lado=LADO, n_quadros=None, inicio=0, fim=None):
    """Devolve (n, 3, lado, lado) float32 pronto para a CNN."""
    if n_quadros is None:
        cap = cv2.VideoCapture(str(caminho))
        n_quadros = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
    alvo = indices_alvo(max(n_quadros, 1), n, inicio, fim)
    return normalizar(ler_quadros(caminho, alvo, lado))


if __name__ == "__main__":
    x = amostrar(sys.argv[1])
    print(x.shape, x.dtype, "NaN:", bool(np.isnan(x).any()),
          f"min={x.min():.2f} max={x.max():.2f}")
