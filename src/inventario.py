"""Etapa 1 - Inventario do RLVS.

Para cada video em data/raw/RLVS/{Violence,NonViolence}/ registra uma linha em
data/inventario.csv com as propriedades do arquivo.

Diferencas em relacao ao roteiro:
- Os quadros sao contados lendo o video ate o fim (n_quadros). O valor do
  cabecalho (CAP_PROP_FRAME_COUNT) fica em n_quadros_meta, so para conferencia.
- video_id = "<classe>/<nome>", para nomes repetidos entre pastas nao colidirem.
- caminho e relativo a raiz do projeto: o mesmo CSV funciona em qualquer maquina.
- erros_decodificacao: linhas de erro do ffmpeg ao decodificar o video inteiro
  (0 = limpo; -1 = ffmpeg ausente). Videos com erros continuam legiveis.
- Roda em paralelo, um processo por nucleo.

Uso (a partir da raiz do projeto):
    python src/inventario.py
"""
import os
import shutil
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import pandas as pd
from tqdm import tqdm

RAIZ = Path(__file__).resolve().parent.parent
PASTA_RLVS = RAIZ / "data" / "raw" / "RLVS"
SAIDA = RAIZ / "data" / "inventario.csv"
CLASSES = [("Violence", 1), ("NonViolence", 0)]
EXTENSOES = {".mp4", ".avi", ".mov", ".mkv", ".mpg", ".mpeg", ".wmv", ".webm"}
TOLERANCIA_DIVERGENCIA = 0.02  # 2% de diferenca entre cabecalho e contagem real
FFMPEG = shutil.which("ffmpeg")  # opcional: conta erros de decodificacao


def contar_erros_decodificacao(p):
    """Decodifica o video inteiro com ffmpeg e conta as linhas de erro.

    Devolve -1 se o ffmpeg nao estiver instalado (coluna fica sem informacao).
    """
    if not FFMPEG:
        return -1
    r = subprocess.run([FFMPEG, "-nostdin", "-v", "error", "-i", str(p), "-f", "null", "-"],
                       capture_output=True, text=True)
    return len([l for l in r.stderr.splitlines() if l.strip()])


def descrever(args):
    """Abre um video e devolve um dict com suas propriedades."""
    caminho_rel, classe, rotulo = args
    p = RAIZ / caminho_rel
    cap = cv2.VideoCapture(str(p))
    aberto = cap.isOpened()
    fps = cap.get(cv2.CAP_PROP_FPS) if aberto else 0.0
    n_meta = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if aberto else 0
    largura = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) if aberto else 0
    altura = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) if aberto else 0
    fourcc_int = int(cap.get(cv2.CAP_PROP_FOURCC)) if aberto else 0
    codec = "".join(chr((fourcc_int >> 8 * k) & 0xFF) for k in range(4)).strip("\x00 ")

    primeiro_ok = aberto and cap.read()[0]
    n = 1 if primeiro_ok else 0
    while primeiro_ok and cap.grab():  # grab() avanca sem converter o quadro
        n += 1
    cap.release()

    erros_dec = contar_erros_decodificacao(p)
    fps_valido = fps if fps and 0 < fps < 1000 else None
    divergente = n_meta <= 0 or abs(n_meta - n) > TOLERANCIA_DIVERGENCIA * max(n, 1)
    return dict(
        video_id=f"{classe}/{p.stem}",
        caminho=caminho_rel,
        classe=classe,
        rotulo=rotulo,
        extensao=p.suffix.lower(),
        codec=codec,
        legivel=bool(primeiro_ok and n > 0),
        fps=fps,
        n_quadros=n,
        n_quadros_meta=n_meta,
        contagem_divergente=bool(divergente),
        erros_decodificacao=erros_dec,
        duracao_s=n / fps_valido if fps_valido and n else None,
        largura=largura,
        altura=altura,
        bytes=p.stat().st_size,
    )


def main():
    tarefas = []
    for classe, rotulo in CLASSES:
        pasta = PASTA_RLVS / classe
        if not pasta.is_dir():
            raise SystemExit(f"Pasta nao encontrada: {pasta}")
        for p in sorted(pasta.iterdir()):
            if p.is_file() and p.suffix.lower() in EXTENSOES:
                tarefas.append((p.relative_to(RAIZ).as_posix(), classe, rotulo))

    with ProcessPoolExecutor(max_workers=os.cpu_count()) as ex:
        linhas = list(tqdm(ex.map(descrever, tarefas, chunksize=4),
                           total=len(tarefas), desc="inventario"))

    df = pd.DataFrame(linhas)
    assert df.video_id.is_unique, "video_id repetido"
    df.to_csv(SAIDA, index=False)
    print(f"{len(df)} videos -> {SAIDA.relative_to(RAIZ)}")
    print(df.groupby("classe").agg(videos=("video_id", "size"),
                                   ilegiveis=("legivel", lambda s: int((~s).sum())),
                                   divergentes=("contagem_divergente", "sum"),
                                   com_erros_dec=("erros_decodificacao", lambda s: int((s > 0).sum()))))
    if not FFMPEG:
        print("Aviso: ffmpeg nao encontrado; erros_decodificacao = -1 (sem verificacao).")


if __name__ == "__main__":
    main()
