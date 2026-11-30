"""Etapa 8 - Monta videos longos de demonstracao a partir de clipes do teste.

Concatena clipes do conjunto de teste (ja aberto na Etapa 7; nada aqui ajusta
o modelo) em um unico video 640x360 a 30 fps, e grava ao lado um JSON com os
trechos realmente violentos, para comparar com a saida do demo.py.

Uso (a partir da raiz do projeto):
    python src/montar_video_demo.py
Gera data/demo/montagem_{1,2}.mp4 e montagem_{1,2}_verdade.json (fora do git).
"""
import json
import subprocess
from pathlib import Path

import cv2
import pandas as pd

RAIZ = Path(__file__).resolve().parent.parent
SAIDA = RAIZ / "data" / "demo"

# 1: sequencia tipica, com clipes que a GRU acerta.
# 2: inclui casos dificeis da analise de erros (agressao so no fim, esporte, corrida).
MONTAGENS = {
    "montagem_1": ["NonViolence/NV_311", "Violence/V_159", "NonViolence/NV_764",
                   "Violence/V_344", "NonViolence/NV_890", "Violence/V_25", "NonViolence/NV_181"],
    "montagem_2": ["NonViolence/NV_116", "Violence/V_381", "NonViolence/NV_20", "Violence/V_667",
                   "NonViolence/NV_565", "Violence/V_906", "NonViolence/NV_334"],
}


def main():
    SAIDA.mkdir(parents=True, exist_ok=True)
    teste = pd.read_csv(RAIZ / "splits" / "test.csv").set_index("video_id")
    for nome, ids in MONTAGENS.items():
        lista, t, violento = SAIDA / f"{nome}_lista.txt", 0.0, []
        partes = []
        for k, vid in enumerate(ids):
            r = teste.loc[vid]
            parte = SAIDA / f"{nome}_parte{k}.mp4"
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(RAIZ / r.caminho), "-an",
                            "-vf", "scale=640:360:force_original_aspect_ratio=decrease,"
                                   "pad=640:360:(ow-iw)/2:(oh-ih)/2,fps=30,format=yuv420p",
                            "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", str(parte)],
                           check=True)
            cap = cv2.VideoCapture(str(parte))
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
            dur = n / 30.0
            if r.rotulo == 1:
                violento.append([round(t, 2), round(t + dur, 2)])
            partes.append({"video_id": vid, "inicio_s": round(t, 2), "fim_s": round(t + dur, 2),
                           "rotulo": int(r.rotulo)})
            t += dur
        lista.write_text("".join(f"file '{SAIDA / f'{nome}_parte{k}.mp4'}'\n" for k in range(len(ids))))
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(lista),
                        "-c", "copy", str(SAIDA / f"{nome}.mp4")], check=True)
        for k in range(len(ids)):
            (SAIDA / f"{nome}_parte{k}.mp4").unlink()
        lista.unlink()
        (SAIDA / f"{nome}_verdade.json").write_text(json.dumps(
            {"violento_s": violento, "partes": partes}, indent=1))
        print(f"{nome}.mp4: {t:.1f} s, {len(ids)} clipes, trechos violentos {violento}")


if __name__ == "__main__":
    main()
