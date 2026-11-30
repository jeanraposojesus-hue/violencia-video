"""Etapa 1 - Baixa o RLVS do Kaggle e extrai em data/raw/RLVS/.

O ZIP oficial (mohamedmustafa/real-life-violence-situations-dataset, versao 1)
traz DUAS copias identicas do dataset (conferido por CRC). So a primeira,
"Real Life Violence Dataset/", e extraida.

Credencial (uma das duas):
- variavel KAGGLE_API_TOKEN com um token novo (KGAT_...), ou
- ~/.kaggle/kaggle.json com {"username": ..., "key": ...} (chmod 600).

Uso (a partir da raiz do projeto):
    python src/baixar_rlvs.py
"""
import base64
import hashlib
import json
import os
import shutil
import urllib.request
import zipfile
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
ZIP = RAIZ / "dl" / "rlvs.zip"
DESTINO = RAIZ / "data" / "raw" / "RLVS"
URL = ("https://www.kaggle.com/api/v1/datasets/download/"
       "mohamedmustafa/real-life-violence-situations-dataset")
SHA256_ESPERADO = "4fb2933dae16cf10ec441d7165fb8e31fc64676493fe8f66c55e359e1c211c74"
PREFIXO = "Real Life Violence Dataset/"


def cabecalho_auth():
    token = os.environ.get("KAGGLE_API_TOKEN")
    if token:
        return {"Authorization": f"Bearer {token}"}
    cred = Path.home() / ".kaggle" / "kaggle.json"
    if cred.exists():
        d = json.loads(cred.read_text())
        par = base64.b64encode(f"{d['username']}:{d['key']}".encode()).decode()
        return {"Authorization": f"Basic {par}"}
    raise SystemExit("Sem credencial: defina KAGGLE_API_TOKEN ou crie ~/.kaggle/kaggle.json")


def baixar():
    ZIP.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(URL, headers=cabecalho_auth())
    with urllib.request.urlopen(req) as r, open(ZIP, "wb") as f:
        total = int(r.headers.get("Content-Length", 0))
        lido = 0
        while bloco := r.read(1 << 22):
            f.write(bloco)
            lido += len(bloco)
            if total:
                print(f"\r{lido / 2**20:,.0f} / {total / 2**20:,.0f} MB", end="", flush=True)
    print()


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while bloco := f.read(1 << 22):
            h.update(bloco)
    return h.hexdigest()


def extrair():
    with zipfile.ZipFile(ZIP) as z:
        membros = [i for i in z.infolist() if i.filename.startswith(PREFIXO) and not i.is_dir()]
        for i in membros:
            alvo = DESTINO / i.filename[len(PREFIXO):]
            alvo.parent.mkdir(parents=True, exist_ok=True)
            with z.open(i) as src, open(alvo, "wb") as dst:
                shutil.copyfileobj(src, dst)
    print(f"{len(membros)} videos extraidos em {DESTINO.relative_to(RAIZ)}")


def main():
    if not ZIP.exists():
        baixar()
    h = sha256(ZIP)
    print("sha256:", h, "(confere)" if h == SHA256_ESPERADO else "(DIFERENTE do registrado!)")
    extrair()
    for c in ("Violence", "NonViolence"):
        print(c, sum(1 for _ in (DESTINO / c).iterdir()))


if __name__ == "__main__":
    main()
