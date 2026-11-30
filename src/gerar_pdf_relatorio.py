"""Gera docs/relatorio_final.pdf a partir de docs/relatorio_final.md.

Converte o Markdown em HTML (pacote `markdown`), aplica um estilo de documento
academico A4 e imprime em PDF com o Chromium em modo headless. As imagens do
Markdown (caminhos relativos a docs/) entram no PDF com a legenda tirada do
texto alternativo.

Uso (a partir da raiz do projeto):
    python src/gerar_pdf_relatorio.py [--chrome /caminho/do/chrome]
"""
import argparse
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import markdown

RAIZ = Path(__file__).resolve().parent.parent
MD = RAIZ / "docs" / "relatorio_final.md"
PDF = RAIZ / "docs" / "relatorio_final.pdf"

CSS = """
@page { size: A4; margin: 22mm 20mm 22mm 20mm;
  @bottom-center { content: counter(page); font: 9pt 'Carlito', 'Liberation Sans', sans-serif; color: #6b7280; } }
html { font-family: 'Caladea', 'Liberation Serif', serif; font-size: 11pt;
  line-height: 1.5; color: #1f2937; }
body { margin: 0; }
h1 { font-family: 'Carlito', 'Liberation Sans', sans-serif; font-size: 21pt; line-height: 1.2;
  color: #14213D; margin: 0 0 6pt; }
h2 { font-family: 'Carlito', 'Liberation Sans', sans-serif; font-size: 14pt; color: #14213D;
  margin: 20pt 0 6pt; padding-bottom: 3pt; border-bottom: 1.2pt solid #B4491A; break-after: avoid; }
h3 { font-family: 'Carlito', 'Liberation Sans', sans-serif; font-size: 11.5pt; color: #14213D;
  margin: 14pt 0 4pt; break-after: avoid; }
p { margin: 0 0 7pt; text-align: justify; hyphens: auto; }
ul, ol { margin: 0 0 8pt; padding-left: 18pt; }
li { margin: 0 0 3pt; }
blockquote { margin: 8pt 0; padding: 6pt 12pt; background: #f4f2ec; border-left: 3pt solid #B4491A;
  color: #4b5563; font-size: 9.8pt; }
blockquote p { margin: 0; text-align: left; }
hr { border: none; border-top: 0.8pt solid #d1d5db; margin: 12pt 0; }
code { font-family: 'DejaVu Sans Mono', monospace; font-size: 8.8pt; background: #f1f1ee;
  padding: 0.5pt 3pt; border-radius: 2pt; }
table { border-collapse: collapse; width: 100%; margin: 6pt 0 10pt; font-family: 'Carlito', 'Liberation Sans', sans-serif;
  font-size: 9.6pt; break-inside: avoid; }
th { background: #14213D; color: #f7f6f2; font-weight: 600; text-align: left; padding: 4pt 6pt; }
td { padding: 3.5pt 6pt; border-bottom: 0.6pt solid #e5e7eb; }
td.num { text-align: right; white-space: nowrap; }
tr:nth-child(even) td { background: #f8f7f3; }
figure { margin: 10pt 0 12pt; text-align: center; break-inside: avoid; }
figure img { max-width: 100%; max-height: 92mm; }
figcaption { font-family: 'Carlito', 'Liberation Sans', sans-serif; font-size: 8.6pt; color: #4b5563; margin-top: 4pt;
  text-align: center; }
.cabecalho p { text-align: left; margin: 0; color: #4b5563; }
"""


def para_html(texto_md):
    corpo = markdown.markdown(texto_md, extensions=["tables", "sane_lists"], tab_length=2)
    # <p><img alt=".." src=".."></p>  ->  <figure> com legenda
    corpo = re.sub(r'<p><img alt="([^"]*)" src="([^"]*)" ?/?></p>',
                   lambda m: f'<figure><img src="{m.group(2)}" alt="{m.group(1)}">'
                             f'<figcaption>{m.group(1)}</figcaption></figure>', corpo)
    # alinha a direita as colunas numericas das tabelas (celulas so com numeros)
    corpo = re.sub(r'<td(?: style="text-align: right;")?>([0-9.,+\-–± %]+)</td>', r'<td class="num">\1</td>', corpo)
    # o bloco logo apos o titulo (disciplina, aluno) vira cabecalho
    corpo = corpo.replace("</h1>\n<p>", '</h1>\n<div class="cabecalho"><p>', 1)
    corpo = corpo.replace("</p>\n<blockquote>", "</p></div>\n<blockquote>", 1)
    return f"""<!doctype html><html lang="pt-BR"><head><meta charset="utf-8">
<title>Detecção de violência em vídeos por visão computacional</title><style>{CSS}</style></head>
<body>{corpo}</body></html>"""


def achar_chrome(arg):
    for c in [arg, shutil.which("chromium"), shutil.which("google-chrome"),
              "/opt/pw-browsers/chromium-1243/chrome-linux64/chrome"]:
        if c and Path(c).exists():
            return c
    raise SystemExit("Chromium/Chrome nao encontrado: use --chrome /caminho")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chrome")
    a = ap.parse_args()
    html = para_html(MD.read_text(encoding="utf-8"))
    # o HTML fica em docs/ para os caminhos ../results/... das imagens funcionarem
    with tempfile.NamedTemporaryFile("w", suffix=".html", dir=MD.parent, delete=False,
                                     encoding="utf-8") as f:
        f.write(html)
        tmp = Path(f.name)
    try:
        subprocess.run([achar_chrome(a.chrome), "--headless", "--no-sandbox", "--disable-gpu",
                        "--no-pdf-header-footer", "--allow-file-access-from-files",
                        f"--print-to-pdf={PDF}", tmp.as_uri()],
                       check=True, capture_output=True)
    finally:
        tmp.unlink()
    print(f"PDF: {PDF.relative_to(RAIZ)} ({PDF.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
