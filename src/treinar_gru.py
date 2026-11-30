"""Etapa 6 - Treina a GRU (3 sementes) e o experimento com quadros embaralhados.

Configuracao do roteiro: BCEWithLogitsLoss, Adam(lr=1e-3, weight_decay=1e-4),
lotes de 32, ate 60 epocas, parada antecipada (guarda a epoca de melhor F1 de
validacao, para apos 8 epocas sem melhora). So treino e validacao: o teste nao
e lido aqui.

Modos:
  --sanidade        treina em 20 videos de treino; a perda tem que ir quase a zero
  (padrao)          GRU normal, sementes 0, 1 e 2
  --embaralhado     mesma GRU, mas com a ordem dos 16 quadros sorteada em cada
                    video (uma permutacao fixa por video, em treino e validacao).
                    Se o F1 cair, a GRU usa a ordem temporal.

Saidas em results/:
  gru_s{0,1,2}.pt / gru_emb_s{0,1,2}.pt   checkpoints (melhor epoca)
  gru_historico.json                      perda e F1 por epoca, por semente
  gru_resumo.json                         F1 val por semente, media e desvio
  fig_curvas_gru.png                      curvas de treino e validacao

Uso (a partir da raiz do projeto):
    python src/treinar_gru.py --sanidade
    python src/treinar_gru.py
    python src/treinar_gru.py --embaralhado
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, TensorDataset

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / "src"))
from modelo_gru import ClassificadorGRU  # noqa: E402

SEMENTES = [0, 1, 2]
EPOCAS, PACIENCIA, LOTE = 60, 8, 32


def carregar(pasta, split):
    d = np.load(Path(pasta) / f"{split}.npz")
    return torch.tensor(d["X"]), torch.tensor(d["y"], dtype=torch.float32)


def embaralhar_quadros(X, semente):
    """Permutacao aleatoria e fixa dos 16 quadros de cada video."""
    g = torch.Generator().manual_seed(semente)
    idx = torch.argsort(torch.rand(X.shape[0], X.shape[1], generator=g), dim=1)
    return torch.gather(X, 1, idx[..., None].expand(-1, -1, X.shape[2]))


def avaliar(modelo, X, y, perda_fn):
    modelo.eval()
    with torch.no_grad():
        logit = modelo(X)
        p = torch.sigmoid(logit).numpy()
    return float(perda_fn(logit, y)), f1_score(y.numpy(), p > 0.5), p


def treinar(semente, Xtr, ytr, Xva, yva, checkpoint=None, epocas=EPOCAS, paciencia=PACIENCIA,
            oculto=128, dropout=0.3):
    torch.manual_seed(semente)
    np.random.seed(semente)
    g = torch.Generator().manual_seed(semente)
    dl = DataLoader(TensorDataset(Xtr, ytr), batch_size=LOTE, shuffle=True, generator=g)
    modelo = ClassificadorGRU(oculto=oculto, dropout=dropout)
    opt = torch.optim.Adam(modelo.parameters(), lr=1e-3, weight_decay=1e-4)
    perda_fn = torch.nn.BCEWithLogitsLoss()
    hist = {"perda_treino": [], "f1_treino": [], "perda_val": [], "f1_val": []}
    melhor, sem_melhora, melhor_epoca, melhor_p = -1.0, 0, 0, None
    for epoca in range(epocas):
        modelo.train()
        for xb, yb in dl:
            opt.zero_grad()
            perda_fn(modelo(xb), yb).backward()
            opt.step()
        pt, ft, _ = avaliar(modelo, Xtr, ytr, perda_fn)
        pv, fv, p = avaliar(modelo, Xva, yva, perda_fn)
        for k, v in zip(hist, (pt, ft, pv, fv)):
            hist[k].append(round(v, 5))
        if fv > melhor:
            melhor, sem_melhora, melhor_epoca, melhor_p = fv, 0, epoca + 1, p
            if checkpoint:
                torch.save(modelo.state_dict(), checkpoint)
        else:
            sem_melhora += 1
            if sem_melhora >= paciencia:
                break
    return {"f1_val": melhor, "melhor_epoca": melhor_epoca, "epocas_rodadas": len(hist["f1_val"]),
            "historico": hist, "prob_val": melhor_p}


def sanidade(Xtr, ytr):
    idx = torch.cat([torch.where(ytr == c)[0][:10] for c in (0, 1)])  # 10 de cada classe
    r = treinar(0, Xtr[idx], ytr[idx], Xtr[idx], ytr[idx], epocas=100, paciencia=100)
    perdas = r["historico"]["perda_treino"]
    print(f"sanidade (20 videos): perda epoca 1 = {perdas[0]:.4f} -> final = {perdas[-1]:.4f}; "
          f"F1 treino = {r['historico']['f1_treino'][-1]:.3f}")
    print("OK: a perda foi quase a zero" if perdas[-1] < 0.05 else "ATENCAO: a perda nao caiu - bug?")


CONFIGS = [(128, 0.3), (128, 0.5), (64, 0.3), (64, 0.5)]  # (oculto, dropout); roteiro: Etapa 6


def busca(Xtr, ytr, Xva, yva, embaralhado):
    """Compara configuracoes pelo F1 medio de validacao nas 3 sementes."""
    if embaralhado:
        Xtr, Xva = embaralhar_quadros(Xtr, 100), embaralhar_quadros(Xva, 200)
    linhas = []
    for oculto, dropout in CONFIGS:
        rs = [treinar(s, Xtr, ytr, Xva, yva, oculto=oculto, dropout=dropout) for s in SEMENTES]
        f1 = np.array([r["f1_val"] for r in rs])
        pv = np.array([min(r["historico"]["perda_val"]) for r in rs])
        linhas.append({"oculto": oculto, "dropout": dropout, "f1_val_media": round(float(f1.mean()), 4),
                       "f1_val_desvio": round(float(f1.std(ddof=1)), 4),
                       "menor_perda_val_media": round(float(pv.mean()), 4),
                       "melhor_epoca": [r["melhor_epoca"] for r in rs]})
        print(linhas[-1])
    nome = "busca_gru_emb" if embaralhado else "busca_gru"
    (RAIZ / "results" / f"{nome}.json").write_text(json.dumps(linhas, indent=1))


def figura(historicos, saida):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.5))
    cores = ["#1f77b4", "#ff7f0e", "#2ca02c"]
    for (nome, h), c in zip(historicos.items(), cores):
        ep = range(1, len(h["perda_treino"]) + 1)
        a1.plot(ep, h["perda_treino"], color=c, ls="--", label=f"{nome} treino")
        a1.plot(ep, h["perda_val"], color=c, label=f"{nome} validacao")
        a2.plot(ep, h["f1_treino"], color=c, ls="--", label=f"{nome} treino")
        a2.plot(ep, h["f1_val"], color=c, label=f"{nome} validacao")
    a1.set(xlabel="epoca", ylabel="perda (BCE)", title="Perda")
    a2.set(xlabel="epoca", ylabel="F1 (limiar 0,5)", title="F1", ylim=(0.85, 1.005))
    for a in (a1, a2):
        a.grid(alpha=0.3)
        a.legend(fontsize=8)
    fig.suptitle("GRU - curvas de treino e validacao (tracejado = treino)")
    fig.tight_layout()
    fig.savefig(saida, dpi=150)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pasta", default=str(RAIZ / "data" / "features"))
    ap.add_argument("--sanidade", action="store_true")
    ap.add_argument("--embaralhado", action="store_true")
    ap.add_argument("--oculto", type=int, default=128)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--busca", action="store_true",
                    help="compara configuracoes contra sobreajuste (so validacao) e sai")
    a = ap.parse_args()

    Xtr, ytr = carregar(a.pasta, "train")
    Xva, yva = carregar(a.pasta, "val")
    if a.sanidade:
        return sanidade(Xtr, ytr)

    if a.busca:
        return busca(Xtr, ytr, Xva, yva, a.embaralhado)

    nome = "gru_emb" if a.embaralhado else "gru"
    if a.embaralhado:
        Xtr, Xva = embaralhar_quadros(Xtr, 100), embaralhar_quadros(Xva, 200)

    res, historicos = {}, {}
    for s in SEMENTES:
        r = treinar(s, Xtr, ytr, Xva, yva, checkpoint=RAIZ / "results" / f"{nome}_s{s}.pt",
                    oculto=a.oculto, dropout=a.dropout)
        res[f"s{s}"] = {k: r[k] for k in ("f1_val", "melhor_epoca", "epocas_rodadas")}
        res[f"s{s}"]["prob_val"] = [round(float(p), 5) for p in r["prob_val"]]
        historicos[f"semente {s}"] = r["historico"]
        print(f"{nome} semente {s}: F1 val = {r['f1_val']:.3f} (melhor epoca {r['melhor_epoca']}, "
              f"{r['epocas_rodadas']} rodadas)")

    f1s = np.array([res[f"s{s}"]["f1_val"] for s in SEMENTES])
    print(f"{nome}: F1 val = {f1s.mean():.3f} +- {f1s.std(ddof=1):.3f}")

    arq_resumo = RAIZ / "results" / "gru_resumo.json"
    resumo = json.loads(arq_resumo.read_text()) if arq_resumo.exists() else {}
    resumo[nome] = {"oculto": a.oculto, "dropout": a.dropout, "f1_val_media": round(float(f1s.mean()), 4),
                    "f1_val_desvio": round(float(f1s.std(ddof=1)), 4), "por_semente": res}
    arq_resumo.write_text(json.dumps(resumo, indent=1))

    arq_hist = RAIZ / "results" / "gru_historico.json"
    hist_all = json.loads(arq_hist.read_text()) if arq_hist.exists() else {}
    hist_all[nome] = historicos
    arq_hist.write_text(json.dumps(hist_all))
    if not a.embaralhado:
        figura(historicos, RAIZ / "results" / "fig_curvas_gru.png")


if __name__ == "__main__":
    main()
