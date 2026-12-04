"""Experimentos comparativos - os 5 classificadores e a selecao interna
(protocolo pre-registrado, docs/protocolo_experimentos.md, Secoes 4 e 5).

Cada classificador expoe a mesma interface: ajustar(config, X, y, semente) e
prob(modelo, X). A funcao `selecionar_e_treinar` implementa a Secao 5:
divisao interna 80/20 por grupo, grade de 4 configuracoes, retreino da
vencedora (3 sementes nas redes, media das probabilidades) e limiar pela
validacao interna.
"""
import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

torch.set_num_threads(4)
LIMIARES = np.round(np.arange(0.05, 0.96, 0.01), 2)
SEMENTES_REDE = (0, 1, 2)


# ---------------------------------------------------------------- redes
class Recorrente(nn.Module):
    def __init__(self, tipo, entrada, oculto, dropout):
        super().__init__()
        self.rnn = (nn.LSTM if tipo == "lstm" else nn.GRU)(entrada, oculto, batch_first=True)
        self.saida = nn.Sequential(nn.Dropout(dropout), nn.Linear(oculto, 1))

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.saida(out[:, -1]).squeeze(1)  # ultimo estado


class TransformerTemporal(nn.Module):
    def __init__(self, entrada, d_model, dropout, n_quadros=16):
        super().__init__()
        self.proj = nn.Linear(entrada, d_model)
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos = nn.Parameter(torch.zeros(1, n_quadros + 1, d_model))
        nn.init.trunc_normal_(self.pos, std=0.02)
        nn.init.trunc_normal_(self.cls, std=0.02)
        camada = nn.TransformerEncoderLayer(d_model, nhead=4, dim_feedforward=2 * d_model,
                                            dropout=dropout, batch_first=True)
        self.enc = nn.TransformerEncoder(camada, num_layers=2)
        self.saida = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 1))

    def forward(self, x):
        h = self.proj(x)
        h = torch.cat([self.cls.expand(len(h), -1, -1), h], dim=1) + self.pos[:, : h.shape[1] + 1]
        return self.saida(self.enc(h)[:, 0]).squeeze(1)  # token CLS


def _rede(tipo, cfg, dim):
    if tipo == "transformer":
        return TransformerTemporal(dim, cfg["d_model"], cfg["dropout"])
    return Recorrente(tipo, dim, cfg["oculto"], cfg["dropout"])


def _prob_rede(m, X):
    m.eval()
    with torch.no_grad():
        return torch.sigmoid(m(torch.as_tensor(X))).numpy()


def treinar_rede(tipo, cfg, Xa, ya, Xv, yv, semente, metrica):
    """Adam, BCE, lotes de 32, ate 60 epocas, parada pela metrica na validacao interna."""
    torch.manual_seed(semente)
    g = torch.Generator().manual_seed(semente)
    m = _rede(tipo, cfg, Xa.shape[-1])
    opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-4)
    perda = nn.BCEWithLogitsLoss()
    Xa_t, ya_t = torch.as_tensor(Xa), torch.as_tensor(ya, dtype=torch.float32)
    melhor, estado, sem = -1.0, None, 0
    for _ in range(60):
        m.train()
        for i in torch.randperm(len(Xa_t), generator=g).split(32):
            opt.zero_grad()
            perda(m(Xa_t[i]), ya_t[i]).backward()
            opt.step()
        v = metrica(yv, _prob_rede(m, Xv) >= 0.5)
        if v > melhor:
            melhor, estado, sem = v, {k: t.clone() for k, t in m.state_dict().items()}, 0
        else:
            sem += 1
            if sem >= 8:
                break
    m.load_state_dict(estado)
    return m, melhor


# ---------------------------------------------------------- classificadores
CLASSIFICADORES = {
    "logistica": [{"C": c} for c in (0.001, 0.01, 0.1, 1)],
    "random_forest": [{"max_features": mf, "min_samples_leaf": ml}
                      for mf in ("sqrt", 0.1) for ml in (1, 5)],
    "lstm": [{"oculto": o, "dropout": d} for o in (64, 128) for d in (0.3, 0.5)],
    "gru": [{"oculto": o, "dropout": d} for o in (64, 128) for d in (0.3, 0.5)],
    "transformer": [{"d_model": dm, "dropout": d} for dm in (64, 128) for d in (0.1, 0.3)],
}
REDES = {"lstm", "gru", "transformer"}


def _plano(nome, cfg):
    if nome == "logistica":
        return make_pipeline(StandardScaler(), LogisticRegression(C=cfg["C"], max_iter=5000))
    return RandomForestClassifier(n_estimators=500, max_features=cfg["max_features"],
                                  min_samples_leaf=cfg["min_samples_leaf"], n_jobs=4, random_state=0)


def ajustar(nome, cfg, Xa, ya, Xv, yv, sementes, metrica):
    """Treina e devolve uma funcao prob(X). Classificadores planos usam a media dos 16 quadros."""
    if nome in REDES:
        modelos = [treinar_rede(nome, cfg, Xa, ya, Xv, yv, s, metrica)[0] for s in sementes]
        return lambda X: np.mean([_prob_rede(m, X) for m in modelos], axis=0)
    m = _plano(nome, cfg).fit(Xa.mean(1), ya)
    return lambda X: m.predict_proba(X.mean(1))[:, 1]


def divisao_interna(y, estrato, grupos, semente=0):
    """80/20 por grupo, estratificada (uma dobra de StratifiedGroupKFold(5))."""
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=semente)
    return next(sgkf.split(np.zeros(len(y)), estrato, grupos))


def selecionar_e_treinar(nome, X, y, estrato, grupos, tarefa="violencia"):
    """Secao 5 do protocolo. Devolve (prob, limiar, config_vencedora, valor_interno)."""
    metrica = f1_score if tarefa == "violencia" else balanced_accuracy_score
    ia, iv = divisao_interna(y, estrato, grupos)
    Xa, ya, Xv, yv = X[ia], y[ia], X[iv], y[iv]
    notas = []
    for cfg in CLASSIFICADORES[nome]:
        p = ajustar(nome, cfg, Xa, ya, Xv, yv, (0,), metrica)(Xv)
        notas.append(metrica(yv, p >= 0.5))
    k = int(np.argmax(notas))  # empate: a primeira (mais simples)
    cfg = CLASSIFICADORES[nome][k]
    prob = ajustar(nome, cfg, Xa, ya, Xv, yv, SEMENTES_REDE if nome in REDES else (0,), metrica)
    pv = prob(Xv)
    vals = [metrica(yv, pv >= t) for t in LIMIARES]
    limiar = float(LIMIARES[int(np.argmax(vals))])
    return prob, limiar, cfg, float(max(vals))
