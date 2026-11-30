"""Etapa 6 - Modelo temporal: GRU sobre os 16 vetores da ResNet-18.

A GRU percorre os 16 quadros EM ORDEM; o estado oculto depois do ultimo quadro
resume a sequencia e uma camada linear da o logit (violencia) por video.
"""
import torch.nn as nn


class ClassificadorGRU(nn.Module):
    def __init__(self, entrada=512, oculto=128, dropout=0.3):
        super().__init__()
        self.gru = nn.GRU(entrada, oculto, batch_first=True)
        self.saida = nn.Sequential(nn.Dropout(dropout), nn.Linear(oculto, 1))

    def forward(self, x):                      # x: (lote, 16, 512)
        _, h = self.gru(x)                     # h: (1, lote, oculto)
        return self.saida(h[-1]).squeeze(1)    # logit por video
