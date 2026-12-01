#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""模型：E1 起点检测（Conv / BiLSTM）与 E2 主任务（位置基线 / bar-pooled Transformer）。"""
from __future__ import annotations
import torch
import torch.nn as nn


# ============================================================ E1 起点检测
class StartConv(nn.Module):
    """全卷积逐帧分类器。膨胀卷积给出 ~9s 感受野（>1 个八拍）。"""

    def __init__(self, C=59, d=192, drop=0.1, kernel=7, dil=(1, 2, 4, 8, 16, 32)):
        super().__init__()
        layers, cin = [], C
        for dl in dil:
            layers += [nn.Conv1d(cin, d, kernel, padding=kernel // 2 * dl, dilation=dl),
                       nn.GroupNorm(8, d), nn.GELU(), nn.Dropout(drop)]
            cin = d
        self.body = nn.Sequential(*layers)
        self.head = nn.Conv1d(d, 1, 1)

    def forward(self, x):                    # [B,T,C]
        h = self.body(x.transpose(1, 2))
        return self.head(h).squeeze(1)       # [B,T]


class StartLSTM(nn.Module):
    """双向 LSTM，直接看整曲。"""

    def __init__(self, C=59, h=256, layers=2, drop=0.1):
        super().__init__()
        self.norm = nn.LayerNorm(C)
        self.lstm = nn.LSTM(C, h, layers, batch_first=True, bidirectional=True, dropout=drop)
        self.head = nn.Linear(2 * h, 1)

    def forward(self, x):
        h, _ = self.lstm(self.norm(x))
        return self.head(h).squeeze(-1)


# ============================================================ E2 主任务
class PosBaseline(nn.Module):
    """P0：只喂 bar 序号，无音频 —— 泄漏诊断基线。"""

    def __init__(self, d=128, ncls=9, layers=4, nhead=4, K=128, drop=0.1):
        super().__init__()
        self.emb = nn.Embedding(K, d)
        self.pos = nn.Parameter(torch.randn(1, K, d) * 0.02)
        enc = nn.TransformerEncoderLayer(d, nhead, 4 * d, drop, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(enc, layers)
        self.head = nn.Linear(d, ncls)

    def forward(self, idx, mask):
        x = self.emb(idx.clamp(max=127)) + self.pos[:, :idx.shape[1]]
        return self.head(self.enc(x, src_key_padding_mask=~mask))


class BarTransformer(nn.Module):
    """P1：Conv1D 帧编码 → 逐 bar 注意力池化 → Transformer → 逐 bar 9 分类。"""

    def __init__(self, C=59, NF=32, d=256, nhead=8, layers=6, ncls=9, p=0.2, K=128):
        super().__init__()
        self.frame = nn.Sequential(
            nn.Conv1d(C, 128, 5, padding=2), nn.GELU(), nn.Dropout(p),
            nn.Conv1d(128, d, 5, padding=2), nn.GELU())
        self.pool = nn.MultiheadAttention(d, 4, batch_first=True)
        self.q = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        self.pos = nn.Parameter(torch.randn(1, K, d) * 0.02)
        enc = nn.TransformerEncoderLayer(d, nhead, 4 * d, p, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(enc, layers)
        self.head = nn.Linear(d, ncls)
        self.d = d

    def forward(self, x, mask):              # x [B,K,NF,C]
        B, K = x.shape[:2]
        h = self.frame(x.reshape(B * K, x.shape[2], -1).transpose(1, 2)).transpose(1, 2)
        tok, _ = self.pool(self.q.expand(B * K, -1, -1), h, h)
        tok = tok.reshape(B, K, self.d) + self.pos[:, :K]
        tok = self.enc(tok, src_key_padding_mask=~mask)
        return self.head(tok)


class BarTransformerStart(BarTransformer):
    """E4 串联：主模型 + 逐帧起点头（共享帧编码器）。"""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.start_head = nn.Conv1d(self.d, 1, 1)

    def forward_full(self, x, mask, feats_T):
        """feats_T: [B,T,C] 整曲特征，用于起点头（此处仅示意，实际训练分开）。"""
        return self.forward(x, mask)
