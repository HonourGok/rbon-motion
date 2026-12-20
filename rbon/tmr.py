"""TMR-architecture text-motion scorer (selector-side semantic evidence).

Loads the public `ZeyuLing/motius-evaluator-universal-smplh-joints66` weights
(TMR architecture, Petrovich et al. ICCV 2023) without the closed-source motius
package. The architecture below is a faithful copy of Mathux/TMR
(src/model/actor.py, MIT licence); weight names match one-to-one.

Motion input: 22 SMPL body joints, xyz, 30 fps, canonicalised (see
`canonicalize_joints`). Text input: DistilBERT token features (768-d).
"""
from __future__ import annotations

import json
import os
from typing import List, Optional

import numpy as np
import torch
import torch.nn as nn
from einops import repeat

HF_REPO = "ZeyuLing/motius-evaluator-universal-smplh-joints66"


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe[None], persistent=False)  # (1, L, D) batch_first

    def forward(self, x):
        return self.dropout(x + self.pe[:, : x.shape[1]])


class ACTORStyleEncoder(nn.Module):
    def __init__(self, nfeats, vae=True, latent_dim=256, ff_size=1024, num_layers=6, num_heads=4,
                 dropout=0.1, activation="gelu"):
        super().__init__()
        self.projection = nn.Linear(nfeats, latent_dim)
        self.nbtokens = 2 if vae else 1
        self.tokens = nn.Parameter(torch.randn(self.nbtokens, latent_dim))
        self.sequence_pos_encoding = PositionalEncoding(latent_dim, dropout)
        layer = nn.TransformerEncoderLayer(latent_dim, num_heads, ff_size, dropout, activation, batch_first=True)
        self.seqTransEncoder = nn.TransformerEncoder(layer, num_layers=num_layers, enable_nested_tensor=False)

    def forward(self, x, mask):
        x = self.projection(x)
        bs = len(x)
        tokens = repeat(self.tokens, "n d -> b n d", b=bs)
        xseq = torch.cat((tokens, x), 1)
        aug_mask = torch.cat((torch.ones((bs, self.nbtokens), dtype=torch.bool, device=x.device), mask), 1)
        xseq = self.sequence_pos_encoding(xseq)
        final = self.seqTransEncoder(xseq, src_key_padding_mask=~aug_mask)
        return final[:, : self.nbtokens]  # (B, 2, D): mu, logvar


class ACTORStyleDecoder(nn.Module):
    def __init__(self, nfeats, latent_dim=256, ff_size=1024, num_layers=6, num_heads=4, dropout=0.1,
                 activation="gelu"):
        super().__init__()
        self.sequence_pos_encoding = PositionalEncoding(latent_dim, dropout)
        layer = nn.TransformerDecoderLayer(latent_dim, num_heads, ff_size, dropout, activation, batch_first=True)
        self.seqTransDecoder = nn.TransformerDecoder(layer, num_layers=num_layers)
        self.final_layer = nn.Linear(latent_dim, nfeats)

    def forward(self, z, mask):
        bs, nframes = mask.shape
        tq = self.sequence_pos_encoding(torch.zeros(bs, nframes, z.shape[-1], device=z.device))
        out = self.final_layer(self.seqTransDecoder(tgt=tq, memory=z[:, None], tgt_key_padding_mask=~mask))
        out[~mask] = 0
        return out


class TMRScorer(nn.Module):
    """Cosine similarity between text and motion in TMR's joint latent space."""

    def __init__(self, artifact_dir: Optional[str] = None, device: str = "cpu"):
        super().__init__()
        if artifact_dir is None:
            from huggingface_hub import snapshot_download
            artifact_dir = snapshot_download(HF_REPO)
        cfg = json.load(open(os.path.join(artifact_dir, "config.json")))
        a = cfg["arch"]
        kw = dict(latent_dim=a["latent_dim"], ff_size=a["ff_size"], num_layers=a["num_layers"],
                  num_heads=a["num_heads"], dropout=a["dropout"], activation=a["activation"])
        self.text_encoder = ACTORStyleEncoder(cfg["text_nfeats"], vae=cfg["vae"], **kw)
        self.motion_encoder = ACTORStyleEncoder(cfg["motion_nfeats"], vae=cfg["vae"], **kw)
        self.motion_decoder = ACTORStyleDecoder(cfg["motion_nfeats"], **kw)
        from safetensors.torch import load_file
        missing, unexpected = self.load_state_dict(load_file(os.path.join(artifact_dir, "model.safetensors")),
                                                   strict=False)
        assert not unexpected, unexpected
        assert all("pe" in m or "sentence_bert" in m or "token_model" in m for m in missing), missing
        self.register_buffer("mean", torch.from_numpy(np.load(os.path.join(artifact_dir, "stats/mean.npy"))).float())
        self.register_buffer("std", torch.from_numpy(np.load(os.path.join(artifact_dir, "stats/std.npy"))).float())
        from transformers import AutoModel, AutoTokenizer
        te = os.path.join(artifact_dir, "text_encoder")
        self.tokenizer = AutoTokenizer.from_pretrained(te)
        self.token_model = AutoModel.from_pretrained(te)
        self.eval().to(device)
        self.device = device

    # ---- text ----
    @torch.no_grad()
    def encode_text(self, texts: List[str], batch_size: int = 64) -> torch.Tensor:
        outs = []
        for i in range(0, len(texts), batch_size):
            enc = self.tokenizer(texts[i:i + batch_size], return_tensors="pt", padding=True).to(self.device)
            h = self.token_model(**enc).last_hidden_state
            mu = self.text_encoder(h, enc["attention_mask"].bool())[:, 0]
            outs.append(mu)
        return torch.cat(outs)

    # ---- motion ----
    @torch.no_grad()
    def encode_motion(self, joints: np.ndarray | List[np.ndarray], batch_size: int = 64) -> torch.Tensor:
        """joints: list of (T, 22, 3) arrays, already canonicalised, 30 fps."""
        if isinstance(joints, np.ndarray) and joints.ndim == 3:
            joints = [joints]
        outs = []
        for i in range(0, len(joints), batch_size):
            chunk = joints[i:i + batch_size]
            T = max(len(j) for j in chunk)
            x = torch.zeros(len(chunk), T, 66)
            mask = torch.zeros(len(chunk), T, dtype=torch.bool)
            for b, j in enumerate(chunk):
                x[b, : len(j)] = torch.from_numpy(np.asarray(j, dtype=np.float32).reshape(len(j), 66))
                mask[b, : len(j)] = True
            x = (x.to(self.device) - self.mean) / self.std
            x[~mask.to(self.device)] = 0
            outs.append(self.motion_encoder(x, mask.to(self.device))[:, 0])
        return torch.cat(outs)

    @torch.no_grad()
    def decode(self, latent: torch.Tensor, nframes: int) -> np.ndarray:
        mask = torch.ones(len(latent), nframes, dtype=torch.bool, device=self.device)
        x = self.motion_decoder(latent, mask) * self.std + self.mean
        return x.reshape(len(latent), nframes, 22, 3).cpu().numpy()

    @staticmethod
    def cosine(t: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
        t = torch.nn.functional.normalize(t, dim=-1)
        m = torch.nn.functional.normalize(m, dim=-1)
        return t @ m.T
