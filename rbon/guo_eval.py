"""Held-out semantic evaluator: official HumanML3D text-motion matching model.

Guo et al., "Generating Diverse and Natural 3D Human Motions From Text", CVPR 2022.
Weights: `ZeyuLing/motius-evaluator-humanml3d-official` (re-packaged official
release, not retrained). Network code follows EricGuo5513/text-to-motion
(networks/modules.py, MIT). It is a different architecture (BiGRU), trained on
different data (HumanML3D) and uses a different motion representation (263-d at
20 fps) than the selector-side TMR scorer, so the selector never sees the metric
it is judged by.
"""
from __future__ import annotations

import os
import pickle
from typing import List, Sequence

import numpy as np
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence

HF_REPO = "ZeyuLing/motius-evaluator-humanml3d-official"

POS = {'VERB': 0, 'NOUN': 1, 'DET': 2, 'ADP': 3, 'NUM': 4, 'AUX': 5, 'PRON': 6, 'ADJ': 7, 'ADV': 8, 'Loc_VIP': 9,
       'Body_VIP': 10, 'Obj_VIP': 11, 'Act_VIP': 12, 'Desc_VIP': 13, 'OTHER': 14}
VIP = {
    'Loc_VIP': ('left', 'right', 'clockwise', 'counterclockwise', 'anticlockwise', 'forward', 'back', 'backward',
                'up', 'down', 'straight', 'curve'),
    'Body_VIP': ('arm', 'chin', 'foot', 'feet', 'face', 'hand', 'mouth', 'leg', 'waist', 'eye', 'knee', 'shoulder',
                 'thigh'),
    'Obj_VIP': ('stair', 'dumbbell', 'chair', 'window', 'floor', 'car', 'ball', 'handrail', 'baseball', 'basketball'),
    'Act_VIP': ('walk', 'run', 'swing', 'pick', 'bring', 'kick', 'put', 'squat', 'throw', 'hop', 'dance', 'jump',
                'turn', 'stumble', 'dance', 'stop', 'sit', 'lift', 'lower', 'raise', 'wash', 'stand', 'kneel',
                'stroll', 'rub', 'bend', 'balance', 'flap', 'jog', 'shuffle', 'lean', 'rotate', 'spin', 'spread',
                'climb'),
    'Desc_VIP': ('slowly', 'carefully', 'fast', 'careful', 'slow', 'quickly', 'happy', 'angry', 'sad', 'happily',
                 'angrily', 'sadly'),
}


class MovementConvEncoder(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super().__init__()
        self.main = nn.Sequential(nn.Conv1d(input_size, hidden_size, 4, 2, 1), nn.Dropout(0.2), nn.LeakyReLU(0.2),
                                  nn.Conv1d(hidden_size, output_size, 4, 2, 1), nn.Dropout(0.2), nn.LeakyReLU(0.2))
        self.out_net = nn.Linear(output_size, output_size)

    def forward(self, x):
        return self.out_net(self.main(x.permute(0, 2, 1)).permute(0, 2, 1))


class _BiGRUCo(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, pos_size=None, word_size=None):
        super().__init__()
        if pos_size is not None:
            self.pos_emb = nn.Linear(pos_size, word_size)
        self.input_emb = nn.Linear(input_size, hidden_size)
        self.gru = nn.GRU(hidden_size, hidden_size, batch_first=True, bidirectional=True)
        self.output_net = nn.Sequential(nn.Linear(hidden_size * 2, hidden_size), nn.LayerNorm(hidden_size),
                                        nn.LeakyReLU(0.2), nn.Linear(hidden_size, output_size))
        self.hidden = nn.Parameter(torch.zeros(2, 1, hidden_size))

    def forward(self, x, lens, pos=None):
        if pos is not None:
            x = x + self.pos_emb(pos)
        emb = pack_padded_sequence(self.input_emb(x), lens.cpu(), batch_first=True, enforce_sorted=False)
        _, last = self.gru(emb, self.hidden.repeat(1, x.shape[0], 1))
        return self.output_net(torch.cat([last[0], last[1]], dim=-1))


class GuoEvaluator(nn.Module):
    unit_length = 4
    max_text_len = 20
    max_motion_length = 196

    def __init__(self, artifact_dir: str | None = None, device: str = "cpu"):
        super().__init__()
        if artifact_dir is None:
            from huggingface_hub import snapshot_download
            artifact_dir = snapshot_download(HF_REPO)
        self.movement_encoder = MovementConvEncoder(259, 512, 512)
        self.motion_encoder = _BiGRUCo(512, 1024, 512)
        self.text_encoder = _BiGRUCo(300, 512, 512, pos_size=15, word_size=300)
        from safetensors.torch import load_file
        self.load_state_dict(load_file(os.path.join(artifact_dir, "model.safetensors")), strict=True)
        self.mean = np.load(os.path.join(artifact_dir, "stats/mean.npy"))
        self.std = np.load(os.path.join(artifact_dir, "stats/std.npy"))
        g = os.path.join(artifact_dir, "glove")
        vec = np.load(f"{g}/our_vab_data.npy")
        words = pickle.load(open(f"{g}/our_vab_words.pkl", "rb"))
        idx = pickle.load(open(f"{g}/our_vab_idx.pkl", "rb"))
        self.word2vec = {w: vec[idx[w]] for w in words}
        self.eval().to(device)
        self.device = device

    # ---------------- text ----------------
    def _tok(self, item: str):
        word, pos = item.rsplit("/", 1)
        p = np.zeros(15, dtype=np.float32)
        if word in self.word2vec:
            wv = self.word2vec[word]
            vip = next((k for k, v in VIP.items() if word in v), None)
            p[POS.get(vip or pos, POS['OTHER'])] = 1
        else:
            wv = self.word2vec['unk']
            p[POS['OTHER']] = 1
        return wv, p

    @torch.no_grad()
    def encode_text(self, tagged: Sequence[str]) -> torch.Tensor:
        """tagged: HumanML3D-style 'word/POS word/POS ...' strings."""
        W, P, L = [], [], []
        for s in tagged:
            toks = s.split(" ")[: self.max_text_len]
            toks = ["sos/OTHER"] + toks + ["eos/OTHER"]
            n = len(toks)
            toks = toks + ["unk/OTHER"] * (self.max_text_len + 2 - n)
            wv, pv = zip(*[self._tok(t) for t in toks])
            W.append(np.stack(wv)); P.append(np.stack(pv)); L.append(n)
        W = torch.tensor(np.stack(W), dtype=torch.float32, device=self.device)
        P = torch.tensor(np.stack(P), dtype=torch.float32, device=self.device)
        return self.text_encoder(W, torch.tensor(L), P)

    # ---------------- motion ----------------
    @torch.no_grad()
    def encode_feats(self, feats: List[np.ndarray]) -> torch.Tensor:
        """feats: list of (T, 263) HumanML3D features at 20 fps (un-normalised)."""
        lens = [min(len(f), self.max_motion_length) // self.unit_length * self.unit_length for f in feats]
        T = max(lens)
        x = np.zeros((len(feats), T, 263), dtype=np.float32)
        for i, (f, l) in enumerate(zip(feats, lens)):
            x[i, :l] = (f[:l] - self.mean) / self.std
        x = torch.tensor(x, device=self.device)
        mov = self.movement_encoder(x[..., :-4])
        return self.motion_encoder(mov, torch.tensor(lens) // self.unit_length)

    @torch.no_grad()
    def encode_joints(self, joints: List[np.ndarray], fps: float = 30.0) -> torch.Tensor:
        """joints: list of (T, >=22, 3) Y-up world joints at `fps`; resampled to 20 fps."""
        from .guofeats import joints_to_guofeats
        from .motion import resample
        feats = [joints_to_guofeats(resample(j[:, :22], fps, 20.0)) for j in joints]
        return self.encode_feats(feats)


def euclid(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.cdist(a, b)


def r_precision(text_emb: torch.Tensor, motion_emb: torch.Tensor, batch: int = 32, top_k: int = 3, seed: int = 0):
    """Standard HumanML3D protocol: within shuffled batches of `batch` pairs, rank each motion's own text."""
    n = len(text_emb)
    g = np.random.default_rng(seed)
    order = g.permutation(n)
    hits = np.zeros(top_k)
    cnt = 0
    for i in range(0, n - batch + 1, batch):
        idx = order[i:i + batch]
        d = euclid(motion_emb[idx], text_emb[idx]).cpu().numpy()
        rank = (d < np.diag(d)[:, None]).sum(1)  # number of texts closer than the true one
        for k in range(top_k):
            hits[k] += (rank <= k).sum()
        cnt += len(idx)
    return hits / max(cnt, 1)
