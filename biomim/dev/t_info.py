"""Diagnostic: how much AF information survives the event encoding?  Small CNN on the binned events."""
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

sys.path.insert(0, 'F:/icu-ppg/biomim')
import bm  # noqa: E402

meta = pd.read_parquet(bm.D / 'dataset_meta.parquet')
y = meta.y.to_numpy()
ix = {s: np.flatnonzero(meta.split.to_numpy() == s) for s in ('train', 'val', 'test')}
yt = torch.from_numpy(y).float().cuda()
for cache in sys.argv[1:]:
    enc = torch.load(bm.O / 'cache' / cache)['enc'].cuda()
    torch.manual_seed(0)
    c = enc.shape[1]
    net = nn.Sequential(
        nn.Conv1d(c, 64, 5, padding=2), nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2),
        nn.Conv1d(64, 64, 5, padding=2), nn.BatchNorm1d(64), nn.ReLU(), nn.MaxPool1d(2),
        nn.Conv1d(64, 128, 5, padding=2), nn.BatchNorm1d(128), nn.ReLU(), nn.MaxPool1d(2),
        nn.Conv1d(128, 128, 5, padding=2), nn.BatchNorm1d(128), nn.ReLU(), nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(128, 1)).cuda()
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
    ep_n = 12
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=ep_n * (len(ix['train']) // 256))
    tr = torch.from_numpy(ix['train'])

    def pred(idx):
        net.eval()
        with torch.no_grad():
            return torch.cat([net(enc[idx[i:i + 2048]].float()).squeeze(-1) for i in range(0, len(idx), 2048)]).cpu().numpy()

    best = (0, 0)
    for ep in range(ep_n):
        net.train()
        perm = tr[torch.randperm(len(tr))]
        for i in range(0, len(perm) - 255, 256):
            j = perm[i:i + 256].cuda()
            loss = F.binary_cross_entropy_with_logits(net(enc[j].float()).squeeze(-1), yt[j])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        v = roc_auc_score(y[ix['val']], pred(ix['val']))
        if v > best[0]:
            best = (v, roc_auc_score(y[ix['test']], pred(ix['test'])))
    print(cache, 'best val %.4f  test %.4f' % best, flush=True)
