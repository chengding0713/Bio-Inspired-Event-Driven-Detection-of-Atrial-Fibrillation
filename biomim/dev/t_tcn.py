"""Debug: firing rates and gradient norms of the spiking TCN during the first training steps."""
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, 'F:/icu-ppg/biomim')
import bm  # noqa: E402

meta = pd.read_parquet(bm.D / 'dataset_meta.parquet')
y = torch.from_numpy(meta.y.to_numpy()).float().cuda()
tr = np.flatnonzero(meta.split.to_numpy() == 'train')
enc = torch.load(bm.O / 'cache' / 'raw_lc_a0.25_b8_k8.pt')['enc'].cuda()
print('input per-line mean count/step', enc[:2000].float().mean((0, 2)), 'max', enc.max().item())
torch.manual_seed(0)
net = bm.SpikingTCN(4).cuda()
print('w std before', [l.conv.weight.std().item() for l in net.layers])
net.calibrate(enc[tr[:512]].float())
print('w std after ', [l.conv.weight.std().item() for l in net.layers])
lr = float(sys.argv[1]) if len(sys.argv) > 1 else 2e-3
opt = torch.optim.AdamW(net.parameters(), lr=lr)
for it in range(120):
    j = torch.from_numpy(np.random.choice(tr, 256)).cuda()
    lg, acts = net(enc[j].float())
    loss = F.binary_cross_entropy_with_logits(lg, y[j])
    opt.zero_grad()
    loss.backward()
    gn = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    opt.step()
    if it % 10 == 0 or it < 5:
        print(it, 'loss %.4f' % loss.item(), 'gn %.3g' % gn.item(), 'rates', ['%.4f' % h.mean().item() for h in acts],
              'bias', ['%.3f' % l.conv.bias.mean().item() for l in net.layers], 'logit %.2f' % lg.abs().mean().item())
