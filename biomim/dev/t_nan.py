"""Locate the source of NaNs: data, encoding, forward or backward."""
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, 'F:/icu-ppg/biomim')
import bm  # noqa: E402

x, meta = bm.load_raw()
print('x finite', np.isfinite(x).all(), 'abs max', np.abs(x).max(), 'nan windows', (~np.isfinite(x).all((1, 2))).sum())
c = torch.load(bm.O / 'cache' / 'fb_lc_a1.0_b8_k8.pt')
enc = c['enc']
print('sigma', c['sigma'])
print('enc max', enc.max().item(), 'min', enc.min().item(), 'mean/bin', enc.float().mean().item())
print('per-channel events/window', enc.float().sum((0, 2)) / len(enc))
torch.manual_seed(0)
net = bm.SeqNet(32, 128).cuda()
opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
y = torch.from_numpy(meta.y.to_numpy()).float().cuda()
for it in range(150):
    j = torch.randint(0, len(enc), (256,))
    lg, h1, h2 = net(enc[j].cuda().float())
    loss = F.binary_cross_entropy_with_logits(lg, y[j.cuda()])
    opt.zero_grad()
    loss.backward()
    gn = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    opt.step()
    print(it, 'loss', loss.item(), 'gradnorm', gn.item(), 'rate', h1.mean().item(), h2.mean().item(), 'logit', lg.abs().max().item())
    if not np.isfinite(loss.item()) or not np.isfinite(gn.item()):
        for n, p in net.named_parameters():
            print(n, 'grad finite', torch.isfinite(p.grad).all().item(), 'param finite', torch.isfinite(p).all().item())
        break
