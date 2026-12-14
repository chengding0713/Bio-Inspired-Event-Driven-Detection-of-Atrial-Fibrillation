"""Smoke test of front-end and models on synthetic signals (speed + shapes)."""
import sys
import time

import numpy as np
import torch

sys.path.insert(0, 'F:/icu-ppg/biomim')
import bm  # noqa: E402

rng = np.random.default_rng(0)
t = np.arange(bm.N) / bm.FS
n = 512
hr = rng.uniform(0.8, 2.0, (n, 1))
ecg = np.sin(2 * np.pi * hr * t) ** 31
ppg = np.sin(2 * np.pi * hr * t) + 0.3 * np.sin(4 * np.pi * hr * t)
x = bm.preprocess(np.stack([ecg, ppg], 1).astype(np.float32) + 0.01 * rng.standard_normal((n, 2, bm.N)).astype(np.float32))
for front in ('fb_lc', 'lin_lc', 'raw_lc', 'fb_rate'):
    fe = bm.FrontEnd(front, ('ecg', 'ppg'), 8, 0.5, 8).fit(x)
    t0 = time.time()
    e = fe.encode(x)
    print(front, tuple(e.shape), e.dtype, 'events/window', float(e.float().sum() / n), f'{time.time() - t0:.1f}s',
          'kernel', {m: tuple(k.shape) for m, k in fe.kern.items()})
fe = bm.FrontEnd('fb_lc').fit(x)
e = fe.encode(x).cuda()
for sp in (True, False):
    net = bm.SeqNet(e.shape[1], 128, spiking=sp).cuda()
    opt = torch.optim.Adam(net.parameters())
    t0 = time.time()
    for _ in range(5):
        lg, h1, h2 = net(e[:256].float(), return_act=True)
        loss = lg.pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    torch.cuda.synchronize()
    print('spiking', sp, 'params', bm.n_params(net), f'{(time.time() - t0) / 5:.2f}s/step', 'rate', h1.abs().mean().item())
net = bm.CNN(2).cuda()
print('cnn params', bm.n_params(net), 'macs', bm.cnn_macs(net, 2))
