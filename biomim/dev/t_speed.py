"""Timing of one training step of the spiking TCN: device / batch size."""
import sys
import time

import torch

sys.path.insert(0, 'F:/icu-ppg/biomim')
import bm  # noqa: E402

dev = sys.argv[1]
torch.set_num_threads(int(sys.argv[2]) if len(sys.argv) > 2 else 1)
for bs in (256, 512):
    x = torch.poisson(torch.full((bs, 4, 468), 0.5)).to(dev)
    net = bm.SpikingTCN(4).to(dev)
    net.calibrate(x)
    opt = torch.optim.Adam(net.parameters())
    for i in range(8):
        if i == 2:
            if dev == 'cuda':
                torch.cuda.synchronize()
            t0 = time.time()
        lg, acts = net(x)
        loss = lg.pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    if dev == 'cuda':
        torch.cuda.synchronize()
    print(dev, 'bs', bs, f'{(time.time() - t0) / 6:.3f}s/step', flush=True)
