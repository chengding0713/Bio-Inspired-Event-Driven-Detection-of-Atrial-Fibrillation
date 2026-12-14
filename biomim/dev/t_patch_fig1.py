"""One-off layout patch (third pass) for s11_fig1.py."""
from pathlib import Path

f = Path('F:/icu-ppg/biomim/s11_fig1.py')
t = f.read_text(encoding='utf-8-sig')
P = [
    ("a1b = inset(ax, [0.15, 0.215, 0.31, 0.09])", "a1b = inset(ax, [0.05, 0.205, 0.41, 0.09])"),
    ("a1b.set_xlim(ts[0] + (ts[-1] - ts[0]) * 0.10 / 0.41, ts[-1])", "a1b.set_xlim(ts[0], ts[-1])"),
    ("ax.text(0.14, 0.26, 'spikes', fontsize=5.5, color=INK, va='center', ha='right')",
     "ax.text(0.05, 0.33, 'afferent spikes', fontsize=5.5, color=INK, va='center', ha='left')"),
    ("'A neuron fires when\\na delayed spike meets a later one:\\nit is tuned to one interval'",
     "'A neuron fires when a\\ndelayed spike meets a later\\none: it is tuned to an interval'"),
]
for a, b in P:
    if a not in t:
        print('MISSING:', a[:70])
    t = t.replace(a, b)
f.write_text(t, encoding='utf-8')
print('ok')
