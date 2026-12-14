"""Per-seed values needed to check statements in the text."""
import pandas as pd

pd.set_option('display.width', 250)
R = pd.read_csv('F:/icu-ppg/biomim/out/all_runs.csv')
R['tag'] = R.tag.fillna('')
m = R[(R.model.isin(['snn', 'twin'])) & (R.tag == '') & (R.bin == 8)]
c = ['name', 'auroc', 'val_auroc', 'sens', 'spec', 'in_events', 'spikes_l1', 'spikes_l2', 'spikes_l3', 'spikes_l4', 'energy_uJ']
print(m[m.mods != 'both'][c].round(4).to_string())
print(m[m.mods == 'both'][c].round(4).to_string())
