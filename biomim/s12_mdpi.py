"""Copy the manuscript body into the MDPI version (biomim/paper_mdpi) and adapt it to MDPI style.

Generated inputs (numbers.tex, tab_*.tex), refs.bib and figures are copied unchanged; the body files are merged
(robustness paragraphs inlined) and their section headings converted to MDPI title case.
usage: python -I biomim/s12_mdpi.py
"""
import re
import shutil
from pathlib import Path

SRC = Path('F:/icu-ppg/biomim/paper')
DST = Path('F:/icu-ppg/biomim/paper_mdpi')

TITLES = {
    'Data source and rhythm labels': 'Data Source and Rhythm Labels',
    'Cohort and window extraction': 'Cohort and Window Extraction',
    'ON/OFF event encoding': 'ON/OFF Event Encoding',
    'Spiking network with delay-line synapses': 'Spiking Network with Delay-Line Synapses',
    'Fusion of ECG and PPG with modality dropout': 'Fusion of ECG and PPG with Modality Dropout',
    'Cochlea-inspired front ends and other ablations': 'Cochlea-Inspired Front Ends and Other Ablations',
    'Sensor corruption at test time': 'Sensor Corruption at Test Time',
    'Energy model': 'Energy Model',
    'Statistical analysis': 'Statistical Analysis',
    'Event encoding': 'Event Encoding',
    'Detection of atrial fibrillation': 'Detection of Atrial Fibrillation',
    'Does a cochlea-like filterbank help?': 'Does a Cochlea-Like Filterbank Help?',
    'Sensitivity analyses and ablations': 'Sensitivity Analyses and Ablations',
    'Corruption or loss of one sensor': 'Corruption or Loss of One Sensor',
    'Principal findings': 'Principal Findings',
    'Which biological principles mattered': 'Which Biological Principles Mattered',
    'Fusion of the two sensors': 'Fusion of the Two Sensors',
    'Energy and implementation': 'Energy and Implementation',
    'Relation to previous work': 'Relation to Previous Work',
    'Future work': 'Future Work',
}


def body(name):
    t = (SRC / name).read_text(encoding='utf-8-sig')
    # inline the robustness paragraphs (kept as separate files in the source version)
    for inc in ('results_robust', 'disc_robust'):
        t = t.replace(f'\\input{{{inc}.tex}}', (SRC / f'{inc}.tex').read_text(encoding='utf-8-sig').strip())
    for a, b in TITLES.items():
        t = t.replace(f'\\subsection{{{a}}}', f'\\subsection{{{b}}}')
    left = re.findall(r'\\subsection\{([^}]*)\}', t)
    bad = [s for s in left if s not in TITLES.values() and s not in ('Cohort', 'Pre-processing', 'Training', 'Comparators', 'Energy', 'Limitations')]
    assert not bad, bad
    return t


DST.mkdir(exist_ok=True)
(DST / 'figures').mkdir(exist_ok=True)
for f in ['numbers.tex', *[p.name for p in SRC.glob('tab_*.tex')]]:
    shutil.copy2(SRC / f, DST / f)
# mdpi.bst prefixes conference names with "Proceedings of the": drop it from the booktitles
bib = (SRC / 'refs.bib').read_text(encoding='utf-8-sig')
bib = re.sub(r'booktitle=\{Proceedings of the ', 'booktitle={', bib)
(DST / 'refs.bib').write_text(bib, encoding='utf-8')
for f in (SRC / 'figures').glob('*.pdf'):
    shutil.copy2(f, DST / 'figures' / f.name)
(DST / 'sec_intro.tex').write_text(body('intro.tex'), encoding='utf-8')
(DST / 'sec_methods.tex').write_text(body('methods.tex').replace('\\subsection{Pre-processing}', '\\subsection{Pre-Processing}'), encoding='utf-8')
(DST / 'sec_results.tex').write_text(body('results.tex'), encoding='utf-8')
(DST / 'sec_discussion.tex').write_text(body('discussion.tex'), encoding='utf-8')
print('copied to', DST)
