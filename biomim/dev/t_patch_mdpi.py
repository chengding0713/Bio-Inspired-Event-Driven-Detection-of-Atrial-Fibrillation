"""One-off patch of floats_mdpi.tex: wide tables carry their caption inside adjustwidth (MDPI template style);
Figure 1 goes on a float page; Table 2 in footnotesize."""
import re
from pathlib import Path

f = Path('F:/icu-ppg/biomim/paper_mdpi/floats_mdpi.tex')
t = f.read_text(encoding='utf-8')
# move caption into adjustwidth for every table that uses it
t = re.sub(r'(\\begin\{table\}\[H\]\n)(\\caption\{.*?\\label\{tab:\w+\}\}\n)(\\begin\{adjustwidth\}\{-\\extralength\}\{0cm\}\n)',
           r'\1\3\2', t, flags=re.S)
t = t.replace('\\begin{figure}[H]\n\\begin{adjustwidth}', '\\begin{figure}[p]\n\\begin{adjustwidth}', 1)
# Figure 1: caption also spans the full width
t = t.replace('\\includegraphics[width=\\linewidth]{figures/fig1_overview}\n\\end{adjustwidth}\n\\caption{',
              '\\includegraphics[width=\\linewidth]{figures/fig1_overview}\n\\caption{', 1)
t = t.replace('the network trained on the remaining sensor alone.\\label{fig:overview}}\n\\end{figure}}',
              'the network trained on the remaining sensor alone.\\label{fig:overview}}\n\\end{adjustwidth}\n\\end{figure}}', 1)
t = t.replace('\\centering\\small\n\\setlength{\\tabcolsep}{4pt}\n\\begin{tabular}{llllllll}',
              '\\centering\\footnotesize\n\\setlength{\\tabcolsep}{4pt}\n\\begin{tabular}{llllllll}', 1)
f.write_text(t, encoding='utf-8')
print(t.count('\\end{adjustwidth}\n\\caption'), 'captions still outside (expect 0)')
