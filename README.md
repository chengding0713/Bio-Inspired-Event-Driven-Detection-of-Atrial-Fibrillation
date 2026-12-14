# Bio-inspired event-driven AF detection — code

Code for the manuscript *Bio-Inspired Event-Driven Detection of Atrial Fibrillation: ON/OFF Encoding and a
Delay-Line Spiking Neural Network for Synchronous ECG and Photoplethysmography* (Biomimetics, MDPI).

No data are included. MIMIC-III v1.4 and the MIMIC-III Waveform Database Matched Subset v1.0 must be obtained
from PhysioNet under their data use agreement.

## Layout

```
biomim/            the study (this is what you normally run)
  bm.py            shared code: data loading, pre-processing, level-crossing encoder, gammatone front ends,
                   spiking network (SpikingTCN / LIFConv), non-spiking twin, recurrent variant, 1-D ResNet,
                   energy model, metrics, patient-level bootstrap
  s00 ... s12      pipeline scripts, in run order (see below)
  q_pilot*.ps1     launchers used for the pilot runs
  dev/             one-off diagnostics and patch scripts kept for the record (not needed to reproduce)
upstream/          pieces of the parent project that the study depends on
  tools/           header index of the waveform zips, PPG+ECG subset selection and extraction
  scripts/materialize_chartevents.py   CHARTEVENTS.csv.gz -> parquet
  src/             waveform_index.py (segment index), rhythm.py (charted-rhythm categories), config, clinical DB
  config/          config.yaml (paths), labels.yaml (rhythm item ids and categories)
requirements.txt
```

## Paths

Scripts use absolute paths of the original machine:
`F:/icu-ppg` (project root; `biomim/` lives in it, the upstream `src/`, `scripts/`, `config/` are at its top level),
`G:/mimic3wdb-matched` (waveform zips, extracted PPG+ECG subset, `tools/`),
`G:/mimic-iii-clinical-database-1.4` (clinical tables).
Edit `upstream/config/config.yaml` and the `D`/`O` paths at the top of `biomim/bm.py` (and the `sys.path` lines of
the scripts) to match your machine.

## Run order

Upstream (once):
1. `tools/scan_index.py` — read every `.hea` header inside the waveform zips into `tools/index/*.json`.
2. `tools/build_manifest.py`, `tools/extract.py` — select records with PLETH and an ECG lead and extract them.
3. `src/data/waveform_index.py` — one row per segment -> `data/derived/waveform_index.parquet`.
4. `scripts/materialize_chartevents.py` — CHARTEVENTS -> `data/derived/CHARTEVENTS.parquet`.

Study (`biomim/`, run with `python -I`):

| Script | Does |
|---|---|
| `s00_explore.py` | charted rhythm entries (items 212 / 220048) -> `_rhythm_raw.parquet` |
| `s01_cohort.py` | stable AF / sinus-rhythm entries covered by II+PLETH; cohort and patient split |
| `s02_extract.py` | one quality-checked synchronous 30-s window per entry (resumable, `--workers`) |
| `s03_prep.py` | assemble + pre-process windows -> `data/dataset.npz`; beat-interval features |
| `s04_demog.py` | cohort table |
| `s05_train.py` | train/evaluate one configuration (`--model snn|twin|cnn`, `--front`, `--mods`, `--alpha`, ...); `--robust_only` runs the sensor-corruption tests |
| `s06_classical.py` | beat-interval features + gradient boosting |
| `s07_queue.py` | all final experiments: `--set main,front,sweep` (GPU + single-thread CPU workers) |
| `s07b_robust.py` | corruption tests for finished runs |
| `s08_results.py` | aggregate runs -> result tables (CSV) |
| `s09_figures.py`, `s11_fig1.py` | manuscript figures (Figure 1 overview, Figures 2-6) |
| `s10_tables.py` | LaTeX table bodies and number macros (`numbers.tex`, `tab_*.tex`) from the result files |
| `s12_mdpi.py` | copy the manuscript into the MDPI template version |

Main configuration of the paper: `--model snn --front raw_lc --alpha 0.25 --bin 8` (4-layer SpikingTCN,
widths 64-64-128-128, K = 5 delays, 16 epochs, seeds 0-2).

## Notes

- The level-crossing encoding of all 52,861 windows is cached in `out/cache/` on first use (about 1 min on a GPU).
- Small spiking networks train faster as several single-thread CPU processes than as concurrent GPU jobs;
  more than about four concurrent CUDA processes exhausted 24 GB of GPU memory.
- `dev/t_patch_*.py` are one-off text patches applied to `s11_fig1.py` and the MDPI float file; they are already
  reflected in those files and must not be run again.
