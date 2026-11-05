# Executable plan: raw-coordinate CLUEstering baseline with physics metrics

Back to [reset](HGCAL_RESEARCH_RESET.md). Goal = Gate 2: a reproducible, established CLUE baseline on real data, or a documented blocker. This reuses Max's CaloEmbed pipeline (permission pending) rather than our NumPy CLUE. Nothing below has been run on real data yet; the only verified step is that CLUEstering 2.14.0 installs and runs on CPU in our environment.

## 0. Preconditions (blockers until answered)
- [ ] Permission from Max to run CaloEmbed and read one d5 directory (or a copied subset) — see [SUPERVISOR_QUESTIONS.md](SUPERVISOR_QUESTIONS.md) Q1–Q3.
- [ ] Which filesystem: `/vols/cms/mm1221/...` (HEP cluster) vs copy to RCS `$HOME/HGCAL/data/`.
- [ ] Agreement that the reference column is "HLT CLUE3D tracksters as dumped" (`hltTiclTrackstersCLUE3DHigh`).

## 1. Environment (RCS, CPU; ~20 min)
```bash
cd ~/HGCAL
git clone https://github.com/mmarriot/CaloEmbed.git && cd CaloEmbed && git checkout e4eeb293a71e35a403884183c32b0d2e194581d4
module load Python/3.11                      # or the module that gives python ≥3.10
python -m venv ~/HGCAL/caloembed_venv && source ~/HGCAL/caloembed_venv/bin/activate
pip install -e . h5py pandas pyarrow uproot awkward matplotlib pyyaml
pip install "CLUEstering==2.11.0" || pip install CLUEstering   # 2.14.0 changes clusterer() to 4 args; if only 2.14 installs, patch caloembed/clustering/clue.py:112 to drop ppbin
python -c "import CLUEstering as c, caloembed; print(c.backends)"
cd tests && python -m pytest -q ../tests ../training/tests   # 43 + 71 tests; integration tests need a real d5 file
```
ROOT is only needed for `preprocess_root.py` (PyROOT); skip if we receive HDF5 directly. `patatune` is only needed for re-tuning.

## 2. Data (one directory, ~100 files is enough for the first pass)
```bash
mkdir -p ~/HGCAL/data/d5_100k_mix_sep && rsync -av <source>/d5/100k_mix_sep/hdf5/ ~/HGCAL/data/d5_100k_mix_sep/   # only with permission
python - <<'PY'   # data contract checks (HGCAL_DATA_PROVENANCE.md §4)
import h5py, glob, numpy as np
for f in sorted(glob.glob('~/HGCAL/data/d5_100k_mix_sep/*.h5'.replace('~',__import__('os').path.expanduser('~'))))[:5]:
    with h5py.File(f) as h:
        off=h['lc/offsets'][:]; assert (np.diff(off)>0).all(); x=h['lc/x'][:]; assert np.isfinite(x).all(); e=h['lc/energy'][:]; assert (e>0).all()
        a=h['truth/argmax_cp_idx'][:]; ncp=h['event/n_cp'][:]; print(f.split('/')[-1], 'events',len(off)-1,'lc',len(x),'n_cp',set(ncp.tolist()),'noise',int(h['event/n_noise_lc'][:].sum()))
PY
```
Record file sha256s in a split manifest (our `hgcal_lab/data/manifest.py::build_split_manifest` works on any file list) and freeze train/val/test **before** anything else.

## 3. Run the baseline exactly as Max did (no re-tuning first)
```bash
cp configs/raw.yaml configs/raw_rcs.yaml && sed -i 's#/vols/cms/mm1221/cms/Data/d5/100k_mix_sep/hdf5/#'$HOME'/HGCAL/data/d5_100k_mix_sep/#' configs/raw_rcs.yaml
caloembed-run --config configs/raw_rcs.yaml --output ~/HGCAL/results/raw_d5_rcs --max-events 2000   # CPU openmp; ~7 ms/event in Max's run
cat ~/HGCAL/results/raw_d5_rcs/summary.json                         # expect purity≈0.95, eff≈0.95, ratio≈2.2 on d5 if the data are the same
```
Match target: Max's `results/dataframes/d5/cluestering/summary.json` (purity 0.9469, efficiency 0.9520, ratio 2.1734 on 99,700 events). Agreement within bootstrap error on the same files = reproduced; disagreement = investigate CLUEstering version/metric before anything else.

## 4. CLUE3D reference on the same events (needs the ROOT files, PyROOT or uproot)
```bash
caloembed-clue3d --data <root_dir> --output ~/HGCAL/results/clue3d_d5_rcs --max-events 2000
```
If ROOT files are not available, use Max's committed `results/dataframes/d5/clue3d/summary.json` and state that it was not re-run by us.

## 5. Outputs
- `summary.json`, `objects.parquet`, `efficiency.parquet`, `events.parquet` per run; `caloembed-plot --config configs/plots_baselines.yaml` for the standard figure.
- Stratified tables (not in CaloEmbed): a short script over the parquet files grouping by `|pdgid|`, `n_truth_cp`, CEE/CHE; this is our addition and goes into our repo with tests.
- Event displays: `caloembed-plot-3d` (`scripts/plot_3d_events.py`) for one isolated, one overlapping, one hadronic event; keep event ids.
- Provenance block: data path + hashes, CLUEstering version/backend, `configs/raw_rcs.yaml`, CaloEmbed commit, our script commit.

## 6. What is explicitly NOT this baseline
Our NumPy `hgcal_lab/readout/clue.py` (different implementation, no outlier/follower semantics guarantee); CLUE3D re-run in CMSSW (we have no release/config); anything on `closeby_layer_clusters` (no fractions, provenance unverified). A pipeline check of CLUEstering on the JSONL sample may be run on a laptop/VM for code testing only and must be labelled "pipeline check".

## 7. Potential blockers and fallbacks
| blocker | fallback |
|---|---|
| No permission / no data | request list in [HGCAL_DATA_PROVENANCE.md §5](HGCAL_DATA_PROVENANCE.md); meanwhile implement + test the stratified scorer on synthetic fixtures (labelled) |
| CLUEstering API mismatch | pin 2.11.0, or one-line patch in a *copy* of `clue.py`; record the version in summary.json |
| No PyROOT on RCS | ask for HDF5 directly; `uproot` can read the trees for the CLUE3D reference |
| RCS cannot see `/vols` | copy a licensed subset; otherwise run on the HEP cluster under Max's guidance |
| Results differ from Max's | compare file lists (his `splits.json`), CLUEstering version, metric choice (`weighted_chebyshev [1,1,0.1]`), `min_lc` |
