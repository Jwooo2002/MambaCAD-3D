# MambaCAD-3D

CoroSpiral memory autoencoder for patient-level coronary artery disease detection on ASOCA. It reconstructs 64 × 32 × 32 vessel-aligned CCTA patches. The patient score averages the five largest patch scores, using `center-weighted SSE / (peripheral MSE + 1e-12)` with peripheral voxels at radius ≥ 3 mm.

Run from the repository root on Linux with Python 3.10, an NVIDIA GPU, the CUDA toolkit (`nvcc`) and a C++17 compiler. Set `ASOCA_ROOT` to the extracted directory containing `Normal/` and `Diseased/`. [ASOCA data](https://reshare.ukdataservice.ac.uk/855916/)

```bash
python3.10 -m venv .venv-prep
.venv-prep/bin/pip install -r requirements-preprocess.txt
.venv-prep/bin/python -m mambacad.prepare --raw "$ASOCA_ROOT"

python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m mambacad.train --fold 1 --seed 42
python -m mambacad.evaluate --checkpoint runs/asoca/corospiral/fold1_seed42/model.pt --output scores/fold1_seed42
```

Each fold trains on 15 normal subjects for 100 epochs and evaluates five held-out normal subjects and the same 20 diseased subjects. Mean AUROC was **0.8458** and mean AP was **0.9421** across four folds and seeds 42, 123 and 2024. The scoring rule was developed on this cohort. [Patient splits](protocol/asoca.json) · [Training settings](protocol/training.json) · [Fold and seed results](results/asoca.csv)
