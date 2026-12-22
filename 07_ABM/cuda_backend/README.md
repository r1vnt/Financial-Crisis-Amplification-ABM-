# CUDA ABM backend

This package remains separate from the pandas CPU reference model in
`07_ABM/05_build_balance_sheet.py`. The recovery mechanisms are implemented in
both backends and the pandas path remains the accounting reference.

## Environment

The local environment is `.venv-cuda314` (Python 3.14, PyTorch CUDA 13.0). To
recreate it, install `requirements-cuda.txt` in a dedicated virtual environment.

## Commands

```powershell
.\.venv-cuda314\Scripts\python.exe main.py cuda-evolution
.\.venv-cuda314\Scripts\python.exe main.py cuda-identification
.\.venv-cuda314\Scripts\python.exe -m pytest -q 07_ABM\cuda_backend\tests
```

The compiled recovery state includes crisis-entry memory, a growing fundamental
price, stabilising inventory and capacity replenishment. The eight normalised
CMA-ES parameters are crisis-entry scale, stressed drift, mean reversion,
recovery strength, fundamental growth, stabilising participation, capacity
recovery and ordinary-agent re-entry. Smoke and pilot CMA-ES runs persist state
after every generation and calculate seven recovery moments directly on-device.
Ten-tick core-state parity is held below `1e-6`; leverage uses a separate
absolute tolerance because near-zero equity amplifies sub-micro state errors.

After a machine/GPU restart, continue the post-pilot evaluations with:

```powershell
.\.venv-cuda314\Scripts\python.exe -m 07_ABM.cuda_backend.cli evaluate `
  --seed-start 201 --seed-count 32 --evaluation-name reevaluation_additional_seeds
.\.venv-cuda314\Scripts\python.exe -m 07_ABM.cuda_backend.cli evaluate `
  --seed-start 1001 --seed-count 64 --evaluation-name validation_untouched_seeds
.\.venv-cuda314\Scripts\python.exe -m 07_ABM.cuda_backend.cli evaluate `
  --compiled 01_data/funding_stress_index_inputs/cuda_compiled/recovery_unseen_2001-03-02_10t.pt `
  --cpu-reference 01_data/funding_stress_index_inputs/recovery_unseen_cpu_2001_03_02/48_abm_system_state_history.csv `
  --seed-start 2001 --seed-count 64 --evaluation-name validation_unseen_2001_03_02
```
