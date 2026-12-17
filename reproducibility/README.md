# The reference environment

The reference setup uses Python 3.14 and the packages in [uv.lock](uv.lock).
[UPSTREAM.lock](UPSTREAM.lock) selects the esm 3.5.1 and optional Foundry
source trees. [ARTIFACTS.lock](ARTIFACTS.lock) identifies the ESMFold2.1
checkpoint and shared CCD.

## Rebuilding it

```bash
# Run from the esmfold2-atomworks repository root.
git clone https://github.com/Biohub/esm ../esm
git -C ../esm checkout 0e49787c701f

# Test structures for the full suite. The Python code comes from the package.
git clone https://github.com/RosettaCommons/atomworks ../atomworks
git -C ../atomworks checkout d922a471381d

# Optional Foundry integration
git clone https://github.com/RosettaCommons/foundry ../foundry
git -C ../foundry checkout e9b7f0f763a7

uv sync --project reproducibility --locked
source reproducibility/env.sh
python -m esmfold2_atomworks.doctor
python -m pytest -q
```

`scripts/parity_gpu.sbatch` runs the GPU output-parity check in the same
environment.

## Why esm and foundry are source trees, and atomworks is not

esm 3.5.1 requires `biotite<2`, while AtomWorks 3.1 pins 2.0.0. rc-foundry
0.2.0 requires Python 3.12. To use both source trees on Python 3.14,
`env.sh` adds them to `PYTHONPATH` and `pyproject.toml` lists their runtime
dependencies alongside the adapter's.

## `DESIGN_ROOT` is discovered, never hardcoded

`env.sh` and the package's `paths.py` walk **up** from the repository until they
find a directory holding `esm/` and `atomworks/` checkouts. A fixed
`REPO_ROOT.parent` would be wrong from a nested checkout such as a git worktree.
Set `DESIGN_ROOT` explicitly when they live elsewhere, and `EF_VENV` to use an
existing environment instead of the one `uv sync` builds.

## Upstream checks

`python -m esmfold2_atomworks.doctor` compares source revisions and installed
package versions to `UPSTREAM.lock`. It reports drift without enforcing pins.

## Model artifacts

Feature parity needs only the CCD at `$EF_MODELS/ESMFold2/ccd.pkl`.
For GPU comparisons, place the configuration, index and six shards from
the locked revision in `$EF_MODELS/ESMFold2.1/`. The backbone is bundled.
The lock records reference files. Normal loading follows
[checkpoint selection](../docs/04_ENVIRONMENT.md#checkpoint-selection).

## GPU records

[Output parity](output_parity.json) covers ESMFold2.1 in the
[measured environment](../docs/02_PARITY.md#output-parity).
The optional [Foundry smoke test](training_smoke.json) uses ESMFold2-Experimental.

```bash
mkdir -p runs
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python scripts/measure_output_parity.py --json runs/output_parity.json
python scripts/smoke_training_step.py --structure tests/data/structures/1a8o.cif \
    --json runs/training_smoke.json
```
