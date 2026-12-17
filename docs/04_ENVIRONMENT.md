# 04 — Environment

## Installing

For a source checkout, [activate the reference environment](../reproducibility/README.md)
to put esm and optional Foundry on `PYTHONPATH`. Set `EF_VENV` to use an
existing environment. This keeps AtomWorks 3.1 and its required Biotite 2
available alongside esm 3.5.1, whose package metadata requires `biotite<2`.

For a package install, `pip install -e .` resolves compatible releases of
esm and AtomWorks. The optional `pip install -e ".[foundry]"` needs Python
3.12 because rc-foundry 0.2.0 provides `FabricTrainer` on that interpreter.
Foundry 1.0 removed the package that provides this interface.

## CPU checks

The [reference environment](../reproducibility/README.md) passed 429 CPU tests
with Python 3.14.11, torch 2.14.0, esm 3.5.1, AtomWorks 3.1.0, Biotite 2.0.0
and the pinned Foundry source tree. Additional CPU checks used Python 3.14.5,
torch 2.15.0 and AtomWorks 3.1.2.

Four structures (lysozyme, haemoglobin, a zinc site, selenomethionine) are in
`tests/data/structures`. What still comes from an AtomWorks checkout beside this
repository, and skips without one, is the corpus survey, the AF3-derived
`flavoprotein` and `unl` structures and AtomWorks' `1wym` MSA case. Other skips
are the Foundry tests without the `foundry` extra, the two Foundry repository
contracts beside an installed rc-foundry (they read `pyproject.toml` and
`models/` of a checkout, which would describe another Foundry than the one
imported), the Hydra config tests without `omegaconf`, and the checks of the
source-tree environment in an ordinary install.

## The ESMFold2 module

The wrapper loads `esm.models.esmfold2.model.EsmFold2Model` via
`from_pretrained`. `doctor` checks that the class is importable.

### Checkpoint selection

| Name | Local mirror under `$EF_MODELS` | Hub ID |
|---|---|---|
| omitted, `standard`, `v2_1` | `ESMFold2.1/` | `biohub/ESMFold2.1` |
| `v2_0` | `ESMFold2/` | `biohub/ESMFold2` |
| `fast` | `ESMFold2-Fast/` | `biohub/ESMFold2-Fast` |
| `experimental` | `ESMFold2-Experimental/` | `biohub/ESMFold2-Experimental` |

Use `--weights`, `AtomWorksESMFold2(weights=...)` or the engine's `ckpt_path`.
An explicit local path takes precedence over a short name. Each short name
uses its own mirror when it contains `config.json` and otherwise resolves
to its Hub ID. A directory containing only `ccd.pkl` supplies just the CCD.

The shared CCD comes from `$EF_MODELS/ESMFold2/ccd.pkl` or the original
`biohub/ESMFold2` repository. Set `ESMCFOLD_CCD_PATH` before importing esm
to pin a local file. The reference environment does this when a mirror is
available. esm caches the dictionary once per process. `doctor` reports its
source, and each prediction records it in `esmfold2.ccd` when known.

### Checkpoint layouts

ESMFold2.1 bundles ESMC in six weight shards. The checkpoint configuration
specifies 20 recycle loops. The [artifact lock](../reproducibility/ARTIFACTS.lock)
records the configuration, index, shards and shared CCD by revision and digest.

For checkpoints with a separate backbone, `paths.resolve_esmc` resolves
`config.esmc_id` by identity. It prefers a known local mirror for a Hub ID,
keeps other Hub IDs and existing directories intact, and accepts a stale
absolute path only if its basename identifies a unique known mirror.
`provenance()["esmfold2.esmc"]` records the selected source.

`load_esmc=False` skips a separate backbone and requires caller-supplied
`lm_hidden_states` for folding. Bundled checkpoints always load their backbone.

## Upstream revision lock

`doctor` compares source commits and installed package versions against
[UPSTREAM.lock](../reproducibility/UPSTREAM.lock). Differences are reported
without blocking execution.

## Checks

```bash
esmfold2-atomworks doctor    # where the upstreams come from, imports, weights, parity
pytest -q                    # the same, as assertions
```

`pytest` is in the `dev` dependency group, which `uv sync` installs along with
the package; `pip install -e .` does not, so on that path add it yourself.

`doctor` fails only on a missing import or a failed parity check. The esm and
foundry source trees belong to the reference environment; an installed package is
compared with `UPSTREAM.lock` by version instead. The parity check reads this
repository's own `2hhb` (`tests/data/structures`), else AtomWorks' test data
(`atomworks/tests/data/io`) beside it; with neither, a wheel for instance, it is
not run, and `doctor` says so beside its verdict rather than reporting a plain
pass.

CI (`.github/workflows/ci.yml`) runs: ruff; the `offline`-marked tests; a wheel
build whose packaged configs must compose, with a check that the declared
dependencies resolve; and a well-formedness check on `UPSTREAM.lock`. The core
suite, feature parity included, needs esm, atomworks, torch and a CCD
download — only the Foundry contract tests also need `foundry` — and is run
locally; its results are recorded in [02_PARITY.md](02_PARITY.md).

Everything in the core — the adapter, the pipeline, feature parity,
`doctor` — runs on **CPU in well under a minute** and needs no weights. That is
a deliberate property, not a coincidence: see [02_PARITY.md](02_PARITY.md).

## Gotchas worth knowing

- **Importing `atomworks` monkey-patches biotite globally**, for every consumer
  in the process.
- **`processed_entity_canonical_sequence` is meaningful for polymers only.**
  Read it only for polymers; this repo does.
- **Optional accelerators compile from source.** `flash-attn` and
  `transformer-engine` are not dependencies; ESMFold2 runs without them via
  torch SDPA. For source builds, set the parallelism to fit available memory
  (for example, `MAX_JOBS=8`).

## GPU

All 13 GPU tests passed on one NVIDIA RTX PRO 6000 Blackwell Max-Q with
torch 2.14.0 and CUDA 13.2. The [output comparison](02_PARITY.md#output-parity)
used ESMFold2.1. The [Foundry smoke test](../reproducibility/training_smoke.json)
used ESMFold2-Experimental.

Folding supports `--device cpu`, though a GPU is recommended. The GPU tests,
`scripts/measure_output_parity.py` and `scripts/smoke_training_step.py` require
CUDA. `scripts/parity_gpu.sbatch` runs the GPU tests in the reference
environment. Set the partition and resource flags for your Slurm cluster.

## Environment variables

| variable | meaning | default |
|---|---|---|
| `DESIGN_ROOT` | directory holding the `esm/` and `atomworks/` checkouts (reference environment; the atomworks one supplies the tests' AtomWorks structures) | discovered by walking up from the repository |
| `EF_MODELS` | directory of local weight mirrors (`ESMFold2/`, `ESMFold2.1/`, `ESMFold2-Fast/`, `ESMFold2-Experimental/`, `ESMC-6B/`) | `$DESIGN_ROOT/biohub` |
| `EF_CHECKPOINTS`, `EF_RUNS` | checkpoint and run output directories | `$DESIGN_ROOT/checkpoints`, `<repo>/runs` |
| `ESMCFOLD_CCD_PATH` | the CCD pickle esm loads; read once at import | `$EF_MODELS/ESMFold2/ccd.pkl` when present, via `reproducibility/env.sh` |
| `EF_VENV` | environment `reproducibility/env.sh` activates | `reproducibility/.venv` |
| `CUBLAS_WORKSPACE_CONFIG` | `:4096:8` for the deterministic output-parity tests; read when CUDA starts | unset |
| `EF_ALLOW_DOWNLOAD`, `EF_EXPERIMENTAL_WEIGHTS` | tests only: allow Hub downloads in the GPU tests; the experimental checkpoint for the gradient test | unset |
