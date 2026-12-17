# esmfold2-atomworks

**ESMFold2 on AtomWorks structures, with native ESMFold2 feature semantics
preserved exactly.**

The adapter feeds AtomWorks structures to the native ESMFold2 model and
returns predictions as AtomWorks structures. **ESMFold2.1 is the default.**
Foundry provides optional training and checkpointing.

```
AtomWorks AtomArray ──adapter──> ESMFold2 (unmodified) ──adapter──> AtomWorks AtomArray
                         │
                         └── feature parity, exact, on CPU, no weights
```

## Status

| part | state |
|---|---|
| **AtomWorks ↔ ESMFold2** — adapter and its reverse, AtomWorks pipeline, supervision labels | done; feature parity exact on 5 fixtures |
| **Inference** — model wrapper, engine and CLI | ESMFold2.1 by default, with checkpoint provenance per fold |
| **Foundry** (optional) | [Trainer and Hydra configs](docs/06_FOUNDRY_INTEGRATION.md) with a [caller-supplied objective](docs/05_ROADMAP.md) |

[CPU parity checks](docs/02_PARITY.md) compare all 29 feature tensors against
independently frozen inputs. [ESMFold2.1 GPU outputs](docs/02_PARITY.md#output-parity)
matched exactly in all seven deterministic comparisons on an RTX PRO 6000.

## Quickstart

```bash
pip install -e .                 # esm and atomworks resolve like any dependency
pip install -e ".[foundry]"      # optional: training through Foundry (Python 3.12)

esmfold2-atomworks doctor        # imports, weights; parity given a clone or AtomWorks' test data

esmfold2-atomworks parity structures/*.cif        # survey a corpus
esmfold2-atomworks fold input.cif --out-dir runs/ # intended for a GPU
```

Use `--weights v2_0` or `AtomWorksESMFold2(weights="v2_0")` for the original
checkpoint. See [checkpoint selection](docs/04_ENVIRONMENT.md#checkpoint-selection)
for local mirrors and other variants.

The engine checks all output names before folding. Existing CIF or JSON
files are preserved and a name collision raises `FileExistsError`.

```python
from esmfold2_atomworks.data.loading import parse_structure
from esmfold2_atomworks.model.esmfold2 import AtomWorksESMFold2

atoms, chain_info = parse_structure("2hhb.cif.gz")
model = AtomWorksESMFold2()
structure, result = model.fold_atom_array(atoms, chain_info=chain_info)
```

## What it refuses to do

The adapter fails loudly on the cases that otherwise produce a confident
prediction of the wrong molecule:

- a ligand labelled `LIG`/`UNL`/`UNK`/`UNX` is **refused**, because those are real
  CCD codes *and* what a model writes on anything it was handed as SMILES;
- a declared `expected_formula` that disagrees with the heavy atoms present is an
  **error**;
- a sequence is taken from the full entity record, not from the residues that
  happen to be modelled, so unresolved loops are not silently deleted;
- a non-standard residue is declared by CCD code, not folded as its parent;
- a chain kind, sequence override, MSA or ligand declaration that does not bind
  to exactly the chain it names — a typo, the wrong kind of chain, an alignment
  built for another sequence — is an **error**, not a no-op;
- a chain that holds more than one molecule — a protein, its ligands and its
  waters under one author chain id, or the copies of a built assembly under one
  `chain_id` — is an **error**, whether its annotations say so or a declared kind
  is contradicted by the CCD;
- a fold with no ESMC backbone attached and no LM hidden states supplied is
  **refused**: the native model would fold anyway, without the LM prior the
  checkpoint was trained with;
- a chain that cannot be expressed, a covalent bond that cannot be placed, a
  chain kind that would have to be guessed, or a modification whose position is
  unknown each **raises** by default — accepted only by name, on every path,
  and recorded per output when accepted.

Each of these has a decision ID in [docs/00_SCOPE.md](docs/00_SCOPE.md) and a
test; the strictness policy is laid out in
[docs/01](docs/01_ADAPTER.md#strictness-no-silent-semantic-degradation).

## Layout

```
src/esmfold2_atomworks/
  data/                 the adapter, the reverse adapter, the AtomWorks pipeline, labels
  model/                AtomWorksESMFold2 — holds the native module
  inference/            engine: one resident model, many structures
  parity/               feature and output comparison
  metrics.py  paths.py  doctor.py  cli.py
  training/             optional Foundry integration: FabricTrainer subclass
configs/                optional Foundry integration: Hydra configs
tests/                  parity and adapter tests; CPU-only by default
docs/                   the design record — read docs/README.md first
```

Nothing outside `training/` and `configs/` imports Foundry, and
`tests/test_core_boundary.py` holds it to that. The optional integration is
described in [docs/06](docs/06_FOUNDRY_INTEGRATION.md).

## Environments

For source checkouts, [activate the reference environment](reproducibility/README.md)
with `source reproducibility/env.sh`. It adds esm and optional Foundry to
`PYTHONPATH` and supports an existing environment via `EF_VENV`.

The packaged adapter requires Python 3.12 or later. The Foundry extra requires
Python 3.12. See [environment and test data](docs/04_ENVIRONMENT.md).

## License

MIT — see [LICENSE](LICENSE). This project wraps, but does not vendor,
[ESM](https://github.com/Biohub/esm) (MIT) and
[AtomWorks](https://github.com/RosettaCommons/atomworks) /
[Foundry](https://github.com/RosettaCommons/foundry) (BSD-3-Clause), each of
which carries its own license and must be obtained separately.
