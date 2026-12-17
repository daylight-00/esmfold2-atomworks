# 02 — Parity: method and result

## Result

**Feature parity holds exactly on every fixture tested.** All 29 tensors that
`prepare_esmfold2_input` emits are identical between a frozen reference
`StructurePredictionInput` and the one the adapter derives from the same
structure:

| fixture | system | tensors identical |
|---|---|---|
| `6lyz` | lysozyme, 129-residue monomer | 29 / 29 |
| `2hhb` | haemoglobin, α₂β₂ + 4 × HEM | 29 / 29 |
| `test_cif_loading_4q8n` | protein + Zn²⁺ | 29 / 29 |
| `8cjg_from_af3` | 663 residues + FAD + UV3 | 29 / 29 |
| `1a8o_modified` | monomer with 4 × MSE | 29 / 29 |

## Corpus survey

The [survey](../tests/test_corpus_survey.py) covers 23 structure and component
files in the [AtomWorks 3.1.0 test data](https://github.com/RosettaCommons/atomworks/tree/d922a471381dd0f8bccaf78c384a6b56b6f8e391/tests/data).
It checks consistency by reading sequences back from `chain_info`. The five
fixtures above use independent reference inputs.

| Outcome | Files | Detail |
|---|---:|---|
| All 29 tensors identical | 14 | Includes monomers, assemblies, metals, cofactors and covalent links |
| Adapter rejected the ligand identity | 6 | Unknown CCD identifiers or unresolved placeholders, including `UNL` |
| AtomWorks rejected the input | 3 | Unresolved Mg valence, a component file without `atom_site`, and an invalid atom name |

The rejected `1a8o_modified.cif` contains an atom named `XYZ`. The independent
1A8O fixture uses the [deposited structure](../tests/data/structures/1a8o.cif).

Reproduce with:

```bash
pytest tests/test_feature_parity.py tests/test_corpus_survey.py -q
esmfold2-atomworks doctor                    # same check on 2hhb, plus the environment
```

Four of the five parity cases (lysozyme, haemoglobin, a zinc site,
selenomethionine) read structures that are in this repository
(`tests/data/structures`), so they run from a clone. The `flavoprotein` and `unl`
cases are AF3-derived, which carry output terms of use and stay out; they read
AtomWorks' test structures, which come with an atomworks checkout beside this
repository, and skip without one. They pass in an ordinary install as well as in
the reference environment ([`reproducibility/`](../reproducibility/README.md)).

## Coverage

What is tested, and what is merely implemented. The distinction matters: the
adapter has code paths for inputs no fixture exercises, and those are untested
rather than known-good.

| input | status |
|---|---|
| protein monomer | exact feature parity |
| protein multimer | exact feature parity |
| CCD ligand / cofactor / metal | exact feature parity (HEM, FAD, UV3, ZN); survey only for NBN and DHS |
| modified residue | exact feature parity (4 × MSE, positions asserted) |
| D-amino acids as a non-polymer chain | survey only (`7ubd`): self-consistent, not compared against a frozen input |
| `POLYPEPTIDE_D`, `CYCLIC_PSEUDO_PEPTIDE`, `BRANCHED` and `MACROLIDE` chains | mapped (docs/01), not exercised: no fixture carries one |
| multi-component non-polymer chain | survey only (`7ubd`, eight components); returned one residue per component, under its CCD code |
| covalent bond | survey only for deposited bonds (`1qfe`, `7ubd`); carried and placed; changes `token_bonds` and nothing else. Backbone adjacency judged by residue order, so an insertion-coded peptide bond is not declared; an unplaceable bond raises |
| MSA, single chain | exact feature parity against a hand-written input |
| MSA, paired heteromer | pairing verified by row content, not just shape |
| MSA binding | refused unless the query row is the folded sequence, which upstream would clamp into place; lookup by chain id verified by swapping alignments between identical chains |
| MSA from AtomWorks' loader | `LoadPolymerMSAs` output features exactly like the same a3m handed over directly, insertions included; heteromer rows pair by the loader's TaxIDs, and not without them; the alignment AtomWorks' own `1wym` case pairs with that structure is for another protein, and is refused |
| DNA | branch covered (`mol_type` 1, duplex) |
| RNA | branch covered (`mol_type` 2) |
| protein–nucleic complex | branch covered (`mol_type` {0, 1}) |
| SMILES ligand | branch covered, declared; reproducible at a fixed seed |
| generic `UNL` / unknown CCD | **refused**, with a test asserting the refusal |
| SMILES placeholder name (`L:0`) | **refused**, with the remedy in the message |

The rule the repo follows: *what is supported is tested or listed above as
untested, and what is not supported is refused explicitly.*

The nucleic-acid and SMILES rows are branch coverage rather than parity against
a frozen reference: their fixtures are built with AtomWorks' component
assembler rather than deposited, so there is no independent description to
compare against. They assert that the right input class, sequence and
`mol_type` come out, which is what the adapter decides.

## What the adapter is compared *against*

`tests/data/gold/*.json` holds a frozen `StructurePredictionInput` per fixture:
chains, sequences, ligand CCD codes, modification positions.

The reference side is never built from the adapter's output. A reference that
copied chain ids, ligand codes and modifications from it would be circular: an
adapter that consistently mapped a ligand to the wrong CCD code would have that
error copied into the reference, and parity would pass.

The gold files are generated once from AtomWorks' own `parse()` output —
`chain_info`, `chain_type`, residue names — never from this package, and then
checked in so they cannot follow a change in adapter behaviour.

A frozen file is only as good as its contents, so `tests/test_gold_fixtures.py`
anchors them to facts about the entries themselves: 6LYZ is one 129-residue
chain beginning `KVFGRCELAAAM…`; 2HHB is α₂β₂ with two 141-residue and two
146-residue chains and four `HEM`; 1A8O carries `MSE` at positions 0, 34, 63 and
64, each where the canonical sequence reads `M`. Those are checkable against the
PDB without running any of this code.

`test_a_wrong_ligand_would_be_caught` completes the argument from the other
side: substituting `HEC` for `HEM` must break feature parity. Without it,
"all 29 tensors identical" would be reassuring without being informative.

## Why the feature level is the primary check

`prepare_esmfold2_input` is a pure function of the `StructurePredictionInput`
**at a fixed seed**, so two inputs that describe the same system produce
byte-identical tensors: there is no arithmetic in between to accumulate error,
which is why this comparison is exact rather than tolerance-based.

A ligand given as SMILES gets an RDKit
conformer embedded at call time, which is seeded but stochastic — the same
`LigandInput` at two different seeds yields different `ref_pos`. CCD-specified
ligands read a stored conformer and are unaffected. All the fixtures here are
CCD, which is why the comparison holds exactly; a SMILES case needs the same
seed on both sides, or a tolerance.

The structure head samples from a distribution. Identical features give both
paths the same conditioning. Comparing individual draws also requires
repeatable execution.

Feature differences help localize a failure. Check `res_type` for sequence
changes, `ref_element` for ligand identity and `asym_id` for chain order.

## The 29 tensors are not equally important

Only **25** are declared parameters of the release `EsmFold2Model.forward`. The
other four land in `**kwargs` and are discarded:

```
gt_coords  is_resolved  frames_idx  pocket_feature
```

`gt_coords` and `is_resolved` are zeros/all-False at inference by construction
(there are no experimental coordinates to supply), and `pocket_feature` is
unconditionally zeroed — upstream labels it `# --- Pocket (dropped) ---` in
`prepare_input.py`. They are training-time features.

`FeatureDiff` therefore separates the two sets: `.ok` means nothing the model
reads differs, `.identical` means all 29 match. A difference in a discarded
tensor cannot change a prediction, so it is reported without failing the check;
a difference in one the model reads always fails it.

**On the fixtures above, `.identical` holds** — the stronger statement.

## Output parity

**ESMFold2.1 matched exactly in all seven deterministic comparisons** on one
RTX PRO 6000 Blackwell Max-Q. The [42 recorded folds](../reproducibility/output_parity.json)
cover all five fixtures at 1 loop and 8 sampling steps, plus lysozyme and
haemoglobin at the checkpoint default of 20 loops and 100 steps.

For each schedule and execution mode, the [measurement script](../scripts/measure_output_parity.py)
compares two native runs (`repeat`) and the first native run with the adapted
run (`cross`). Both modes use seed 0 and `CUBLAS_WORKSPACE_CONFIG=:4096:8`.

| PyTorch deterministic algorithms | Max coordinate difference, repeat | Max coordinate difference, cross |
|---|---:|---:|
| On | 0 Å | 0 Å |
| Off | 0.422 Å | 1.219 Å |

These are the largest absolute differences across coordinate components.
With deterministic algorithms on, atom names, pLDDT, PAE, pTM, ipTM where
available, and distograms also matched exactly. With them off, even repeated
native inputs varied. Only deterministic runs gate parity.

## What parity does *not* cover

- **The source structure's coordinates.** `gt_coords` is among the 29 tensors
  and it matches — but `StructurePredictionInput` carries no
  coordinates at all, and ESMFold2 derives geometry from CCD reference
  conformers. `gt_coords` is built from the *prediction input* and is zeros at
  inference, so both sides agree on a placeholder. **Matching `gt_coords` does
  not mean the AtomWorks coordinates were transferred.** The default feature
  path does not transfer them at all; `build_esmfold2_pipeline(attach_labels=True)`
  does, into `example["labels"]` — see [05](05_ROADMAP.md).
- **SMILES ligands.** RDKit conformer embedding is the one genuinely stochastic
  step in featurization. With a fixed seed it is reproducible, but a ligand
  declared as SMILES on one side and CCD on the other will differ in `ref_pos`
  legitimately. `compare_features` takes `atol` for this case.
- **Chains whose insertion codes cannot be placed.** `chain_info` records no
  insertion code. From mmCIF that does not matter: AtomWorks' `res_id` is
  `label_seq_id`, one number per position, so an insertion-coded chain maps
  like any other (`tests/test_insertion_codes.py` maps such a chain). From a PDB
  file `res_id` is the author
  numbering, where 100/100A/100B share a number and `chain_info` repeats it, so
  residues cannot be tied to sequence positions. For such a chain the fold
  input is unaffected, but its labels are skipped (and named in
  `label_skipped_chains`) and a covalent bond on it raises as unplaceable,
  rather than either being attached to whichever residue happened to be
  written last. The mmCIF form of the same entry avoids it.
- **Anything with a `chain_type` the mapping does not know.** Raises
  `UnsupportedChainError` rather than being folded; it can be dropped by name
  (`allow_unsupported_chains`).
