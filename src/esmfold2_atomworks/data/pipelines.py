"""AtomWorks transform pipeline that emits ESMFold2 features.

This is what lets an AtomWorks dataset feed ESMFold2. The pipeline is an
ordinary ``atomworks.ml.transforms.Compose``, so it composes with AtomWorks'
crop, filter and MSA transforms.

**The featurizer is one transform, and it goes last.** ESMFold2 builds its own
tensors from a ``StructurePredictionInput``; it does not consume AtomWorks'
``feats`` dict, because their conventions differ (see
:mod:`esmfold2_atomworks.data.atomworks_to_esm`). So the pipeline uses AtomWorks
for everything up to and including structure selection, then converts once, at
the end. Transforms that write ``data["feats"]`` in AF3 terms --
``AggregateFeaturesLikeAF3`` and friends -- are deliberately not part of it;
they would compute a featurization nothing here reads.

Cropping composes, but a cropped chain is a *different sequence*, and ESMFold2
folds sequences: a crop applied before the featurizer folds the crop, which
suits training and rarely an evaluation.

Importing this module requires ``atomworks.ml``. The adapter itself
(:mod:`esmfold2_atomworks.data.atomworks_to_esm`) does not, so a caller that only
wants ``AtomArray -> StructurePredictionInput`` need not pay for it.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, ClassVar

from atomworks.ml.transforms._checks import check_contains_keys
from atomworks.ml.transforms.base import Compose, SubsetToKeys, Transform

__all__ = [
    "AttachStructureLabels",
    "FeaturizeForESMFold2",
    "PolymerMSAsToESMFold2",
    "StructurePredictionInputTransform",
    "build_esmfold2_pipeline",
]


class PolymerMSAsToESMFold2(Transform):
    """``data["polymer_msas_by_chain_id"]`` -> ``data["msas"]``, protein chains only.

    Runs straight after AtomWorks' ``LoadPolymerMSAs``, which is what
    ``build_esmfold2_pipeline(msa_loader=...)`` arranges. Each protein chain's
    loaded alignment becomes an ``esm.utils.msa.MSA``
    (:func:`~esmfold2_atomworks.data.msa.polymer_msa_to_esm`) and then binds,
    or is refused, like any other declared MSA.

    ESMFold2 takes alignments for protein chains only, so an RNA alignment is
    left out -- by policy, not silently: ``data["msas_left_out"]`` names each
    such chain with its kind. An alignment already in ``data["msas"]`` for a
    chain the loader also covered is a conflict and raises.
    """

    requires_previous_transforms: ClassVar[list[str]] = ["LoadPolymerMSAs"]

    def __init__(self, *, chain_key: str = "chain_id", **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.chain_key = chain_key

    def check_input(self, data: dict[str, Any]) -> None:
        check_contains_keys(data, ["atom_array", "polymer_msas_by_chain_id"])

    def forward(self, data: dict[str, Any]) -> dict[str, Any]:
        from atomworks.enums import ChainType

        from esmfold2_atomworks.data.msa import polymer_msa_to_esm

        atoms = data["atom_array"]
        msas = dict(data.get("msas") or {})
        left_out: dict[str, str] = {}
        for chain_id, msa_data in data["polymer_msas_by_chain_id"].items():
            kinds = atoms.chain_type[atoms.chain_id == chain_id]
            kind = ChainType(int(kinds[0])) if len(kinds) else None
            if kind is None or not kind.is_protein():
                left_out[chain_id] = kind.name if kind is not None else "absent"
                continue
            alignment = polymer_msa_to_esm(msa_data, chain_id=chain_id)
            keys = getattr(atoms, self.chain_key)[atoms.chain_id == chain_id]
            for key in dict.fromkeys(map(str, keys)):
                if key in msas:
                    raise ValueError(
                        f"chain {key!r} has an alignment in data['msas'] already "
                        "and another from the loader; keep one"
                    )
                msas[key] = alignment
        data["msas"] = msas
        data["msas_left_out"] = left_out
        return data


class StructurePredictionInputTransform(Transform):
    """``data["atom_array"]`` -> ``data["structure_prediction_input"]``.

    Reads ``chain_info`` from the example when the loader supplied it, which it
    does for anything parsed by ``atomworks.io``. Without it, sequences fall
    back to the residues actually present -- a weaker guarantee, for the reason
    given in :func:`~esmfold2_atomworks.data.atomworks_to_esm.sequence_of_chain`.

    Declarations bind as they do in the adapter. ``data["msas"]`` must hold
    alignments for protein chains only, each with the folded sequence as its
    query row. ``ligands`` names chains of *one* structure, so it is only
    meaningful for a single structure -- across a dataset the same chain id
    names different molecules.
    """

    def __init__(
        self,
        *,
        ligands: Mapping[Any, Any] | tuple[Any, ...] = (),
        allow_undeclared_ccd_ligands: bool = True,
        emit_modifications: bool = True,
        keep_report: bool = True,
        chain_key: str = "chain_id",
        chain_kinds: Mapping[str, str] | None = None,
        allow: Any = (),
        **kwargs: Any,
    ) -> None:
        from esmfold2_atomworks.data.atomworks_to_esm import allow_kwargs

        super().__init__(**kwargs)
        self.chain_key = chain_key
        self.chain_kinds = chain_kinds
        self.ligands = ligands
        self.allow_undeclared_ccd_ligands = allow_undeclared_ccd_ligands
        self.emit_modifications = emit_modifications
        self.keep_report = keep_report
        # Validated here, at construction, so a misspelt opt-in fails when the
        # pipeline is built rather than on the first example that needs it.
        self.allow = allow_kwargs(allow)

    def check_input(self, data: dict[str, Any]) -> None:
        check_contains_keys(data, ["atom_array"])

    def forward(self, data: dict[str, Any]) -> dict[str, Any]:
        from esmfold2_atomworks.data.atomworks_to_esm import (
            AdapterReport,
            atom_array_to_structure_prediction_input,
        )

        report = AdapterReport()
        data["structure_prediction_input"] = atom_array_to_structure_prediction_input(
            data["atom_array"],
            chain_info=data.get("chain_info"),
            chain_key=self.chain_key,
            chain_kinds=self.chain_kinds,
            msas=data.get("msas"),
            ligands=self.ligands,
            allow_undeclared_ccd_ligands=self.allow_undeclared_ccd_ligands,
            emit_modifications=self.emit_modifications,
            report=report,
            **self.allow,
        )
        if self.keep_report:
            # Kept so a training run can be asked afterwards what it dropped,
            # rather than only what it used.
            data["adapter_report"] = report
        return data


class FeaturizeForESMFold2(Transform):
    """``structure_prediction_input`` -> ``data["feats"]``, unbatched, on CPU.

    ``chain_infos`` is stored beside the features because it is the only record
    of ``token -> (chain, residue, atom span)``, and decoding a prediction back
    to a structure is impossible without it.
    """

    def __init__(self, *, seed: int | None = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.seed = seed

    def check_input(self, data: dict[str, Any]) -> None:
        check_contains_keys(data, ["structure_prediction_input"])

    def forward(self, data: dict[str, Any]) -> dict[str, Any]:
        from esm.models.esmfold2.prepare_input import prepare_esmfold2_input
        from esm.models.esmfold2.processor import clean_esmfold2_input

        features, chain_infos = prepare_esmfold2_input(
            clean_esmfold2_input(data["structure_prediction_input"]), seed=self.seed
        )
        data["feats"] = features
        data["chain_infos"] = chain_infos
        return data


class AttachStructureLabels(Transform):
    """Add ``data["labels"]``: the source coordinates on the model's atom axis.

    Opt-in, because inference does not need it and it is not free. It supplies
    supervision *targets* and deliberately no loss -- see
    :mod:`esmfold2_atomworks.data.labels` for why that split is where it is.

    Must run after :class:`FeaturizeForESMFold2`, since the alignment is against
    the atom ordering that featurization produces.
    """

    def __init__(
        self,
        *,
        require_coverage: float | None = None,
        chain_key: str = "chain_id",
        chain_kinds: Mapping[str, str] | None = None,
        on_smiles_match_failure: str = "raise",
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        if on_smiles_match_failure not in ("raise", "mask"):
            raise ValueError(
                f"on_smiles_match_failure={on_smiles_match_failure!r}: expected "
                "'raise' or 'mask'"
            )
        self.chain_key = chain_key
        self.chain_kinds = chain_kinds
        self.require_coverage = require_coverage
        self.on_smiles_match_failure = on_smiles_match_failure

    def check_input(self, data: dict[str, Any]) -> None:
        check_contains_keys(
            data, ["atom_array", "feats", "chain_infos", "structure_prediction_input"]
        )

    def forward(self, data: dict[str, Any]) -> dict[str, Any]:
        from esmfold2_atomworks.data.atomworks_to_esm import (
            AdapterReport,
            _residue_index_map,
            _smiles_name_maps,
            chain_records,
        )
        from esmfold2_atomworks.data.labels import structure_labels
        from esmfold2_atomworks.data.spec import LigandIdentityError

        atoms = data["atom_array"]
        records = chain_records(
            atoms,
            chain_info=data.get("chain_info"),
            chain_key=self.chain_key,
            chain_kinds=self.chain_kinds,
        )
        report = AdapterReport()
        # A SMILES ligand's atoms are named by ESMFold2, not by the source, so
        # its labels go through the match that places a covalent bond on it.
        # A ligand that cannot be matched has no label to give: which atom a
        # coordinate belongs to is not known, which is not the same as the
        # coordinate being absent from the source.
        maps = _smiles_name_maps(
            data["structure_prediction_input"], atoms, self.chain_key
        )
        unmatched = {c: m for c, m in maps.items() if isinstance(m, str)}
        if unmatched and self.on_smiles_match_failure == "raise":
            raise LigandIdentityError(
                "supervision labels cannot be placed on SMILES ligand(s):\n  "
                + "\n  ".join(f"{c}: {why}" for c, why in unmatched.items())
                + "\nPass on_smiles_match_failure='mask' to leave those chains "
                "unlabelled instead."
            )
        labels = structure_labels(
            atoms,
            data["feats"],
            data["chain_infos"],
            _residue_index_map(records, data.get("chain_info"), report),
            chain_key=self.chain_key,
            atom_names={c: m for c, m in maps.items() if isinstance(m, dict)},
            skip_chains=set(unmatched),
        )
        data["label_unmatched_smiles_chains"] = unmatched
        # Always set, so a consumer can read it without a key check and an
        # empty list means "nothing skipped" rather than "not computed".
        data["label_skipped_chains"] = list(report.unrepresentable_insertion_codes)
        if (
            self.require_coverage is not None
            and labels.coverage < self.require_coverage
        ):
            raise ValueError(
                f"structure labels cover {labels.coverage:.1%} of the model's atoms, "
                f"below the required {self.require_coverage:.1%}; unmatched examples: "
                f"{labels.unmatched_examples}"
            )
        data["labels"] = labels.as_dict()
        data["label_coverage"] = labels.coverage
        return data


def build_esmfold2_pipeline(
    *,
    is_inference: bool,
    seed: int | None = None,
    ligands: Mapping[Any, Any] | tuple[Any, ...] = (),
    allow_undeclared_ccd_ligands: bool = True,
    emit_modifications: bool = True,
    allow: Any = (),
    chain_key: str = "chain_id",
    chain_kinds: Mapping[str, str] | None = None,
    attach_labels: bool = False,
    on_smiles_match_failure: str = "raise",
    pre_transforms: list[Transform] | None = None,
    msa_loader: Transform | None = None,
    keys_to_keep: list[str] | None = None,
) -> Compose:
    """Compose the ESMFold2 training/inference pipeline.

    Args:
        is_inference: keeps ``atom_array`` in the output, as Foundry's pipelines
            do, so a prediction can be compared against its input.
        seed: conformer-generation seed. Leave ``None`` for training, where
            per-example variation in a SMILES conformer is augmentation; set it
            for evaluation, where the same variation is noise.
        ligands: declared ligand identities, keyed by chain id.
        allow: degradations to accept by name -- see
            :data:`esmfold2_atomworks.data.atomworks_to_esm.DEGRADATIONS`. Empty
            by default, so every one of them raises.
        chain_key: chain identifier shared by conversion and label alignment.
        chain_kinds: optional kinds keyed by that identifier.
        attach_labels: also emit ``data["labels"]`` -- the source coordinates on
            the model's atom axis, plus a mask. Supervision targets only; the
            objective stays with the caller.
        on_smiles_match_failure: with ``attach_labels``, what a SMILES ligand
            that cannot be matched to the source's atoms gets: ``"raise"``, or
            ``"mask"`` to leave its chain unlabelled and name it, with the
            reason, in ``label_unmatched_smiles_chains``.
        pre_transforms: AtomWorks transforms to run first -- crops, filters.
            Everything structural belongs here.
        msa_loader: an AtomWorks ``LoadPolymerMSAs``, run after
            ``pre_transforms`` and followed by :class:`PolymerMSAsToESMFold2`,
            so the alignments it finds reach the model. A crop in
            ``pre_transforms`` changes the folded sequence, and a full-chain
            alignment then no longer binds: it is refused, not clamped.
        keys_to_keep: final ``SubsetToKeys``. Defaults to the features, the
            decode metadata and the example id.

    Returns:
        An ``atomworks.ml.transforms.Compose``.
    """
    transforms: list[Transform] = list(pre_transforms or [])
    if msa_loader is not None:
        transforms += [msa_loader, PolymerMSAsToESMFold2(chain_key=chain_key)]
    transforms.append(
        StructurePredictionInputTransform(
            chain_key=chain_key,
            chain_kinds=chain_kinds,
            ligands=ligands,
            allow_undeclared_ccd_ligands=allow_undeclared_ccd_ligands,
            emit_modifications=emit_modifications,
            allow=allow,
        )
    )
    transforms.append(FeaturizeForESMFold2(seed=seed))
    if attach_labels:
        transforms.append(
            AttachStructureLabels(
                chain_key=chain_key,
                chain_kinds=chain_kinds,
                on_smiles_match_failure=on_smiles_match_failure,
            )
        )

    if keys_to_keep is None:
        keys_to_keep = ["example_id", "feats", "chain_infos", "extra_info"]
        if attach_labels:
            keys_to_keep += [
                "labels",
                "label_coverage",
                "label_skipped_chains",
                "label_unmatched_smiles_chains",
            ]
        if is_inference:
            keys_to_keep += ["atom_array", "adapter_report"]
        if msa_loader is not None:
            keys_to_keep += ["msas_left_out"]
    transforms.append(SubsetToKeys(keys_to_keep))
    return Compose(transforms)
