"""What the engine writes and records for an input it parsed.

The structure side needs biotite and the CIF writer needs AtomWorks; the fold
itself is replaced, so no weights or GPU are involved.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("atomworks")
struc = pytest.importorskip("biotite.structure")


def _output_structure():
    """What ``result_to_atom_array`` returns: no bond list."""
    atoms = struc.AtomArray(6)
    atoms.coord = np.arange(18, dtype=np.float32).reshape(-1, 3)
    atoms.set_annotation("chain_id", np.array(["A"] * 6, dtype="U4"))
    atoms.set_annotation("res_id", np.array([1, 1, 1, 2, 2, 2]))
    atoms.set_annotation("ins_code", np.array([""] * 6, dtype="U1"))
    atoms.set_annotation("res_name", np.array(["ALA"] * 3 + ["GLY"] * 3, dtype="U5"))
    atoms.set_annotation("atom_name", np.array(["N", "CA", "C"] * 2, dtype="U6"))
    atoms.set_annotation("element", np.array(["N", "C", "C"] * 2, dtype="U2"))
    atoms.set_annotation("hetero", np.zeros(6, dtype=bool))
    atoms.set_annotation("is_polymer", np.ones(6, dtype=bool))
    assert atoms.bonds is None
    return atoms


def test_dump_writes_a_structure_that_has_no_bond_list(tmp_path):
    from biotite.structure.io.pdbx import CIFFile, get_structure

    from esmfold2_atomworks.inference.engine import ESMFold2Output

    output = ESMFold2Output(
        atom_array=_output_structure(), metadata={"k": 1.0}, example_id="x"
    )
    path = output.dump(tmp_path, verbose=False)

    assert path == tmp_path / "x.cif"
    assert json.loads((tmp_path / "x.json").read_text()) == {"k": 1.0}
    written = get_structure(CIFFile.read(path), model=1)
    assert written.array_length() == 6
    assert output.atom_array.bonds is None, "dump must not change the output"


def test_dump_redacts_only_local_paths_and_leaves_metadata_intact(tmp_path):
    from esmfold2_atomworks.inference.engine import ESMFold2Output

    metadata = {
        "esmfold2.weights": "private/checkpoint",
        "esmfold2.weights_resolved": "private/checkpoint",
        "esmfold2.checkpoint.repo": "biohub/ESMFold2.1",
        "esmfold2.checkpoint.revision": "af73f4eb",
        "esmfold2.checkpoint.config_sha256": "a" * 64,
        "esmfold2.esmc": str(tmp_path / "private-backbone"),
        "esmfold2.ccd": "private/ccd.pkl",
        "atomworks.parse_config": {
            "ccd_mirror_path": "private/mirror",
            "cache_dir": str(tmp_path / "private-cache"),
            "altloc": "first",
        },
    }
    original = json.dumps(metadata)
    output = ESMFold2Output(_output_structure(), metadata)
    output.dump(tmp_path, verbose=False)
    assert json.dumps(output.metadata) == original
    saved = json.loads((tmp_path / "pred.json").read_text())
    assert saved == metadata | {
        "esmfold2.weights": "<local>",
        "esmfold2.weights_resolved": "<local>",
        "esmfold2.esmc": "<local>",
        "esmfold2.ccd": "<local>",
        "atomworks.parse_config": {
            "ccd_mirror_path": "<local>",
            "cache_dir": "<local>",
            "altloc": "first",
        },
    }


def test_missing_checkpoint_does_not_leak_its_path_as_a_repo():
    from esmfold2_atomworks.inference.engine import _archive_metadata

    record = _archive_metadata(
        {
            "esmfold2.weights": "./private/model",
            "esmfold2.weights_resolved": "private/model",
            "esmfold2.checkpoint.repo": "./private/model",
            "esmfold2.checkpoint.versioning": "unresolved",
        }
    )
    assert "private" not in json.dumps(record)
    assert record["esmfold2.checkpoint.versioning"] == "unresolved"


@pytest.mark.parametrize("esmc", ["bundled", "none"])
def test_dump_keeps_hub_identifiers_and_source_descriptions(tmp_path, esmc):
    from esmfold2_atomworks.inference.engine import ESMFold2Output

    metadata = {
        "esmfold2.weights": "biohub/ESMFold2.1",
        "esmfold2.weights_resolved": str(tmp_path),
        "esmfold2.checkpoint.repo": "biohub/ESMFold2.1",
        "esmfold2.esmc": esmc,
        "esmfold2.ccd": "biohub/ESMFold2 ccd.pkl, the Hub's latest revision",
        "atomworks.parse_config": "default",
    }
    ESMFold2Output(_output_structure(), metadata).dump(tmp_path, verbose=False)
    saved = json.loads((tmp_path / "pred.json").read_text())
    assert saved == metadata | {"esmfold2.weights_resolved": "<local>"}


def test_parity_records_identities_for_relative_paths_and_hides_missing_ones(
    tmp_path, monkeypatch
):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from measure_output_parity import _provenance

    monkeypatch.chdir(tmp_path)
    snapshot = Path("models--biohub--ESMFold2.1/snapshots/af73f4eb")
    snapshot.mkdir(parents=True)
    ccd = Path("models--biohub--ESMFold2/snapshots/e1e189d0/ccd.pkl")
    ccd.parent.mkdir(parents=True)
    ccd.touch()
    record = _provenance(
        {
            "esmfold2.weights": str(snapshot),
            "esmfold2.weights_resolved": str(snapshot),
            "esmfold2.ccd": str(ccd),
            "esmfold2.esmc": str(tmp_path / "gone"),
            "esmfold2.device": "cpu",
        }
    )
    assert "esmfold2.weights" not in record
    assert record["esmfold2.weights_resolved"]["repo"] == "biohub/ESMFold2.1"
    assert record["esmfold2.weights_resolved"]["revision"] == "af73f4eb"
    assert record["esmfold2.ccd"]["repo"] == "biohub/ESMFold2"
    assert record["esmfold2.ccd"]["revision"] == "e1e189d0"
    assert record["esmfold2.ccd"]["file"] == "ccd.pkl"
    assert record["esmfold2.esmc"] == "<local>"
    assert record["esmfold2.device"] == "cpu"


def test_a_path_is_parsed_with_the_given_configuration(monkeypatch, tmp_path):
    from esmfold2_atomworks.data import loading
    from esmfold2_atomworks.inference.engine import _load

    seen = {}

    def fake_parse(source, *, config=None):
        seen.update(config=config, source=source)
        return {"asym_unit": ["model-1"], "chain_info": {"A": {}}}

    monkeypatch.setattr("atomworks.io.parse", fake_parse)
    atoms, chain_info = _load(tmp_path / "s.cif", {"hydrogen_policy": "remove"})
    assert (atoms, chain_info) == ("model-1", {"A": {}})
    assert seen["config"].hydrogen_policy == "remove"
    assert loading.parse_provenance({"hydrogen_policy": "remove"})[
        "atomworks.parse_config"
    ] == {"hydrogen_policy": "remove"}


def test_a_parse_configuration_is_a_config_a_preset_or_a_mapping():
    from atomworks.io.config import ParseConfig

    from esmfold2_atomworks.data.loading import resolve_parse_config

    config = ParseConfig(hydrogen_policy="remove")
    assert resolve_parse_config(config) is config
    assert resolve_parse_config(None) == ParseConfig()
    assert resolve_parse_config("rcsb") == ParseConfig.from_preset("rcsb")
    assert resolve_parse_config({"altloc": "first"}).altloc == "first"


def test_a_parse_option_that_does_not_exist_is_refused_not_ignored():
    from esmfold2_atomworks.data.loading import resolve_parse_config

    with pytest.raises(TypeError):
        resolve_parse_config({"hydrogen_polcy": "remove"})
    with pytest.raises(TypeError, match="not int"):
        resolve_parse_config(3)


def test_one_result_per_model_is_refused_not_resolved(monkeypatch, tmp_path):
    from esmfold2_atomworks.inference.engine import _load

    monkeypatch.setattr("atomworks.io.parse", lambda source, **_: [{}, {}])
    with pytest.raises(ValueError, match="one per model"):
        _load(tmp_path / "nmr.cif")


def test_the_provenance_names_the_version_and_the_default_configuration():
    from esmfold2_atomworks.data.loading import atomworks_version, parse_provenance

    entries = parse_provenance()
    assert entries["atomworks.version"] == atomworks_version()
    assert entries["atomworks.parse_config"] == "default"


def test_engine_preflight_and_input_identity(tmp_path, monkeypatch):
    from esmfold2_atomworks.inference.engine import (
        ESMFold2InferenceEngine,
        _canonicalize_inputs,
    )

    pair = (_output_structure(), {})
    assert _canonicalize_inputs(pair)["pred"] is pair
    paths = ["a.cif", "a_2.cif", "a.pdb"]
    assert list(_canonicalize_inputs(paths).values()) == paths
    engine = ESMFold2InferenceEngine()
    monkeypatch.setattr(engine, "initialize", lambda: pytest.fail("loaded model"))
    for inputs in [{1: pair, "1": pair}, {"a": pair, "../b": pair}]:
        with pytest.raises(ValueError, match="example ID"):
            engine.run(inputs, out_dir=tmp_path)
    with pytest.raises(ValueError, match="example ID"):
        engine.run({"": pair}, num_diffusion_samples=2, out_dir=tmp_path)
    existing = tmp_path / "b_1.json"
    existing.write_text("existing")
    with pytest.raises(FileExistsError):
        engine.run({"a": pair, "b": pair}, num_diffusion_samples=2, out_dir=tmp_path)
    assert list(tmp_path.iterdir()) == [existing]


def test_dump_is_retryable_and_never_overwrites(tmp_path, monkeypatch):
    from esmfold2_atomworks.inference.engine import ESMFold2Output

    result = ESMFold2Output(_output_structure(), {"bad": object()})
    with pytest.raises(TypeError):
        result.dump(tmp_path)
    result.metadata.clear()
    assert not list(tmp_path.iterdir())
    with monkeypatch.context() as patch:
        link = Path.hardlink_to

        def compete(path, source):
            if path.suffix == ".json":
                path.write_text("existing")
            return link(path, source)

        patch.setattr(Path, "hardlink_to", compete)
        with pytest.raises(FileExistsError):
            result.dump(tmp_path)
    assert not (tmp_path / "pred.cif").exists()
    record = tmp_path / "pred.json"
    assert record.read_text() == "existing"
    record.unlink()
    result.dump(tmp_path)
    with pytest.raises(FileExistsError):
        result.dump(tmp_path)


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        ([], "biohub/ESMFold2.1"),
        (["--weights", "standard"], "biohub/ESMFold2.1"),
        (["--weights", "v2_1"], "biohub/ESMFold2.1"),
        (["--weights", "v2_0"], "biohub/ESMFold2"),
    ],
)
def test_cli_selects_checkpoint_before_loading(
    tmp_path, monkeypatch, options, expected
):
    typer_testing = pytest.importorskip("typer.testing")
    pytest.importorskip("esm.models.esmfold2.model")
    from esmfold2_atomworks import paths
    from esmfold2_atomworks.cli import app
    from esmfold2_atomworks.model import esmfold2

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        paths,
        "ESMFOLD2_WEIGHTS",
        paths.ESMFold2Weights(
            standard=tmp_path / "ESMFold2.1", v2_0=tmp_path / "ESMFold2"
        ),
    )

    class BeforeLoad(Exception):
        pass

    def stop(source):
        raise BeforeLoad(source)

    monkeypatch.setattr(esmfold2, "snapshot_dir", stop)
    result = typer_testing.CliRunner().invoke(
        app, ["fold", "example.cif", *options, "--device", "cpu"]
    )
    assert isinstance(result.exception, BeforeLoad)
    assert result.exception.args == (expected,)
