"""Check the reference artifact manifest and the source of the shared CCD."""

from __future__ import annotations

import re

import pytest

from esmfold2_atomworks import paths

LOCK = paths.REPO_ROOT / "reproducibility" / "ARTIFACTS.lock"

SHA256 = re.compile(r"[0-9a-f]{64}")
GIT_SHA1 = re.compile(r"git-sha1:[0-9a-f]{40}")
REVISION = re.compile(r"[0-9a-f]{40}")
FILE_KEYS = re.compile(r".+\.(safetensors|json|pkl)$")


@pytest.fixture(scope="module")
def lock():
    if not LOCK.is_file():
        pytest.skip("ARTIFACTS.lock ships with the repository, not the package")
    return paths.read_upstream_lock(LOCK)


@pytest.mark.offline
def test_every_artifact_is_pinned_by_revision_and_digest(lock):
    assert set(lock) == {"esmfold2", "ccd"}
    for name, entry in lock.items():
        assert entry["repo"].startswith("biohub/"), name
        assert REVISION.fullmatch(entry["revision"]), name
        files = {k: v for k, v in entry.items() if FILE_KEYS.match(k)}
        assert files, f"{name} pins no file"
        for key, digest in files.items():
            assert SHA256.fullmatch(digest) or GIT_SHA1.fullmatch(digest), (name, key)
    weights = lock["esmfold2"]
    assert weights["repo"] == paths.HUB_IDS["standard"] == "biohub/ESMFold2.1"
    assert weights["layout"] == "bundled"
    assert GIT_SHA1.fullmatch(weights["config.json"])
    assert GIT_SHA1.fullmatch(weights["model.safetensors.index.json"])
    for index in range(1, 7):
        assert SHA256.fullmatch(weights[f"model-{index:05d}-of-00006.safetensors"])
    assert lock["ccd"]["repo"] == "biohub/ESMFold2"
    assert SHA256.fullmatch(lock["ccd"]["ccd.pkl"])


def test_the_ccd_source_follows_esms_order(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    conformers = pytest.importorskip("esm.models.esmfold2.conformers")
    from esmfold2_atomworks.model.esmfold2 import ccd_source

    monkeypatch.setattr(conformers, "CCD_PICKLE_PATH", None)
    monkeypatch.setattr(conformers, "_CCD_MOLECULES", None)  # nothing loaded yet
    assert ccd_source(tmp_path) == str(tmp_path / "ccd.pkl")
    assert "Hub" in ccd_source(None)

    captured = tmp_path / "captured.pkl"
    captured.write_bytes(b"")
    monkeypatch.setattr(conformers, "CCD_PICKLE_PATH", captured)
    # Captured at import, it outranks the location a caller passes.
    assert ccd_source(tmp_path / "elsewhere") == str(captured)


def test_a_dictionary_loaded_earlier_is_reported_as_unknown(tmp_path, monkeypatch):
    """The builder's location is never read then; naming it would be a guess."""
    pytest.importorskip("torch")
    conformers = pytest.importorskip("esm.models.esmfold2.conformers")
    from esmfold2_atomworks.model.esmfold2 import ccd_source

    monkeypatch.setattr(conformers, "CCD_PICKLE_PATH", None)
    monkeypatch.setattr(conformers, "_CCD_MOLECULES", {"already": "loaded"})
    assert ccd_source(tmp_path).startswith("unknown")

    # A captured path still pins it: every load, the earlier one included,
    # read that path.
    captured = tmp_path / "captured.pkl"
    captured.write_bytes(b"")
    monkeypatch.setattr(conformers, "CCD_PICKLE_PATH", captured)
    assert ccd_source(tmp_path) == str(captured)


def test_esm_still_keeps_the_ccd_where_ccd_source_looks():
    """ccd_source reads two module names of esm's, one private.

    A rename upstream would make it misreport silently, so it fails here.
    """
    pytest.importorskip("torch")
    conformers = pytest.importorskip("esm.models.esmfold2.conformers")
    assert hasattr(conformers, "_CCD_MOLECULES")
    assert hasattr(conformers, "CCD_PICKLE_PATH")


@pytest.mark.offline
def test_a_malformed_lock_line_raises(tmp_path):
    path = tmp_path / "x.lock"
    path.write_text("# comment\n[a]\nk = v\n")
    assert paths.read_upstream_lock(path) == {"a": {"k": "v"}}
    path.write_text("[a]\nk = v\nthis line is not a pair\n")
    with pytest.raises(ValueError, match="malformed"):
        paths.read_upstream_lock(path)
