"""Worker provisioning: the model manifest, what each template needs, the check and verified downloads."""

import hashlib
import json

import pytest
import torch

from magic_hour_subtitles import api, provisioning
from magic_hour_subtitles._3_creative.style.template_registry import FINAL_TEMPLATE_IDS, TEMPLATE_CATALOG
from magic_hour_subtitles.core.models import resolve_bundled_reference


def test_each_template_names_the_models_it_needs():
    def needs(template_id):
        return provisioning.template_models(TEMPLATE_CATALOG[template_id])
    assert needs("swatch") == (provisioning.EVERY_RENDER, ())
    required, degrading = needs("billboard")
    assert {"sam2.1-hiera-tiny", "birefnet-matting"} <= set(required) and degrading == ()
    assert needs("sara")[1] == ("clip-vit-base-patch32", "wespeaker-resnet34")
    assert needs("ezra") == (provisioning.EVERY_RENDER, ("birefnet-matting",))
    for template_id in FINAL_TEMPLATE_IDS:
        assert set(sum(needs(template_id), ())) <= {m.id for m in provisioning.MODELS}


def test_every_model_is_pinned():
    for model in provisioning.MODELS:
        assert model.revision and (model.in_hf_cache or model.name)
        assert bool(model.files) == model.in_hf_cache, model.id
        assert model.sha256 or model.in_hf_cache or not (model.filename or model.url), model.id


@pytest.fixture
def empty_worker(tmp_path, monkeypatch):
    monkeypatch.setenv("MAGIC_HOUR_MODELS_DIR", str(tmp_path))
    monkeypatch.setattr(provisioning, "_cached_snapshot", lambda model: None)
    return tmp_path


def test_a_worker_without_models_is_not_ready_and_says_why(empty_worker):
    report = provisioning.check()
    assert report["schema"] == "worker-check.v1" and report["ready"] is False
    assert not any(m["present"] for m in report["models"])
    statuses = {t["id"]: t for t in report["templates"]}
    assert statuses["billboard"]["status"] == "unavailable"
    assert "model sam2.1-hiera-tiny" in statuses["billboard"]["problems"]
    json.dumps(report)


def test_missing_character_models_degrade_rather_than_block(empty_worker, monkeypatch):
    present = {"whisper-large-v3-turbo", "wav2vec2-base-960h", "all-MiniLM-L6-v2", "yolo11n-seg"}
    monkeypatch.setattr(provisioning, "model_status", lambda m, verify=False: {"id": m.id, "present": m.id in present})
    statuses = {t["id"]: t for t in provisioning.check()["templates"]}
    assert statuses["sara"]["status"] == "degraded"
    assert statuses["sara"]["degraded_without"] == ["clip-vit-base-patch32", "wespeaker-resnet34"]
    assert statuses["swatch"]["status"] == "ready"


def test_the_configured_models_folder_wins(tmp_path, monkeypatch):
    (tmp_path / "yolo11n-seg.pt").write_bytes(b"x")
    nested = tmp_path / "wespeaker-voxceleb-resnet34-LM" / "voxceleb_resnet34_LM.onnx"
    nested.parent.mkdir()
    nested.write_bytes(b"x")
    monkeypatch.setenv("MAGIC_HOUR_MODELS_DIR", str(tmp_path))
    assert resolve_bundled_reference("yolo11n-seg.pt") == str(tmp_path / "yolo11n-seg.pt")
    assert resolve_bundled_reference(
        "assets/models/wespeaker-voxceleb-resnet34-LM/voxceleb_resnet34_LM.onnx") == str(nested)
    assert resolve_bundled_reference("facebook/wav2vec2-base-960h") == "facebook/wav2vec2-base-960h"


class _Response:
    def __init__(self, data):
        self.data = data

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def raise_for_status(self):
        pass

    def iter_content(self, size):
        yield self.data


def test_a_download_with_the_wrong_checksum_is_never_installed(empty_worker, monkeypatch):
    import requests
    model = provisioning.ModelWeights("tiny", "test", "MIT", "", "v1", False, name="tiny.pt",
                                      url="https://example.invalid/tiny.pt", sha256=hashlib.sha256(b"good").hexdigest())
    monkeypatch.setattr(provisioning, "_BY_ID", {"tiny": model})
    monkeypatch.setattr(requests, "get", lambda *a, **k: _Response(b"tampered"))
    with pytest.raises(RuntimeError, match="expected"):
        provisioning.provision(["tiny"], log=lambda line: None)
    assert not (empty_worker / "tiny.pt").exists()
    monkeypatch.setattr(requests, "get", lambda *a, **k: _Response(b"good"))
    assert provisioning.provision(["tiny"], log=lambda line: None) == [
        {"id": "tiny", "present": True, "where": str(empty_worker / "tiny.pt"), "verified": True}]


def test_float32_weights_are_stored_as_the_verified_half_precision_copy(empty_worker, tmp_path, monkeypatch):
    weights = {"a": torch.tensor([1.0, 2.5, 1e-3]), "b": torch.ones(2, 2)}
    published = tmp_path / "published.pt"
    torch.save({"model": weights}, published)
    half = tmp_path / "half.pt"
    torch.save({"model": {k: v.half() for k, v in weights.items()}}, half)
    model = provisioning.ModelWeights("tiny-sam", "test", "MIT", "org/repo", "abc", False, name="sam.pt",
                                      filename="published.pt", fp16=True, sha256=provisioning._tensor_sha256(half))
    monkeypatch.setattr(provisioning, "_BY_ID", {"tiny-sam": model})
    monkeypatch.setattr("huggingface_hub.hf_hub_download", lambda *a, **k: str(published))
    [status] = provisioning.provision(["tiny-sam"], log=lambda line: None)
    assert status["verified"] is True
    stored = torch.load(empty_worker / "sam.pt", weights_only=True)["model"]
    assert stored["a"].dtype == torch.float16


def test_a_hidden_gpu_is_reported_as_none_instead_of_crashing(empty_worker, monkeypatch):
    def hidden(_index):
        raise AssertionError("Invalid device id")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_properties", hidden)
    assert provisioning.check()["gpu"] is None


def test_the_command_line_check_exits_non_zero_when_not_ready(empty_worker, capsys):
    assert api.main(["check"]) == 1
    assert json.loads(capsys.readouterr().out)["ready"] is False
    with pytest.raises(SystemExit):
        api.main(["provision", "no-such-model"])
