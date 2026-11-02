"""Tests for pluggable Gemini cloud creative plan provider."""
import io
import json
import os
import tempfile
import unittest
from unittest.mock import MagicMock, patch
import urllib.error

import pytest

from magic_hour_subtitles._3_creative.planning.creative_planning.provider import (
    CANONICAL_GEMINI_MODEL,
    LocalJsonProvider,
    PlanningUnavailable,
    resolve_local_model,
    resolve_local_vision_model,
)


@pytest.mark.parametrize("images", [(), ("data:image/jpeg;base64,ZmFrZQ==",)])
def test_successful_retry_model_survives_cache_replay(tmp_path, monkeypatch, images):
    monkeypatch.setenv("GEMINI_API_KEY", "unit-test-key")
    requested, effective = "gemini-3.5-flash", "gemini-3.7-flash"
    response = MagicMock()
    response.__enter__.return_value = response
    response.read.return_value = json.dumps({"candidates": [{"content": {
        "parts": [{"text": '{"status":"ok"}'}]}}]}).encode()
    failure = urllib.error.HTTPError("https://example.test", 404, "model unavailable", {}, None)
    provider = LocalJsonProvider(tmp_path, model=requested, vision_model=requested)
    with patch("urllib.request.urlopen", side_effect=[failure, response]) as http:
        result = provider.request("provenance", "test", {}, images)
    assert result == {"status": "ok"}
    assert len(http.call_args_list) == 2
    assert effective in http.call_args_list[-1].args[0].full_url
    assert provider.events[-1]["model"] == effective
    assert provider.events[-1]["requested_model"] == requested
    cached = LocalJsonProvider(tmp_path, model=requested, vision_model=requested)
    with patch("urllib.request.urlopen", side_effect=AssertionError("cache must avoid HTTP")):
        assert cached.request("provenance", "test", {}, images) == result
    assert cached.events[-1]["cached"] is True
    assert cached.events[-1]["model"] == effective
    assert cached.events[-1]["requested_model"] == requested
    assert "unit-test-key" not in next(tmp_path.rglob("*.json")).read_text()


@pytest.fixture(autouse=True)
def isolate_model_overrides(monkeypatch):
    for name in ("CREATIVE_BACKEND", "CREATIVE_LOCAL_MODEL", "CREATIVE_LOCAL_VISION_MODEL"):
        monkeypatch.delenv(name, raising=False)
    if os.environ.get("RUN_LIVE_GEMINI_TESTS") != "1":
        monkeypatch.setattr("urllib.request.urlopen", MagicMock(
            side_effect=AssertionError("Unit tests must mock HTTP requests")))


class TestGeminiProvider(unittest.TestCase):
    """Test Gemini cloud provider routing, availability checks, and generation."""

    def test_gemini_model_detection(self):
        """Provider correctly detects Gemini models across various naming conventions."""
        with tempfile.TemporaryDirectory() as tmpdir:
            provider = LocalJsonProvider(tmpdir)
            self.assertTrue(provider._is_gemini("gemini"))
            self.assertTrue(provider._is_gemini("gemini-3.5-flash"))
            self.assertTrue(provider._is_gemini("models/gemini-2.5-flash"))
            self.assertTrue(provider._is_gemini("google/gemini-pro"))
            self.assertFalse(provider._is_gemini("llama3.2"))
            self.assertFalse(provider._is_gemini("moondream"))
            self.assertFalse(provider._is_gemini("Qwen/Qwen2.5-1.5B"))

    def test_clean_model_name(self):
        """Model clean helper normalizes generic 'gemini' to canonical Gemini flash."""
        with tempfile.TemporaryDirectory() as tmpdir:
            provider = LocalJsonProvider(tmpdir)
            self.assertEqual(provider._clean_model_name("gemini"), CANONICAL_GEMINI_MODEL)
            self.assertEqual(provider._clean_model_name("gemini/gemini-3.7-flash"), "gemini-3.7-flash")
            self.assertEqual(provider._clean_model_name("gemini-3.5-flash"), "gemini-3.5-flash")

    def test_gemini_availability_missing_key_raises(self):
        """Missing GEMINI_API_KEY raises PlanningUnavailable with clean fallback message."""
        with tempfile.TemporaryDirectory() as tmpdir:
            provider = LocalJsonProvider(tmpdir, model="gemini-3.5-flash", vision_model="")
            with patch.dict(os.environ, {"GEMINI_API_KEY": "", "GOOGLE_API_KEY": ""}):
                with self.assertRaises(PlanningUnavailable) as ctx:
                    provider.check_availability()
                self.assertIn("GEMINI_API_KEY", str(ctx.exception))
                self.assertIn("Using deterministic V3 fallback", str(ctx.exception))

    def test_gemini_availability_success(self):
        """Successful ping to models list marks provider available."""
        with tempfile.TemporaryDirectory() as tmpdir:
            provider = LocalJsonProvider(tmpdir, model="gemini-3.5-flash", vision_model="")
            mock_resp = MagicMock()
            mock_resp.read.return_value = json.dumps({"models": [{"name": "gemini-3.5-flash"}]}).encode("utf-8")
            mock_resp.__enter__.return_value = mock_resp
            with patch.dict(os.environ, {"GEMINI_API_KEY": "dummy_test_key"}):
                with patch("urllib.request.urlopen", return_value=mock_resp):
                    # Should not raise
                    provider.check_availability()

    def test_gemini_generate_text_mocked(self):
        """Mocked generateContent extracts structured JSON and records gemini backend in events."""
        with tempfile.TemporaryDirectory() as tmpdir:
            provider = LocalJsonProvider(tmpdir, model="gemini-3.5-flash", vision_model="")
            dummy_json = {"status": "ok"}
            mock_resp_body = {
                "candidates": [
                    {
                        "content": {
                            "parts": [{"text": json.dumps(dummy_json)}]
                        }
                    }
                ]
            }
            mock_resp = MagicMock()
            mock_resp.read.return_value = json.dumps(mock_resp_body).encode("utf-8")
            mock_resp.__enter__.return_value = mock_resp

            with patch.dict(os.environ, {"GEMINI_API_KEY": "dummy_test_key"}):
                with patch("urllib.request.urlopen", return_value=mock_resp):
                    result = provider.request("direction", "select emphasis", {"text": "hello world"})
                    self.assertEqual(result.get("status"), "ok")
                    self.assertEqual(len(provider.events), 1)
                    self.assertEqual(provider.events[0]["backend"], "gemini")
                    self.assertFalse(provider.events[0]["cached"])

    def test_auto_cascade_from_unreachable_ollama_to_gemini(self):
        """When model is llama3.2 and Ollama is unreachable, provider auto-cascades to Gemini if key is present."""
        with tempfile.TemporaryDirectory() as tmpdir:
            provider = LocalJsonProvider(tmpdir, model="llama3.2", vision_model="")
            self.assertTrue(provider._is_ollama(provider.model))

            def mock_urlopen(req, timeout=None):
                url = req.full_url if hasattr(req, "full_url") else str(req)
                if "11434" in url:
                    raise urllib.error.URLError("Connection refused")
                # Gemini ping
                resp = MagicMock()
                resp.read.return_value = json.dumps({"models": [{"name": "gemini-3.5-flash"}]}).encode("utf-8")
                resp.__enter__.return_value = resp
                return resp

            with patch.dict(os.environ, {"GEMINI_API_KEY": "dummy_test_key", "CREATIVE_BACKEND": ""}):
                with patch("urllib.request.urlopen", side_effect=mock_urlopen):
                    provider.check_availability()
                    self.assertEqual(provider._active_backend, "gemini")

    @unittest.skipUnless(os.environ.get("RUN_LIVE_GEMINI_TESTS") == "1",
                         "Set RUN_LIVE_GEMINI_TESTS=1 to enable live Gemini integration")
    def test_live_gemini_call_if_key_available(self):
        """If a real GEMINI_API_KEY is present in environment, verify live end-to-end call."""
        api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not api_key:
            self.skipTest("No GEMINI_API_KEY in environment")

        with tempfile.TemporaryDirectory() as tmpdir:
            provider = LocalJsonProvider(tmpdir, model="gemini-3.5-flash", vision_model="", timeout=15)
            provider.check_availability()
            try:
                result = provider.request(
                    "direction",
                    "Return JSON with {'status': 'ok', 'mood': 'energetic'}",
                    {"query": "status_check"},
                )
                self.assertIsInstance(result, dict)
                self.assertEqual(result.get("status"), "ok")
            except PlanningUnavailable as exc:
                self.skipTest(f"Live Gemini API temporarily unavailable/rate limited: {exc}")


@pytest.mark.parametrize("vision", [False, True])
def test_auto_cascade_uses_gemini_model_and_matching_cache(tmp_path, monkeypatch, vision):
    monkeypatch.setenv("GEMINI_API_KEY", "test-only-key")
    provider = LocalJsonProvider(tmp_path, model="llama3.2", vision_model="moondream")
    requests = []

    def respond(req, timeout=None):
        requests.append(req)
        if "11434" in req.full_url:
            raise urllib.error.URLError("offline")
        data = ({"models": []} if req.data is None else
                {"candidates": [{"content": {"parts": [{"text": '{"status": "ok"}'}]}}]})
        return io.BytesIO(json.dumps(data).encode())

    with patch("urllib.request.urlopen", side_effect=respond):
        provider.check_availability()
        images = ["data:image/jpeg;base64,fixture"] if vision else []
        assert provider.request("direction", "JSON", {}, images=images)["status"] == "ok"
        call_count = len(requests)
        assert provider.request("direction", "JSON", {}, images=images)["status"] == "ok"
        assert len(requests) == call_count
    assert requests[-1].full_url.endswith(f"/models/{CANONICAL_GEMINI_MODEL}:generateContent")
    for req in requests[1:]:
        assert "test-only-key" not in req.full_url
        assert req.get_header("X-goog-api-key") == "test-only-key"
    assert all(event["model"] == CANONICAL_GEMINI_MODEL for event in provider.events)
    assert provider.events[-1]["cached"]


@pytest.mark.parametrize("text_model,vision_model,vision,method", [
    ("gemini", "moondream", True, "_generate_vision_ollama"),
    ("gemini", "fixture-local", True, "_generate_vision"),
    ("llama3.2", "gemini", False, "_generate_text_ollama"),
    ("fixture-local", "gemini", True, "_generate_vision_gemini"),
])
def test_mixed_models_keep_their_own_backend(tmp_path, text_model, vision_model, vision, method):
    provider = LocalJsonProvider(tmp_path, model=text_model, vision_model=vision_model)
    with patch.object(provider, method, return_value='{"status": "ok"}') as generate:
        assert provider.request("direction", "JSON", {}, images=["fixture"] if vision else [])["status"] == "ok"
    generate.assert_called_once()


@pytest.mark.parametrize("text_model,vision_model", [("gemini", "moondream"), ("llama3.2", "gemini")])
def test_mixed_availability_checks_ollama_too(tmp_path, monkeypatch, text_model, vision_model):
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("GOOGLE_API_KEY", "")
    provider = LocalJsonProvider(tmp_path, model=text_model, vision_model=vision_model)
    with patch.object(provider, "_check_gemini_availability"), \
         patch("urllib.request.urlopen", side_effect=urllib.error.URLError("offline")) as request:
        with pytest.raises(PlanningUnavailable, match="Ollama"):
            provider.check_availability()
    request.assert_called_once()


@pytest.mark.parametrize("name", ["google/gemini-pro", "models/gemini-pro", "gemini/gemini-pro"])
def test_gemini_model_aliases_are_normalized(name):
    assert LocalJsonProvider._clean_model_name(name) == "gemini-pro"


def test_google_transformers_model_is_not_routed_to_gemini():
    assert not LocalJsonProvider._is_gemini("google/gemma-2-2b-it")


def test_gemini_availability_respects_overall_deadline(tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-only-key")
    provider = LocalJsonProvider(tmp_path, model="gemini", vision_model="", timeout=10)
    monkeypatch.setattr("time.monotonic", lambda: 10.)
    provider.deadline = 10.25
    with patch("urllib.request.urlopen", return_value=io.BytesIO(b'{"models": []}')) as request:
        provider.check_availability()
    assert request.call_args.kwargs["timeout"] == .25


def test_explicit_ollama_backend_does_not_cascade(tmp_path, monkeypatch):
    monkeypatch.setenv("CREATIVE_BACKEND", "ollama")
    monkeypatch.setenv("GEMINI_API_KEY", "test-only-key")
    provider = LocalJsonProvider(tmp_path, model="llama3.2", vision_model="")
    with patch("urllib.request.urlopen", side_effect=urllib.error.URLError("offline")) as request:
        with pytest.raises(PlanningUnavailable, match="Ollama"):
            provider.check_availability()
    request.assert_called_once()


def test_cloud_cascade_preserves_explicit_transformers_vision(tmp_path):
    provider = LocalJsonProvider(tmp_path, model="llama3.2", vision_model="fixture-local")
    provider._active_backend = "gemini"
    with patch.object(provider, "_generate_vision", return_value='{"status": "ok"}') as generate:
        assert provider.request("direction", "JSON", {}, images=["fixture"])["status"] == "ok"
    generate.assert_called_once()
    assert provider.events[0]["backend"] == "local"
    assert provider.events[0]["model"] == "fixture-local"


def test_dotenv_is_read_by_the_provider_not_by_building_a_config(tmp_path, monkeypatch):
    from pathlib import Path
    from magic_hour_subtitles.core.models import LayoutConfig, PipelineConfig, StyleConfig
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text("CREATIVE_LOCAL_MODEL=from-dotenv", encoding="utf-8")
    config = PipelineConfig(Path("in.mp4"), Path("out.mp4"), StyleConfig(), LayoutConfig())
    assert config.creative_local_model == "llama3.2"
    assert "CREATIVE_LOCAL_MODEL" not in os.environ
    try:
        assert LocalJsonProvider(tmp_path).model == "from-dotenv"
    finally:
        os.environ.pop("CREATIVE_LOCAL_MODEL", None)


if __name__ == "__main__":
    unittest.main()
