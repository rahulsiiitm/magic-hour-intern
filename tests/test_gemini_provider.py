"""Tests for pluggable Gemini cloud creative plan provider."""
import json
import os
import tempfile
import unittest
from unittest.mock import MagicMock, patch
import urllib.error

from magic_hour_subtitles._3_creative.planning.creative_planning.provider import (
    CANONICAL_GEMINI_MODEL,
    LocalJsonProvider,
    PlanningUnavailable,
    resolve_local_model,
    resolve_local_vision_model,
)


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

    def test_live_gemini_call_if_key_available(self):
        """If a real GEMINI_API_KEY is present in environment, verify live end-to-end call."""
        from pathlib import Path
        env_file = Path(__file__).resolve().parent.parent / ".env"
        if env_file.is_file():
            for line in env_file.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    os.environ[k.strip()] = v.strip().strip("'\"")

        api_key = os.environ.get("GEMINI_API_KEY")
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


if __name__ == "__main__":
    unittest.main()
