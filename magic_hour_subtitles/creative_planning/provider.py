"""Small OpenAI-compatible JSON transport with bounded requests and atomic caching."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from .contracts import VERSION


class PlanningUnavailable(RuntimeError):
    pass


class JsonProvider:
    def __init__(self, cache_dir, *, model=None, vision_model=None, timeout=45):
        self.base = os.environ.get("CREATIVE_API_BASE", "https://api.openai.com/v1").rstrip("/")
        parsed = urlparse(self.base)
        if parsed.scheme != "https" or not parsed.netloc or parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("CREATIVE_API_BASE must be an HTTPS URL without credentials or query")
        self.key = os.environ.get("CREATIVE_API_KEY", "")
        self.model = model or os.environ.get("CREATIVE_MODEL", "")
        self.vision_model = vision_model or os.environ.get("CREATIVE_VISION_MODEL", "")
        self.timeout = timeout
        self.cache_dir = Path(cache_dir)
        self.events = []

    def request(self, stage, instruction, payload, images=()):
        model = self.vision_model if images else self.model
        if not model:
            raise PlanningUnavailable(f"No {'vision ' if images else ''}model configured")
        material = json.dumps(dict(version=VERSION, endpoint=self.base, model=model, stage=stage,
                                   instruction=instruction, payload=payload, images=list(images)), sort_keys=True)
        digest = hashlib.sha256(material.encode()).hexdigest()
        path = self.cache_dir / stage / f"{digest}.json"
        if path.is_file():
            try:
                cached = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(cached, dict):
                    self.events.append(dict(stage=stage, cached=True))
                    return cached
            except (OSError, ValueError):
                pass
        if not self.key:
            raise PlanningUnavailable("CREATIVE_API_KEY is not configured")
        content = [{"type": "text", "text": json.dumps(payload)}]
        content.extend({"type": "image_url", "image_url": {"url": im, "detail": "low"}} for im in images)
        body = dict(model=model, response_format={"type": "json_object"}, max_tokens=6000,
                    messages=[{"role": "system", "content": instruction}, {"role": "user", "content": content}])
        request = Request(self.base + "/chat/completions", data=json.dumps(body).encode(),
                          headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.key}"})
        try:
            with urlopen(request, timeout=self.timeout) as response:
                data = response.read(2_000_001)
            if len(data) > 2_000_000:
                raise PlanningUnavailable("Model response exceeds size budget")
            envelope = json.loads(data)
            choice = envelope["choices"][0]
            if choice.get("finish_reason") != "stop":
                raise PlanningUnavailable("Model response incomplete or refused")
            result = json.loads(choice["message"]["content"])
            if not isinstance(result, dict):
                raise ValueError("Expected JSON object")
        except HTTPError as exc:
            # Never expose provider response bodies, authorization, or URLs.
            raise PlanningUnavailable(f"Creative provider HTTP {exc.code}") from None
        except (URLError, TimeoutError, OSError, ValueError, KeyError, IndexError, TypeError):
            raise PlanningUnavailable("Creative provider unavailable or invalid JSON response") from None
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as handle:
            json.dump(result, handle)
            temporary = Path(handle.name)
        temporary.replace(path)
        self.events.append(dict(stage=stage, cached=False, usage=envelope.get("usage", {})))
        return result
