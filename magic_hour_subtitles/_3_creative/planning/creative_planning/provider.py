"""Local and cloud JSON inference with bounded requests and atomic caching."""
import base64
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile
import time
from io import BytesIO

def load_env_defaults():
    """Fill unset environment variables from a local .env (CLI start and model resolution)."""
    for candidate in (Path(".env"), Path(__file__).resolve().parents[4] / ".env"):
        if candidate.is_file():
            try:
                for line in candidate.read_text(encoding="utf-8").splitlines():
                    line = line.strip()
                    if line and not line.startswith("#") and "=" in line:
                        k, v = line.split("=", 1)
                        k = k.strip()
                        v = v.strip().strip("'\"")
                        if k and k not in os.environ:
                            os.environ[k] = v
            except OSError:
                pass


from .contracts import VERSION
from ...typography.typography import FONT_REGISTRY


class PlanningUnavailable(RuntimeError):
    pass


def _json_object(text):
    """Extract the first complete JSON object from ordinary model output."""
    decoder = json.JSONDecoder()
    for index, character in enumerate(text):
        if character != "{":
            continue
        try:
            value, _ = decoder.raw_decode(text[index:])
        except ValueError:
            continue
        if isinstance(value, dict):
            return value
    raise PlanningUnavailable("Local model did not return a JSON object")


CANONICAL_LOCAL_MODEL = "llama3.2"
CANONICAL_LOCAL_VISION_MODEL = "moondream"
CANONICAL_GEMINI_MODEL = "gemini-3.5-flash"
GEMINI_FALLBACK_MODELS = ("gemini-3.5-flash", "gemini-3.7-flash", "gemini-2.5-flash", "gemini-flash-latest")


def resolve_local_model(model: str | None) -> str:
    """Resolve text model: explicit config/CLI override -> environment override -> canonical default."""
    load_env_defaults()
    if model is not None:
        return model
    env = os.environ.get("CREATIVE_LOCAL_MODEL")
    if env:
        return env
    backend = os.environ.get("CREATIVE_BACKEND")
    if backend == "gemini":
        return CANONICAL_GEMINI_MODEL
    return CANONICAL_LOCAL_MODEL


def resolve_local_vision_model(vision_model: str | None) -> str:
    """Resolve vision model: explicit config/CLI override -> environment override -> canonical default.

    An explicit empty string ("") indicates vision is explicitly disabled.
    """
    load_env_defaults()
    if vision_model is not None:
        return vision_model
    env = os.environ.get("CREATIVE_LOCAL_VISION_MODEL")
    if env is not None:
        return env
    backend = os.environ.get("CREATIVE_BACKEND")
    if backend == "gemini":
        return CANONICAL_GEMINI_MODEL
    return CANONICAL_LOCAL_VISION_MODEL


class LocalJsonProvider:
    """Lazy inference for text planning and optional frame review."""

    DEFAULT_MODEL = CANONICAL_LOCAL_MODEL
    DEFAULT_VISION_MODEL = CANONICAL_LOCAL_VISION_MODEL

    def __init__(self, cache_dir, *, model=None, vision_model=None, timeout=180):
        self.model = resolve_local_model(model)
        self.vision_model = resolve_local_vision_model(vision_model)
        self.timeout = float(timeout)
        if not math.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError("Provider timeout must be a positive finite number")
        self.cache_dir = Path(cache_dir)
        self.events = []
        self.deadline = time.monotonic() + 1800
        self._text_runtime = None
        self._vision_runtime = None
        self._request_deadline = None
        # A fallback applies only to Ollama models. Explicit text and vision
        # choices retain independent routing, including mixed local/cloud jobs.
        self._active_backend = None

    def _remaining_time(self):
        now = time.monotonic()
        deadline = min(self.deadline, self._request_deadline or now + self.timeout)
        remaining = deadline - now
        if remaining <= 0:
            raise PlanningUnavailable("Local creative inference time budget exhausted")
        return remaining

    @staticmethod
    def _is_gemini(model_name: str | None) -> bool:
        if not model_name:
            return False
        if os.environ.get("CREATIVE_BACKEND") == "gemini":
            return True
        if os.environ.get("CREATIVE_BACKEND") in ("ollama", "transformers", "local", "hf"):
            return False
        name_lower = model_name.lower()
        if name_lower.startswith(("gemini", "google/gemini", "models/gemini")):
            return True
        return False

    @staticmethod
    def _is_ollama(model_name: str | None) -> bool:
        if not model_name:
            return False
        if os.environ.get("CREATIVE_BACKEND") == "gemini":
            return False
        if os.environ.get("CREATIVE_BACKEND") == "ollama":
            return True
        if os.environ.get("CREATIVE_BACKEND") in ("transformers", "local", "hf"):
            return False
        if model_name.startswith("ollama/") or model_name.startswith("ollama:"):
            return True
        known_ollama = {
            "llama3.2", "llama3.2:latest", "llama3.2:1b", "llama3.2:3b",
            "moondream", "moondream:latest",
            "llama3", "llama3:latest", "llama3:8b",
            "llava", "llava:latest", "llava:7b", "llava-llama3", "llava-llama3:latest",
            "mistral", "mistral:latest", "phi3", "gemma2",
        }
        name_lower = model_name.lower()
        if name_lower in known_ollama:
            return True
        base_name = name_lower.split(":")[0]
        return base_name in {"llama3.2", "moondream", "llama3", "llava", "mistral", "phi3", "gemma2"}

    @staticmethod
    def _clean_model_name(model_name: str) -> str:
        if not model_name:
            return ""
        if model_name.startswith("ollama/"):
            return model_name[len("ollama/"):]
        if model_name.startswith("ollama:"):
            return model_name[len("ollama:"):]
        if model_name.startswith("gemini/"):
            return model_name[len("gemini/"):]
        if model_name.startswith(("google/gemini", "models/gemini")):
            return model_name.split("/", 1)[1]
        if model_name.lower() in ("gemini", "gemini-flash"):
            return CANONICAL_GEMINI_MODEL
        return model_name

    def _backend_and_model(self, model):
        if self._is_gemini(model):
            clean = self._clean_model_name(model)
            return "gemini", clean if clean.startswith("gemini") else CANONICAL_GEMINI_MODEL
        if self._is_ollama(model):
            if self._active_backend == "gemini":
                return "gemini", CANONICAL_GEMINI_MODEL
            return "ollama", self._clean_model_name(model)
        return "transformers-local", model

    def _cache_path(self, stage, instruction, payload, images):
        backend, target_model = self._backend_and_model(self.vision_model if images else self.model)
        material = json.dumps(
            dict(version=VERSION, backend=backend, model=target_model,
                 vision_transport=("completion-v1" if images and self._clean_model_name(target_model or "").split(":")[0] == "moondream" else "chat"),
                 stage=stage, instruction=instruction, payload=payload, images=list(images)),
            sort_keys=True,
        )
        if stage == "review":
            # Prior cache entries may contain approvals manufactured from parse
            # failures. Keep persisted plan versions and other stage caches intact.
            material += "\nstrict-review-json"
        if backend == "gemini":
            # Earlier entries omitted the successful retry model. Do not replay
            # them as though they came from the originally requested model.
            material += "\ngemini-provenance-v1:" + json.dumps(GEMINI_FALLBACK_MODELS)
        return self.cache_dir / stage / f"{hashlib.sha256(material.encode()).hexdigest()}.json"

    @staticmethod
    def _constrain_result(stage, result, payload):
        """Apply simple cardinality limits before the strict domain parser."""
        if stage == "review":
            ids = payload.get("caption_ids", [])
            flagged = result.get("flagged")
            if not isinstance(flagged, list) or any(type(i) is not int or i not in ids for i in flagged):
                raise PlanningUnavailable("Review must return valid supplied caption IDs in flagged")
        if stage in ("captions", "repair"):
            direction = payload.get("direction", {}) if isinstance(payload, dict) else {}
            fonts = direction.get("fonts", [])
            palette = direction.get("palette", [])
            anchors = payload.get("allowed_anchors", [])
            evidence_ids = {item.get("frame_id") for item in payload.get("observations", [])
                            if isinstance(item, dict)}
            captions_map = {c["caption_id"]: c for c in payload.get("captions", [])
                            if isinstance(c, dict) and "caption_id" in c} if isinstance(payload, dict) else {}
            rows = result.get("treatments", [])
            if not isinstance(rows, list) or (not rows and isinstance(result, dict) and "caption_id" in result):
                if isinstance(result, dict) and "caption_id" in result:
                    rows = [result]
                else:
                    return result
            constrained = []
            for source in rows[:24]:
                if not isinstance(source, dict):
                    continue
                row = dict(source)
                cid = row.get("caption_id")
                cap = captions_map.get(cid)
                word_count = cap.get("word_count") if cap and "word_count" in cap else (len(cap.get("words", [])) if cap else 0)
                norm_actions = []

                if "emphasis" not in row and "emphasize" in row:
                    row["emphasis"] = row["emphasize"]
                    norm_actions.append("rename_emphasize")

                raw_span = row.get("emphasis")
                if word_count > 0 and isinstance(raw_span, (list, tuple)) and raw_span:
                    valid_indices = [int(i) for i in raw_span
                                     if (isinstance(i, int) or (isinstance(i, str) and i.isdigit()))
                                     and 0 <= int(i) < word_count]
                    if valid_indices:
                        first_i = valid_indices[0]
                        span_len = min(len(valid_indices), 3, word_count - first_i)
                        new_span = list(range(first_i, first_i + span_len))
                        if new_span != list(raw_span):
                            norm_actions.append("reconcile_emphasis_span")
                        row["emphasis"] = new_span
                    else:
                        norm_actions.append("empty_invalid_emphasis_span")
                        row["emphasis"] = []
                elif word_count > 0 and raw_span is not None and raw_span != []:
                    norm_actions.append("reset_invalid_emphasis")
                    row["emphasis"] = []

                lines = row.get("lines")
                if isinstance(lines, list):
                    repaired_lines = []
                    clean_lines = [dict(l) for l in lines if isinstance(l, dict)]
                    if clean_lines and word_count > 0:
                        clean_lines = clean_lines[:2]
                        if len(clean_lines) == 1:
                            if clean_lines[0].get("word_start") != 0 or clean_lines[0].get("word_end") != word_count:
                                norm_actions.append("reconcile_line_bounds")
                            clean_lines[0]["word_start"] = 0
                            clean_lines[0]["word_end"] = word_count
                        else:
                            raw_end = clean_lines[0].get("word_end")
                            raw_start = clean_lines[1].get("word_start")
                            if isinstance(raw_end, int) and 1 <= raw_end < word_count:
                                split = raw_end
                            elif isinstance(raw_start, int) and 1 <= raw_start < word_count:
                                split = raw_start
                            else:
                                split = max(1, word_count // 2)
                            if (clean_lines[0].get("word_start") != 0 or clean_lines[0].get("word_end") != split
                                    or clean_lines[1].get("word_start") != split or clean_lines[1].get("word_end") != word_count):
                                norm_actions.append("reconcile_line_bounds")
                            clean_lines[0]["word_start"] = 0
                            clean_lines[0]["word_end"] = split
                            clean_lines[1]["word_start"] = split
                            clean_lines[1]["word_end"] = word_count
                    for source_line in clean_lines or lines:
                        if not isinstance(source_line, dict):
                            repaired_lines.append(source_line)
                            continue
                        line = dict(source_line)
                        for role_name, default in (("primary", 0), ("keyword", 1)):
                            if line.get(role_name + "_font") not in fonts and fonts:
                                line[role_name + "_font"] = fonts[min(default, len(fonts)-1)]
                                norm_actions.append(f"font_fallback_to_direction_{role_name}")
                            if line.get(role_name + "_color") not in palette and palette:
                                line[role_name + "_color"] = palette[min(default, len(palette)-1)]
                                norm_actions.append(f"color_fallback_to_direction_{role_name}")
                            if role_name + "_scale" not in line or line.get(role_name + "_scale") is None:
                                line[role_name + "_scale"] = 1.0
                                norm_actions.append(f"default_{role_name}_scale")
                        if isinstance(line.get("alignment"), str):
                            lower_al = line["alignment"].lower().strip()
                            if lower_al != line["alignment"]:
                                norm_actions.append("normalize_alignment")
                            line["alignment"] = lower_al
                        if "alignment" not in line or line.get("alignment") not in ("left", "center", "right"):
                            line["alignment"] = "center"
                            norm_actions.append("default_alignment")
                        repaired_lines.append(line)
                    row["lines"] = repaired_lines

                # Parse and enforce explicit visual roles (SUPPORT, EMPHASIS, HERO)
                role_raw = row.get("role")
                if isinstance(role_raw, str) and role_raw.upper() in ("SUPPORT", "EMPHASIS", "HERO"):
                    vis_role = role_raw.upper()
                else:
                    k_scale = max((l.get("keyword_scale", 1.0) for l in (row.get("lines") or []) if isinstance(l, dict)), default=1.0)
                    has_emp = bool(row.get("emphasis"))
                    anim = row.get("animation", "none")
                    if k_scale >= 1.25 or (has_emp and anim == "emphasis" and k_scale >= 1.2):
                        vis_role = "HERO"
                    elif has_emp or anim in ("emphasis", "subtle") or k_scale > 1.05:
                        vis_role = "EMPHASIS"
                    else:
                        vis_role = "SUPPORT"
                row["role"] = vis_role

                # Enforce role-based typography, color restraint, and scale bounds
                if isinstance(row.get("lines"), list):
                    for line in row["lines"]:
                        if not isinstance(line, dict):
                            continue
                        if vis_role == "SUPPORT":
                            if palette and line.get("primary_color") != palette[0]:
                                line["primary_color"] = palette[0]
                                norm_actions.append("enforce_support_primary_color")
                            if not row.get("emphasis"):
                                if palette and line.get("keyword_color") != palette[0]:
                                    line["keyword_color"] = palette[0]
                                if fonts and line.get("keyword_font") != line.get("primary_font"):
                                    line["keyword_font"] = line.get("primary_font", fonts[0])
                            ps = line.get("primary_scale", 1.0)
                            if isinstance(ps, (int, float)) and (ps > 1.05 or ps < 0.95):
                                line["primary_scale"] = 1.0
                                norm_actions.append("enforce_support_scale")
                            ks = line.get("keyword_scale", 1.0)
                            if isinstance(ks, (int, float)) and ks > 1.05:
                                line["keyword_scale"] = 1.0
                                norm_actions.append("enforce_support_scale")
                        elif vis_role == "EMPHASIS":
                            if palette and line.get("primary_color") != palette[0]:
                                line["primary_color"] = palette[0]
                            if len(palette) >= 2 and line.get("keyword_color") not in palette:
                                line["keyword_color"] = palette[1]
                            ps = line.get("primary_scale", 1.0)
                            if isinstance(ps, (int, float)) and (ps > 1.05 or ps < 0.95):
                                line["primary_scale"] = 1.0
                            ks = line.get("keyword_scale", 1.15)
                            if isinstance(ks, (int, float)) and ks > 1.20:
                                line["keyword_scale"] = 1.20
                                norm_actions.append("clamp_emphasis_scale")
                            elif isinstance(ks, (int, float)) and ks < 1.05:
                                line["keyword_scale"] = 1.12
                        elif vis_role == "HERO":
                            if palette and line.get("primary_color") != palette[0]:
                                line["primary_color"] = palette[0]
                            if len(palette) >= 2 and line.get("keyword_color") not in palette:
                                line["keyword_color"] = palette[1]
                            ps = line.get("primary_scale", 1.0)
                            if isinstance(ps, (int, float)) and (ps > 1.05 or ps < 0.95):
                                line["primary_scale"] = 1.0
                            ks = line.get("keyword_scale", 1.25)
                            if isinstance(ks, (int, float)) and ks > 1.35:
                                line["keyword_scale"] = 1.35
                                norm_actions.append("clamp_hero_scale")
                            elif isinstance(ks, (int, float)) and ks < 1.15:
                                line["keyword_scale"] = 1.25

                if vis_role == "SUPPORT" and row.get("animation") == "emphasis":
                    row["animation"] = "subtle"
                    norm_actions.append("demote_support_animation")

                # Never normalize a forbidden top anchor into an accepted request.
                if "anchor" not in row and anchors:
                    row["anchor"] = anchors[0]
                    norm_actions.append("default_anchor")

                # Anchor stability across consecutive captions
                if constrained and "anchor" in row:
                    prev_row = constrained[-1]
                    prev_cid = prev_row.get("caption_id")
                    if prev_cid == cid - 1 and prev_row.get("anchor") in ("center", "bottom-center-safe"):
                        if row.get("anchor") in ("center", "bottom-center-safe") and row["anchor"] != prev_row["anchor"]:
                            row["anchor"] = prev_row["anchor"]
                            norm_actions.append("stabilize_anchor_to_previous")

                if row.get("animation") not in ("none", "subtle", "emphasis"):
                    row["animation"] = "subtle"
                    norm_actions.append("default_animation")
                if "uppercase" not in row or type(row.get("uppercase")) is not bool:
                    row["uppercase"] = False
                    norm_actions.append("default_uppercase")
                row.setdefault("emphasis", [])
                evidence = row.get("evidence", [])
                if isinstance(evidence, list):
                    filtered_ev = [int(value) for value in evidence
                                   if (isinstance(value, int) or isinstance(value, str) and value.isdigit())
                                   and int(value) in evidence_ids]
                    if len(filtered_ev) != len(evidence):
                        norm_actions.append("filter_evidence")
                    row["evidence"] = filtered_ev
                if norm_actions:
                    row["_normalized"] = True
                    row["_normalization_actions"] = norm_actions
                else:
                    row["_normalized"] = False
                    row["_normalization_actions"] = []
                constrained.append(row)
            return dict(result, treatments=constrained)
        if stage == "vision":
            if isinstance(result, list):
                result = {"observations": result}
            elif isinstance(result, dict) and "observations" not in result:
                if "frame_id" in result or "description" in result:
                    result = {"observations": [result]}
            if isinstance(result, dict) and "observations" in result:
                obs = result.get("observations")
                if isinstance(obs, list):
                    clean_obs = []
                    for item in obs:
                        if not isinstance(item, dict):
                            continue
                        row = dict(item)
                        fid = row.get("frame_id")
                        if isinstance(fid, str) and fid.isdigit():
                            row["frame_id"] = int(fid)
                        elif isinstance(fid, float):
                            row["frame_id"] = int(fid)
                        desc = row.get("description")
                        if not isinstance(desc, str) or not desc.strip():
                            row["description"] = "Video scene visual content"
                        elif (
                            desc.strip().startswith(("{", "["))
                            or '"frame_id"' in desc
                            or "SOURCE DATA" in desc
                            or "observations" in desc
                        ):
                            row["description"] = "Video scene visual content"
                        else:
                            row["description"] = desc.strip()[:300]
                        clean_obs.append(row)
                    return dict(result, observations=clean_obs)
            return result
        if stage != "direction":
            return result
        available = payload.get("fonts", {}) if isinstance(payload, dict) else {}
        name_to_key = {v.lower(): k for k, v in available.items()} if isinstance(available, dict) else {}
        fonts = []
        for value in result.get("fonts", []):
            resolved_key = (
                value
                if value in available
                else (
                    value
                    if (value in FONT_REGISTRY and FONT_REGISTRY[value].path.is_file())
                    else name_to_key.get(str(value).lower())
                )
            )
            if resolved_key and resolved_key not in fonts:
                fonts.append(resolved_key)
            if len(fonts) == 3:
                break
        if not fonts:
            fonts = list(available)[:3]
        palette = []
        for value in result.get("palette", []):
            if isinstance(value, str):
                cleaned_val = value.strip().upper()
                if re.fullmatch(r"#[0-9A-F]{6}", cleaned_val) and cleaned_val not in palette:
                    palette.append(cleaned_val)
            if len(palette) == 4:
                break
        if not palette:
            palette = ["#FFFFFF", "#FFD700"]
        mood = result.get("mood")
        if not isinstance(mood, str) or not mood.strip():
            mood = "balanced motion typography"
        else:
            mood = mood.strip()[:160]
        return dict(result, fonts=fonts, palette=palette, mood=mood)

    @staticmethod
    def _write_cache(path, result):
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as handle:
            json.dump(result, handle)
            temporary = Path(handle.name)
        temporary.replace(path)

    @staticmethod
    def _from_pretrained(factory, model_name):
        """Prefer cached files and contact the model hub only on a cache miss."""
        model_path = Path(model_name)
        if not model_path.exists():
            from huggingface_hub import snapshot_download
            from requests import RequestException
            download_options = {"ignore_patterns": ["onnx/*", "*.onnx", "*.tflite", "*.gguf"]}
            try:
                model_path = Path(snapshot_download(model_name, local_files_only=True, **download_options))
            except OSError as local_error:
                try:
                    model_path = Path(snapshot_download(model_name, **download_options))
                except (OSError, RequestException):
                    raise OSError(f"Model files unavailable: {model_name}") from local_error
        try:
            return factory.from_pretrained(model_path, local_files_only=True)
        except (OSError, ValueError) as exc:
            raise OSError(f"Model files cannot be loaded: {model_name}") from exc

    def _load_text(self):
        if self._text_runtime is None:
            try:
                import torch
                from transformers import AutoModelForCausalLM, AutoTokenizer
                tokenizer = self._from_pretrained(AutoTokenizer, self.model)
                model = self._from_pretrained(AutoModelForCausalLM, self.model)
                if torch.cuda.is_available():
                    model = model.to(device="cuda", dtype=torch.float16)
                model.eval()
                self._text_runtime = tokenizer, model
            except (ImportError, OSError, RuntimeError, ValueError) as exc:
                raise PlanningUnavailable(f"Local text model unavailable: {self.model}") from exc
        return self._text_runtime

    def _load_vision(self):
        if self._vision_runtime is None:
            try:
                import torch
                from transformers import AutoModelForImageTextToText, AutoProcessor
                processor = self._from_pretrained(AutoProcessor, self.vision_model)
                model = self._from_pretrained(AutoModelForImageTextToText, self.vision_model)
                if torch.cuda.is_available():
                    model = model.to(device="cuda", dtype=torch.float16)
                model.eval()
                self._vision_runtime = processor, model
            except (ImportError, OSError, RuntimeError, ValueError) as exc:
                raise PlanningUnavailable(f"Local vision model unavailable: {self.vision_model}") from exc
        return self._vision_runtime

    @staticmethod
    def _decode_images(images):
        from PIL import Image
        decoded = []
        for value in images:
            try:
                _, encoded = value.split(",", 1)
                decoded.append(Image.open(BytesIO(base64.b64decode(encoded))).convert("RGB"))
            except (ValueError, OSError) as exc:
                raise PlanningUnavailable("Invalid local vision image payload") from exc
        return decoded

    def _generate_text(self, instruction, payload, max_new_tokens=2048):
        import torch
        tokenizer, model = self._load_text()
        messages = [
            {"role": "system", "content": instruction},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt")
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
        with torch.inference_mode():
            output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                    temperature=None, top_p=None, top_k=None,
                                    max_time=self._remaining_time())
        generated = output[0, inputs["input_ids"].shape[1]:]
        return tokenizer.decode(generated, skip_special_tokens=True)

    def _generate_vision(self, instruction, payload, images, *, max_new_tokens=768):
        import torch
        processor, model = self._load_vision()
        decoded = self._decode_images(images)
        content = [{"type": "image"} for _ in decoded]
        content.append({"type": "text", "text": instruction + "\nSOURCE DATA:\n" + json.dumps(payload, ensure_ascii=False)})
        messages = [{"role": "user", "content": content}]
        prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
        inputs = processor(text=prompt, images=decoded, return_tensors="pt")
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
        with torch.inference_mode():
            output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                    temperature=None, top_p=None, top_k=None,
                                    max_time=self._remaining_time())
        generated = output[0, inputs["input_ids"].shape[1]:]
        return processor.decode(generated, skip_special_tokens=True)

    def _check_gemini_availability(self) -> None:
        import urllib.request
        import urllib.error
        api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not api_key:
            raise PlanningUnavailable(
                "Gemini Creative Planning unavailable: GEMINI_API_KEY or GOOGLE_API_KEY is not set. "
                "Using deterministic V3 fallback."
            )
        ping_url = "https://generativelanguage.googleapis.com/v1beta/models"
        try:
            req = urllib.request.Request(ping_url, headers={"Accept": "application/json", "x-goog-api-key": api_key})
            with urllib.request.urlopen(req, timeout=min(2.0, self._remaining_time())) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                if "models" not in data:
                    raise PlanningUnavailable(
                        "Gemini Creative Planning unavailable: API response missing models. "
                        "Using deterministic V3 fallback."
                    )
        except Exception as exc:
            raise PlanningUnavailable(
                f"Gemini Creative Planning unavailable: API connection failed: {exc}. "
                "Using deterministic V3 fallback."
            ) from exc

    def _generate_text_gemini(self, instruction, payload, max_new_tokens=4096):
        import urllib.request
        import urllib.error
        api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not api_key:
            raise PlanningUnavailable("GEMINI_API_KEY or GOOGLE_API_KEY not set")

        _, target_model = self._backend_and_model(self.model)
        models_to_try = [target_model]
        for fb in GEMINI_FALLBACK_MODELS:
            if fb not in models_to_try:
                models_to_try.append(fb)

        user_content = json.dumps(payload, ensure_ascii=False)
        req_body = {
            "contents": [
                {
                    "parts": [
                        {"text": f"{instruction}\n\nINPUT DATA:\n{user_content}"}
                    ]
                }
            ],
            "generationConfig": {
                "responseMimeType": "application/json",
                "temperature": 0.0,
                "maxOutputTokens": max_new_tokens,
            }
        }
        data = json.dumps(req_body).encode("utf-8")

        last_error = None
        for m in models_to_try:
            model_path = m if m.startswith("models/") else f"models/{m}"
            url = f"https://generativelanguage.googleapis.com/v1beta/{model_path}:generateContent"
            headers = {"Content-Type": "application/json", "x-goog-api-key": api_key}
            req = urllib.request.Request(url, data=data, headers=headers)
            attempt_timeout = min(8.0, self._remaining_time())
            try:
                with urllib.request.urlopen(req, timeout=attempt_timeout) as response:
                    raw = json.loads(response.read().decode("utf-8"))
                    candidates = raw.get("candidates", [])
                    if not candidates:
                        raise PlanningUnavailable(f"Gemini returned empty candidates: {raw}")
                    parts = candidates[0].get("content", {}).get("parts", [])
                    if not parts or "text" not in parts[0]:
                        raise PlanningUnavailable(f"Gemini returned invalid part schema: {raw}")
                    self._stage_stats["model"] = m
                    return parts[0]["text"]
            except urllib.error.HTTPError as exc:
                last_error = exc
                if exc.code in (404, 503, 429) and m != models_to_try[-1]:
                    continue
                raise PlanningUnavailable(f"Gemini text generation failed ({exc.code}): {exc}") from exc
            except Exception as exc:
                last_error = exc
                if m != models_to_try[-1]:
                    continue
                raise PlanningUnavailable(f"Gemini text generation failed: {exc}") from exc

        raise PlanningUnavailable(f"All Gemini model candidates failed. Last error: {last_error}")

    def _generate_vision_gemini(self, instruction, payload, images, *, max_new_tokens=1024):
        import urllib.request
        import urllib.error
        api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not api_key:
            raise PlanningUnavailable("GEMINI_API_KEY or GOOGLE_API_KEY not set")

        _, target_model = self._backend_and_model(self.vision_model or self.model)
        models_to_try = [target_model]
        for fb in GEMINI_FALLBACK_MODELS:
            if fb not in models_to_try:
                models_to_try.append(fb)

        parts = []
        for img_val in images:
            if "," in img_val:
                mime_part, b64_data = img_val.split(",", 1)
                mime = mime_part.split(";")[0].replace("data:", "") or "image/jpeg"
            else:
                mime = "image/jpeg"
                b64_data = img_val
            parts.append({
                "inlineData": {
                    "mimeType": mime,
                    "data": b64_data,
                }
            })
        user_content = json.dumps(payload, ensure_ascii=False)
        parts.append({"text": f"{instruction}\n\nINPUT DATA:\n{user_content}"})

        req_body = {
            "contents": [{"parts": parts}],
            "generationConfig": {
                "responseMimeType": "application/json",
                "temperature": 0.0,
                "maxOutputTokens": max_new_tokens,
            }
        }
        data = json.dumps(req_body).encode("utf-8")

        last_error = None
        for m in models_to_try:
            model_path = m if m.startswith("models/") else f"models/{m}"
            url = f"https://generativelanguage.googleapis.com/v1beta/{model_path}:generateContent"
            headers = {"Content-Type": "application/json", "x-goog-api-key": api_key}
            req = urllib.request.Request(url, data=data, headers=headers)
            attempt_timeout = min(8.0, self._remaining_time())
            try:
                with urllib.request.urlopen(req, timeout=attempt_timeout) as response:
                    raw = json.loads(response.read().decode("utf-8"))
                    candidates = raw.get("candidates", [])
                    if not candidates:
                        raise PlanningUnavailable(f"Gemini vision returned empty candidates: {raw}")
                    res_parts = candidates[0].get("content", {}).get("parts", [])
                    if not res_parts or "text" not in res_parts[0]:
                        raise PlanningUnavailable(f"Gemini vision returned invalid part schema: {raw}")
                    self._stage_stats["model"] = m
                    return res_parts[0]["text"]
            except urllib.error.HTTPError as exc:
                last_error = exc
                if exc.code in (404, 503, 429) and m != models_to_try[-1]:
                    continue
                raise PlanningUnavailable(f"Gemini vision generation failed ({exc.code}): {exc}") from exc
            except Exception as exc:
                last_error = exc
                if m != models_to_try[-1]:
                    continue
                raise PlanningUnavailable(f"Gemini vision generation failed: {exc}") from exc

        raise PlanningUnavailable(f"All Gemini vision model candidates failed. Last error: {last_error}")

    def check_availability(self) -> None:
        """Verify availability of Ollama server and required models for any model configured via Ollama.

        Validates text and vision models independently. Uses a bounded timeout (2.0s).
        Fails fast with PlanningUnavailable to route directly to deterministic V3.
        """
        import urllib.request
        is_text_gemini = self._is_gemini(self.model)
        is_vision_enabled = bool(self.vision_model)
        is_vision_gemini = self._is_gemini(self.vision_model) if is_vision_enabled else False

        if is_text_gemini or is_vision_gemini:
            self._check_gemini_availability()

        is_text_ollama = self._is_ollama(self.model)
        is_vision_ollama = self._is_ollama(self.vision_model) if is_vision_enabled else False

        if not is_text_ollama and not is_vision_ollama:
            return

        ollama_url = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
        if not ollama_url.startswith("http"):
            ollama_url = f"http://{ollama_url}"
        tags_url = f"{ollama_url.rstrip('/')}/api/tags"

        try:
            req = urllib.request.Request(tags_url, headers={"Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=min(2.0, self._remaining_time())) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                installed_tags = [m.get("name", "") for m in data.get("models", [])]
        except Exception as exc:
            has_gemini_key = bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))
            backend_env = os.environ.get("CREATIVE_BACKEND")
            if has_gemini_key and backend_env != "ollama":
                try:
                    self._check_gemini_availability()
                    self._active_backend = "gemini"
                    return
                except PlanningUnavailable:
                    pass

            needed = []
            if is_text_ollama:
                needed.append(self.model)
            if is_vision_ollama:
                needed.append(self.vision_model)
            models_str = "/".join(needed)
            raise PlanningUnavailable(
                f"Ollama Creative Planning unavailable for {models_str}. "
                f"Ollama service is not reachable at {ollama_url}: {exc}. "
                "Using deterministic V3 fallback."
            ) from exc

        def _is_model_installed(target: str) -> bool:
            clean = self._clean_model_name(target).lower()
            clean_base = clean.split(":")[0]
            for tag in installed_tags:
                t = tag.lower()
                t_base = t.split(":")[0]
                if t == clean:
                    return True
                if ":" not in clean and t_base == clean:
                    return True
                if ":" not in t and clean_base == t:
                    return True
                if t_base == clean_base:
                    if ":" in clean and t != clean:
                        continue
                    return True
            return False

        if is_text_ollama and not _is_model_installed(self.model):
            has_gemini_key = bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))
            backend_env = os.environ.get("CREATIVE_BACKEND")
            if has_gemini_key and backend_env != "ollama":
                try:
                    self._check_gemini_availability()
                    self._active_backend = "gemini"
                    return
                except PlanningUnavailable:
                    pass
            raise PlanningUnavailable(
                f"Ollama Creative Planning unavailable: text model '{self.model}' not found in Ollama "
                f"(installed: {installed_tags}). Using deterministic V3 fallback."
            )

        if is_vision_ollama and not _is_model_installed(self.vision_model):
            has_gemini_key = bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))
            backend_env = os.environ.get("CREATIVE_BACKEND")
            if has_gemini_key and backend_env != "ollama":
                try:
                    self._check_gemini_availability()
                    self._active_backend = "gemini"
                    return
                except PlanningUnavailable:
                    pass
            raise PlanningUnavailable(
                f"Ollama Creative Planning unavailable: vision model '{self.vision_model}' not found in Ollama "
                f"(installed: {installed_tags}). Using deterministic V3 fallback."
            )

    def _generate_text_ollama(self, instruction, payload, max_new_tokens=4096):
        import urllib.request
        ollama_url = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
        if not ollama_url.startswith("http"):
            ollama_url = f"http://{ollama_url}"
        endpoint = f"{ollama_url.rstrip('/')}/api/chat"
        user_content = json.dumps(payload, ensure_ascii=False)
        req_payload = {
            "model": self._clean_model_name(self.model),
            "messages": [
                {"role": "system", "content": instruction},
                {"role": "user", "content": user_content},
            ],
            "stream": False,
            "format": "json",
            "options": {
                "num_ctx": 4096,
                "temperature": 0.0,
                "num_predict": max_new_tokens,
            },
        }
        data = json.dumps(req_payload).encode("utf-8")
        req = urllib.request.Request(endpoint, data=data, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self._remaining_time()) as response:
                resp_json = json.loads(response.read().decode("utf-8"))
                if hasattr(self, "_stage_stats") and self._stage_stats is not None:
                    self._stage_stats["prompt_chars"] += len(instruction) + len(user_content)
                    self._stage_stats["input_tokens"] += resp_json.get("prompt_eval_count") or 0
                    self._stage_stats["output_tokens"] += resp_json.get("eval_count") or 0
                return resp_json.get("message", {}).get("content", "")
        except Exception as exc:
            raise PlanningUnavailable(
                f"Ollama text generation failed for {self.model}: {exc}. Using deterministic V3 fallback."
            ) from exc

    def _generate_vision_ollama(self, instruction, payload, images, *, max_new_tokens=768):
        import urllib.request
        if len(images) > 2 and isinstance(payload, list) and len(payload) == len(images):
            combined_observations = []
            for offset in range(0, len(images), 2):
                chunk_images = images[offset : offset + 2]
                chunk_payload = payload[offset : offset + 2]
                chunk_text = self._generate_vision_ollama(instruction, chunk_payload, chunk_images, max_new_tokens=max_new_tokens)
                try:
                    chunk_json = _json_object(chunk_text)
                    if isinstance(chunk_json, dict) and "observations" in chunk_json:
                        combined_observations.extend(chunk_json["observations"])
                    elif isinstance(chunk_json, dict) and "frame_id" in chunk_json:
                        combined_observations.append(chunk_json)
                    elif isinstance(chunk_json, list):
                        combined_observations.extend(chunk_json)
                except Exception:
                    pass
            return json.dumps({"observations": combined_observations})
        if len(images) > 2 and isinstance(payload, dict) and "caption_ids" in payload and len(payload["caption_ids"]) == len(images):
            combined_flagged = []
            ids = payload["caption_ids"]
            for offset in range(0, len(images), 2):
                chunk_images = images[offset : offset + 2]
                chunk_payload = dict(payload, caption_ids=ids[offset : offset + 2])
                chunk_text = self._generate_vision_ollama(instruction, chunk_payload, chunk_images, max_new_tokens=max_new_tokens)
                chunk_json = self._constrain_result("review", _json_object(chunk_text), chunk_payload)
                combined_flagged.extend(chunk_json["flagged"])
            return json.dumps({"flagged": combined_flagged})
        ollama_url = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
        if not ollama_url.startswith("http"):
            ollama_url = f"http://{ollama_url}"
        endpoint = f"{ollama_url.rstrip('/')}/api/chat"
        b64_images = [img.split(",", 1)[1] if "," in img else img for img in images]
        if isinstance(payload, list) and all(isinstance(p, dict) and set(p.keys()).issubset({"frame_id", "timestamp"}) for p in payload):
            content = instruction
        else:
            content = instruction + "\nSOURCE DATA:\n" + json.dumps(payload, ensure_ascii=False)
        req_payload = {
            "model": self._clean_model_name(self.vision_model),
            "messages": [
                {
                    "role": "user",
                    "content": content,
                    "images": b64_images,
                },
            ],
            "stream": False,
            "options": {
                "num_ctx": 2048,
                "temperature": 0.0,
                "num_predict": max_new_tokens,
            },
        }
        # Moondream's installed completion template uses .Prompt, not chat
        # roles. Send its image question through the completion endpoint.
        if self._clean_model_name(self.vision_model).split(":")[0] == "moondream":
            endpoint = f"{ollama_url.rstrip('/')}/api/generate"
            req_payload.pop("messages")
            req_payload.update(prompt=content, images=b64_images)
        data = json.dumps(req_payload).encode("utf-8")
        req = urllib.request.Request(endpoint, data=data, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self._remaining_time()) as response:
                resp_json = json.loads(response.read().decode("utf-8"))
                if hasattr(self, "_stage_stats") and self._stage_stats is not None:
                    self._stage_stats["prompt_chars"] += len(content)
                    self._stage_stats["input_tokens"] += resp_json.get("prompt_eval_count") or 0
                    self._stage_stats["output_tokens"] += resp_json.get("eval_count") or 0
                return resp_json.get("response", resp_json.get("message", {}).get("content", ""))
        except Exception as exc:
            raise PlanningUnavailable(
                f"Ollama vision generation failed for {self.vision_model}: {exc}. Using deterministic V3 fallback."
            ) from exc

    def request(self, stage, instruction, payload, images=(), max_tokens=None, **kwargs):
        path = self._cache_path(stage, instruction, payload, images)
        is_vision = bool(images)
        backend, target_model = self._backend_and_model(self.vision_model if is_vision else self.model)
        is_gemini, is_ollama = backend == "gemini", backend == "ollama"
        requested_model = self.vision_model if is_vision else self.model

        captions_count = 0
        if isinstance(payload, dict):
            if "captions" in payload and isinstance(payload["captions"], list):
                captions_count = len(payload["captions"])
            elif "target_ids" in payload and isinstance(payload["target_ids"], list):
                captions_count = len(payload["target_ids"])

        observations_count = 0
        if isinstance(payload, dict):
            if "observations" in payload and isinstance(payload["observations"], list):
                observations_count = len(payload["observations"])
            elif "scene_observations" in payload and isinstance(payload["scene_observations"], list):
                observations_count = len(payload["scene_observations"])

        frames_count = len(images) if images else (len(payload) if stage == "vision" and isinstance(payload, list) else 0)

        if path.is_file():
            try:
                cached = json.loads(path.read_text(encoding="utf-8"))
                effective_model = target_model
                if is_gemini:
                    effective_model = cached["effective_model"]
                    cached = cached["result"]
                    if not isinstance(effective_model, str) or not effective_model:
                        raise ValueError("Cached Gemini result has no model provenance")
                if isinstance(cached, dict):
                    self.events.append(dict(
                        stage=stage,
                        cached=True,
                        backend="gemini" if is_gemini else ("ollama" if is_ollama else "local"),
                        model=effective_model,
                        requested_model=requested_model,
                        elapsed_seconds=0.0,
                        prompt_chars=0,
                        input_tokens=0,
                        output_tokens=0,
                        captions_count=captions_count,
                        frames_count=frames_count,
                        observations_count=observations_count,
                    ))
                    return self._constrain_result(stage, cached, payload)
            except (OSError, ValueError, KeyError, TypeError):
                pass
        if time.monotonic() >= self.deadline:
            raise PlanningUnavailable("Local creative planning time budget exhausted")
        started = time.monotonic()
        self._request_deadline = min(self.deadline, started + self.timeout)
        self._stage_stats = {"prompt_chars": 0, "input_tokens": 0, "output_tokens": 0, "model": target_model}
        try:
            resolved_max_tokens = max_tokens if max_tokens is not None else (256 if stage == "direction" else 4096)
            if is_vision:
                if is_gemini:
                    text = self._generate_vision_gemini(instruction, payload, images,
                                max_new_tokens=resolved_max_tokens if max_tokens is not None else 1024)
                elif is_ollama:
                    text = self._generate_vision_ollama(instruction, payload, images,
                                max_new_tokens=resolved_max_tokens if max_tokens is not None else 768)
                else:
                    text = self._generate_vision(instruction, payload, images,
                                max_new_tokens=resolved_max_tokens if max_tokens is not None else 768)
            else:
                if is_gemini:
                    text = self._generate_text_gemini(instruction, payload, max_new_tokens=resolved_max_tokens)
                elif is_ollama:
                    text = self._generate_text_ollama(instruction, payload, max_new_tokens=resolved_max_tokens)
                else:
                    text = self._generate_text(instruction, payload, max_new_tokens=resolved_max_tokens)
            try:
                # Small VLMs can describe visual facts but cannot reliably emit
                # nested schemas. The text planner structures this source data
                # separately; never manufacture evidence from a parse failure.
                raw_json = ({"description": text.strip()[:1200]} if stage == "palette_observation"
                            else _json_object(text))
            except PlanningUnavailable:
                if stage == "vision":
                    desc = text.strip() or "Visual context frame"
                    if desc.startswith(("{", "[")) or '"frame_id"' in desc or "SOURCE DATA" in desc:
                        desc = "Visual context frame"
                    frames = payload if isinstance(payload, list) else [payload]
                    if len(frames) != 1:
                        raise PlanningUnavailable("Unstructured visual output cannot be assigned to individual scenes")
                    raw_json = {
                        "observations": [
                            {
                                "frame_id": p.get("frame_id", i) if isinstance(p, dict) else i,
                                "description": desc[:300],
                                "protected_regions": []
                            }
                            for i, p in enumerate(frames)
                        ]
                    }
                else:
                    raise
            result = self._constrain_result(stage, raw_json, payload)
            # Also reject overruns during loading/preprocessing or runtimes that
            # cannot stop until their current generation step has finished.
            self._remaining_time()
        except PlanningUnavailable:
            raise
        except (OSError, RuntimeError, ValueError, TypeError, KeyError) as exc:
            raise PlanningUnavailable(f"Local model inference failed: {exc}") from exc
        finally:
            self._request_deadline = None
        effective_model = self._stage_stats["model"]
        self._write_cache(path, dict(effective_model=effective_model, result=result) if is_gemini else result)
        self.events.append(dict(
            stage=stage,
            cached=False,
            backend="gemini" if is_gemini else ("ollama" if is_ollama else "local"),
            model=effective_model,
            requested_model=requested_model,
            elapsed_seconds=round(time.monotonic() - started, 3),
            prompt_chars=self._stage_stats.get("prompt_chars", 0),
            input_tokens=self._stage_stats.get("input_tokens", 0),
            output_tokens=self._stage_stats.get("output_tokens", 0),
            captions_count=captions_count,
            frames_count=frames_count,
            observations_count=observations_count,
        ))
        return result
