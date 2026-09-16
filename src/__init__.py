"""Magic Hour Dynamic Subtitles - TikTok-style subtitle generator for video."""

__version__ = "0.1.0"

import sys
import importlib
from importlib.abc import MetaPathFinder, Loader
from importlib.machinery import ModuleSpec

# Legacy module aliases mapping legacy root imports to canonical layer modules
_LEGACY_MODULE_MAP = {
    "src.models": "src.core.models",
    "src.pipeline_support": "src.core.pipeline_support",
    "src.layout": "src._4_layout.layout",
    "src.caption_composition": "src._4_layout.caption_composition",
    "src.renderer": "src._5_render.renderer",
    "src.caption_style_presets": "src._3_creative.style.caption_style_presets",
    "src.creative_style": "src._3_creative.style.creative_style",
    "src.presets": "src._3_creative.style.presets",
    "src.styles": "src._3_creative.style.styles",
    "src.style_library": "src._3_creative.style.style_library",
    "src.style_profiles": "src._3_creative.style.style_profiles",
    "src.style_resolver": "src._3_creative.style.style_resolver",
    "src.style_selector": "src._3_creative.style.style_selector",
    "src.template_registry": "src._3_creative.style.template_registry",
    "src.podcast_short_form": "src._3_creative.style.podcast_short_form",
    "src.display_text": "src._3_creative.typography.display_text",
    "src.font_profiles": "src._3_creative.typography.font_profiles",
    "src.typography": "src._3_creative.typography.typography",
    "src.creative_motion": "src._3_creative.motion.creative_motion",
    "src.creative_intent": "src._3_creative.semantics.creative_intent",
    "src.creative_profile": "src._3_creative.semantics.creative_profile",
    "src.semantic_rules": "src._3_creative.semantics.semantic_rules",
    "src.caption_analysis": "src._3_creative.planning.caption_analysis",
    "src.creative_director": "src._3_creative.planning.creative_director",
    "src.creative_planning": "src._3_creative.planning.creative_planning",
    "src.palette_registry": "src._3_creative.palette.palette_registry",
    "src.placement": "src._3_creative.placement.placement",
    "src.placement_policy": "src._3_creative.placement.placement_policy",
    "src.podcast_placement": "src._3_creative.placement.podcast_placement",
    "src.occlusion": "src._3_creative.placement.occlusion_policy",
    "src.ffmpeg": "src._0_media.ffmpeg",
    "src.compositor": "src._5_render.compositor",
    "src.vision": "src._1_understanding.vision",
    "src.classification_evaluation": "src._1_understanding.classification_evaluation",
    "src.acronyms": "src._2_speech.acronyms",
    "src.chunking_rules": "src._2_speech.chunking_rules",
    "src.caption_chunker": "src._2_speech.caption_chunker",
    "src.caption_chunker_v2": "src._2_speech.caption_chunker_v2",
    "src.transcript_normalizer": "src._2_speech.transcript_normalizer",
    "src.pause_analyzer": "src._2_speech.pause_analyzer",
    "src.understanding": "src._1_understanding",
    "src.understanding.content_classification": "src._1_understanding.content_classification",
    "src.understanding.content_profile": "src._1_understanding.content_profile",
    "src.understanding.semantic_genre": "src._1_understanding.semantic_genre",
    "src.understanding.visual_genre": "src._1_understanding.visual_genre",
    "src.understanding.vision": "src._1_understanding.vision",
    "src.speech": "src._2_speech",
    "src.speech.alignment": "src._2_speech.alignment",
    "src.speech.transcription": "src._2_speech.transcription",
    "src.speech.prosody": "src._2_speech.prosody",
    "src.speech.prominence": "src._2_speech.prominence",
    "src.speech.acronyms": "src._2_speech.acronyms",
    "src.speech.chunking_rules": "src._2_speech.chunking_rules",
    "src.speech.caption_chunker": "src._2_speech.caption_chunker",
    "src.speech.caption_chunker_v2": "src._2_speech.caption_chunker_v2",
    "src.speech.transcript_normalizer": "src._2_speech.transcript_normalizer",
    "src.speech.pause_analyzer": "src._2_speech.pause_analyzer",
}


class _AliasLoader(Loader):
    def __init__(self, target_module):
        self.target_module = target_module

    def create_module(self, spec):
        return self.target_module

    def exec_module(self, module):
        pass


class _LayerAliasFinder(MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname in _LEGACY_MODULE_MAP:
            target_name = _LEGACY_MODULE_MAP[fullname]
            mod = importlib.import_module(target_name)
            sys.modules[fullname] = mod
            return ModuleSpec(fullname, _AliasLoader(mod))
        if fullname.startswith("src.creative_planning."):
            sub = fullname[len("src.creative_planning."):]
            target_name = f"src._3_creative.planning.creative_planning.{sub}"
            mod = importlib.import_module(target_name)
            sys.modules[fullname] = mod
            return ModuleSpec(fullname, _AliasLoader(mod))
        return None


if not any(isinstance(f, _LayerAliasFinder) for f in sys.meta_path):
    sys.meta_path.insert(0, _LayerAliasFinder())


# Canonical layer packages
from . import _0_media, _1_understanding, _2_speech, _3_creative, _4_layout, _5_render, core

# Pre-populate sys.modules with exact module identities so unittest.mock.patch and imports share identity
for _legacy, _target in _LEGACY_MODULE_MAP.items():
    try:
        _mod = importlib.import_module(_target)
        sys.modules[_legacy] = _mod
    except Exception:
        pass

for _sub in ["context", "contracts", "planner", "provider", "rendering", "runtime"]:
    _target = f"src._3_creative.planning.creative_planning.{_sub}"
    _legacy = f"src.creative_planning.{_sub}"
    try:
        _mod = importlib.import_module(_target)
        sys.modules[_legacy] = _mod
    except Exception:
        pass


def __getattr__(name: str):
    fullname = f"src.{name}"
    if fullname in _LEGACY_MODULE_MAP:
        target_name = _LEGACY_MODULE_MAP[fullname]
        mod = importlib.import_module(target_name)
        sys.modules[fullname] = mod
        return mod
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
