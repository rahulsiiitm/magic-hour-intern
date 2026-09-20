"""Speech processing layer (Layer 2 Speech): ASR, alignment, normalization, chunking, and prosody."""

from . import (
    acronyms,
    alignment,
    canonical_speech,
    caption_chunker,
    caption_chunker_v2,
    chunking_rules,
    pause_analyzer,
    prominence,
    prosody,
    transcription,
    transcript_normalizer,
)
from .alignment import align_to_script, align_words
from .canonical_speech import (
    CanonicalSpeechPlan,
    CanonicalWord,
    SpeechProvenance,
    build_canonical_speech_plan,
)
from .caption_chunker import chunk_words, fit_captions_to_line_limit, merge_micro_captions
from .caption_chunker_v2 import phrase_chunk_words
from .pause_analyzer import analyze_speech_pauses, classify_pause
from .prominence import (
    WordProminence,
    WordProsody,
    analyze_word_prominence,
    apply_word_prominence,
    select_caption_prominence,
)
from .prosody import CaptionMotionFactors, ProsodyProfile, compute_motion_factors, extract_audio_prosody
from .transcription import transcribe
from .transcript_normalizer import normalize_transcript_words

__all__ = [
    "CaptionMotionFactors",
    "CanonicalSpeechPlan",
    "CanonicalWord",
    "ProsodyProfile",
    "SpeechProvenance",
    "WordProminence",
    "WordProsody",
    "acronyms",
    "align_to_script",
    "align_words",
    "alignment",
    "analyze_speech_pauses",
    "analyze_word_prominence",
    "apply_word_prominence",
    "build_canonical_speech_plan",
    "canonical_speech",
    "caption_chunker",
    "caption_chunker_v2",
    "chunk_words",
    "chunking_rules",
    "classify_pause",
    "compute_motion_factors",
    "extract_audio_prosody",
    "fit_captions_to_line_limit",
    "merge_micro_captions",
    "normalize_transcript_words",
    "pause_analyzer",
    "phrase_chunk_words",
    "prominence",
    "prosody",
    "select_caption_prominence",
    "transcribe",
    "transcription",
    "transcript_normalizer",
]
