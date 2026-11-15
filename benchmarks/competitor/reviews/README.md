# Evaluation notes

## Conversation and speaker state

Words carry a `speaker_id`: supplied labels, or local voice labels
(`_2_speech/speaker_voices.py`, WeSpeaker) when none are supplied. Caption
blocks end at speaker turns, and character colours join a voice to an
on-screen character where the evidence agrees ([TEMPLATES.md](../../../docs/TEMPLATES.md#sara-tscaps-reference-recreation)).
Face/person evidence itself stays geometric and frame-local/track-local.
This benchmark records speaker evidence as reported and does not infer
identity from appearance.

## Emphasis inspection

Magic Hour currently exposes `primary_span`, `keyword_spans`, `word_roles`, and
`prominence_reasons` in the CreativePlan. Existing prominence combines the
available semantic and acoustic/prosodic evidence through the current Layer 2
and Layer 3 logic; this benchmark reports those fields without changing their
thresholds or decisions.

Ordinary nouns can be emphasized when they satisfy existing lexical/semantic
or acoustic prominence rules. Strong verbs can be missed when their acoustic
evidence is weak or the current semantic candidate rules do not classify them
as a high-value span. The benchmark makes those cases visible for review.

The minimal future experiment is a bounded hybrid signal:

```text
final_emphasis_confidence = f(prosody_confidence, semantic_importance)
```

with deterministic thresholds and a maximum of 0–2 selected words. If an LLM
is tested later, its only input/output responsibility should be identifying
0–2 unusually meaningful words in a caption. It must not control placement,
rendering, fonts, geometry, timing, or CreativePlan authority.

## VEED baseline

VEED is treated as a template-based baseline: transcription, keyword emphasis,
dynamic style templates, and masking/text-behind-person effects may be reviewed
from exports. The benchmark makes no claim that VEED performs real-time
negative-space placement, face/mouth-relative placement, clutter-aware
per-caption relocation, or persistent speaker-specific placement without new
evidence.
