# Subject-aware palettes and accent styling

This path selects a video-wide accent and strengthens emphasized words. It does
not choose a font family, move captions, or change speech timing.

## Use

`--ai-palette --no-ai-creative` enables bounded subject-aware palette selection
while retaining deterministic caption layout. The Studio's automatic Creative
V2 profile enables it too; its request accepts `ai_palette: false` to disable it.
Full AI creative runs also pass through the palette evidence gate. Saved creative
plan replay makes no new palette calls unless `--ai-palette` is explicitly set.

`--caption-accent-color '#E31B23'` specifies a user preference. This is independent
of brand inference and takes priority over models and presets. The Studio request
accepts the same value as `caption_accent_color`. No brand-to-color lookup or
filename-specific ASUS rule is built in.

NORMAL mode and explicitly selected design systems retain their existing styling.

## Authority and evidence

1. Explicit user accent (no model required).
2. Explicit style preset (preserved).
3. LLM selection from colors measured in sampled video frames.
4. Existing genre/preset accent, with a recorded fallback reason.

The text model identifies a main subject whose name must appear in the transcript.
The palette decision also receives caption phrases, not just a flat transcript.
Representative frames include an early product reveal. Saturated colors are
measured from those frames and offered as labeled candidates. Repeated, dominant
background hues are removed. The vision model can provide color descriptions;
conflicting brand claims and repetitive output are discarded. The text LLM then
chooses one measured candidate or abstains. There is no ASUS-to-red mapping.
This evidence establishes that a color exists in the video, not that every pixel
of that hue belongs to the product. Model confidence is not a calibrated proof
of semantic correctness.

Both models reuse the existing provider and response cache. The palette path
uses the configured local provider and may reuse an already available vision
model; an explicit vision-model override is respected. No model is downloaded
solely by palette selection. Requests have a
45-second timeout and a 180-second stage budget checked before inference; an
in-flight request may extend past that stage budget by up to its timeout. Vision
responses are token-bounded. No additional model downloads are configured here.

The final accent is applied after contextual treatment planning so successful,
rejected and omitted captions do not drift into different palettes. Body text
stays unchanged. The selected chromatic hue is retained while its saturation is
raised and its brightness is brought to full value; these adjustments derive
from the measured LLM-selected color rather than a hardcoded hue. Accent words
also step up one available weight in the same font family. If the bundled family
has no heavier face, a one-pixel expansion using the glyph's own fill provides
the next weight without adding a visible outline. Glows, outlines, and drop
shadows remain disabled; no placement or timing changes are made.

## Diagnostics and limitations

`creative_diagnostics.subject_palette` records subject, accepted/rejected frame
evidence, candidate colors, model/cache events, authority, final accent and fallback
reason. Studio exposes this as `direction.palette_decision` as well.

Color presence cannot prove that the pixels belong to the subject. A limited
local vision model may misdescribe a frame; its descriptions are advisory. If the
LLM abstains or chooses an unmeasured candidate, the genre accent remains.
