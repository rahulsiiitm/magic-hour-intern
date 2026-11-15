"""Tests for Production Creative Director V2 and Acoustic Prosody Art-Direction."""
from dataclasses import asdict
from pathlib import Path
import numpy as np
import pytest

from magic_hour_subtitles._4_layout.caption_composition import CaptionComposition
from magic_hour_subtitles._3_creative.planning.caption_treatment_director import (
    AnimationProfileId,
    CaptionIntent,
    CaptionTreatmentPlan,
    ColorRole,
    CaptionTreatmentDirector,
    EffectProfileId,
    TypographyRole,
    VideoStyleBible,
    _extract_numeric_spec,
)
from magic_hour_subtitles._4_layout.layout import LayoutEngine
from magic_hour_subtitles.core.models import (
    Caption,
    CaptionPlan,
    CaptionStyle,
    FontRole,
    LayoutConfig,
    Placement,
    SemanticFontRole,
    StyleConfig,
    Tone,
    VideoInfo,
    Word,
)
from magic_hour_subtitles.core.contracts import ContentCategory
from magic_hour_subtitles._2_speech.prosody import (
    CaptionMotionFactors,
    ProsodyProfile,
    compute_motion_factors,
    extract_audio_prosody,
)
from magic_hour_subtitles._2_speech.prominence import WordProminence
from magic_hour_subtitles._3_creative.typography.typography import FONT_REGISTRY, measure_word
from magic_hour_subtitles.core.contracts import CaptionStyleMode


def _word(text: str, start: float, end: float) -> Word:
    return Word(text=text, start=start, end=end)


def _make_plan(words_text: list[str], start: float = 0.0, step: float = 0.5) -> CaptionPlan:
    words = []
    t = start
    for w in words_text:
        words.append(_word(w, t, t + step - 0.05))
        t += step
    cap = Caption(words=words)
    return CaptionPlan(
        caption=cap,
        tone=Tone.NEUTRAL,
        keyword_indices=(),
        style=CaptionStyle(font_color="#FFFFFF", active_color="#FFD700", keyword_color="#FFD700"),
    )


class TestCaptionTreatmentDirector:
    def test_word_prominence_supplies_natural_emphasis(self):
        director = CaptionTreatmentDirector()
        plan = _make_plan(["the", "discipline", "works"])
        bible = director.plan_video(plan.caption.words, ContentCategory.EDUCATIONAL_TUTORIAL)
        prominence = ((
            WordProminence(0, "the", .30, .60, 0.0, .2, SemanticFontRole.BASE),
            WordProminence(
                1, "discipline", .81, .78, .88, .5,
                SemanticFontRole.KEYWORD, selected=True,
            ),
            WordProminence(2, "works", .55, .55, .48, .4, SemanticFontRole.KEYWORD),
        ),)

        treatment = director.plan_captions(
            [plan], bible, word_prominence=prominence,
        )[0]

        assert treatment.emphasis_span == (1,)

    def test_style_bible_generation(self):
        director = CaptionTreatmentDirector()
        words = [_word("hello", 0.0, 1.0)]

        # Podcast
        podcast_bible = director.plan_video(words, ContentCategory.PODCAST_INTERVIEW)
        assert isinstance(podcast_bible, VideoStyleBible)
        assert podcast_bible.primary_font_pairing == "podcast_emotional"
        assert podcast_bible.glow_family == "warm_white"
        assert CaptionComposition.HERO_SECOND_LINE in podcast_bible.allowed_compositions

        # Tech
        tech_bible = director.plan_video(words, ContentCategory.PRODUCT_TECH)
        assert tech_bible.numeric_font == "rajdhani_bold"
        assert tech_bible.glow_family == "crisp_tech_glow"
        assert tech_bible.default_motion_family == "tech_spec"

    def test_numeric_spec_extraction(self):
        idx, spec = _extract_numeric_spec("this is the new 5090 graphics card")
        assert idx is not None
        assert spec == "5090"

        idx, spec = _extract_numeric_spec("featuring a 16 inch oled screen")
        assert idx is not None
        assert "16" in spec

        idx, spec = _extract_numeric_spec("running at 120 hertz refresh rate")
        assert idx is not None
        assert "120" in spec

        idx, spec = _extract_numeric_spec("just a normal day")
        assert idx is None
        assert spec is None

    def test_tech_captions_art_direction(self):
        director = CaptionTreatmentDirector()
        words = [_word("laptop", 0.0, 1.0)]
        bible = director.plan_video(words, ContentCategory.PRODUCT_TECH)

        plans = [
            _make_plan(["so", "this", "is", "a", "quick", "look"]),
            _make_plan(["powered", "by", "an", "rtx", "5090"]),
            _make_plan(["with", "a", "16", "inch", "display"]),
            _make_plan(["and", "it", "feels", "really", "solid"]),
        ]

        treatments = director.plan_captions(plans, bible)
        assert len(treatments) == 4

        # Caption 0: quiet/neutral
        assert treatments[0].intent == CaptionIntent.NEUTRAL_INFORMATION
        assert treatments[0].typography_role == TypographyRole.BASE_ONLY

        # Caption 1: 5090 or RTX spec
        assert treatments[1].intent in (CaptionIntent.NUMERIC_SPEC, CaptionIntent.TECHNICAL_SPEC)
        assert treatments[1].typography_role in (TypographyRole.ACCENT_NUMERIC, TypographyRole.ACCENT_TECHNICAL)
        assert treatments[1].effect_profile == EffectProfileId.CRISP_TECH_GLOW
        assert treatments[1].animation_profile == AnimationProfileId.TECH_SPEC

        # Caption 2: 16 inch numeric spec
        assert treatments[2].intent == CaptionIntent.NUMERIC_SPEC
        assert treatments[2].typography_role == TypographyRole.ACCENT_NUMERIC
        assert treatments[2].emphasis_role == SemanticFontRole.NUMERIC

    def test_podcast_emotional_confession_art_direction(self):
        director = CaptionTreatmentDirector()
        words = [_word("family", 0.0, 1.0)]
        bible = director.plan_video(words, ContentCategory.PODCAST_INTERVIEW)

        plans = [
            _make_plan(["i", "think", "about", "it", "often"]),
            _make_plan(["and", "it", "reminds", "me", "of", "my", "dad"]),
            _make_plan(["just", "a", "distant", "childhood", "memory"]),
            _make_plan(["so", "that", "was", "the", "whole", "story"]),
        ]

        treatments = director.plan_captions(plans, bible)
        assert len(treatments) == 4

        # Caption 1: dad / emotional confession
        assert treatments[1].intent in (CaptionIntent.EMOTIONAL_CONFESSION, CaptionIntent.PERSONAL_MEMORY)
        assert treatments[1].typography_role == TypographyRole.ACCENT_EMOTIONAL
        assert treatments[1].color_role == ColorRole.WARM_WHITE
        assert treatments[1].animation_profile == AnimationProfileId.EMOTIONAL_LAND

        # Caption 2: memory / personal memory
        assert treatments[2].intent in (CaptionIntent.PERSONAL_MEMORY, CaptionIntent.EMOTIONAL_CONFESSION)
        assert treatments[2].typography_role == TypographyRole.ACCENT_EMOTIONAL

    def test_pacing_budget_enforcement(self):
        director = CaptionTreatmentDirector()
        words = [_word("test", 0.0, 1.0)]
        bible = director.plan_video(words, ContentCategory.PODCAST_INTERVIEW)

        # 10 plans all containing emotional words
        plans = [
            _make_plan(["my", "family", "was", "happy"]),
            _make_plan(["my", "brothers", "were", "there"]),
            _make_plan(["my", "dad", "was", "proud"]),
            _make_plan(["my", "mum", "was", "smiling"]),
            _make_plan(["our", "dream", "came", "true"]),
            _make_plan(["a", "great", "memory", "forever"]),
            _make_plan(["full", "of", "deep", "feeling"]),
            _make_plan(["we", "were", "so", "grateful"]),
            _make_plan(["in", "our", "childhood", "home"]),
            _make_plan(["it", "was", "truly", "amazing"]),
        ]

        treatments = director.plan_captions(plans, bible)
        # Verify that pacing budget capped the treated moments so it's not 100% highlighted
        neutral_count = sum(1 for t in treatments if t.intent == CaptionIntent.NEUTRAL_INFORMATION)
        assert neutral_count >= 3, f"Pacing budget should preserve quiet moments, got {neutral_count} neutrals out of 10"

    def test_bounded_prosody_factors(self):
        prof = ProsodyProfile(
            relative_energy=0.8,
            relative_rate=0.5,
            energy_rise=0.6,
            pitch_rise=0.7,
            pitch_confidence=0.9,
            confidence=0.85,
        )
        factors = compute_motion_factors(prof, has_hero=True)
        assert 0.94 <= factors.hero_scale <= 1.06
        assert 0.90 <= factors.glow <= 1.10
        assert 0.90 <= factors.entrance_duration <= 1.10
        assert 0.92 <= factors.reveal_duration <= 1.08
        assert 0.90 <= factors.settle_fraction <= 1.10

    def test_numeric_typography_measure_word(self):
        style = StyleConfig(
            font_path=str(FONT_REGISTRY["space_grotesk_bold"].path),
            editorial_font_path=str(FONT_REGISTRY["poppins_extra_bold"].path),
            numeric_font_path=str(FONT_REGISTRY["rajdhani_bold"].path),
            font_size=48,
        )

        run_base = measure_word(style, "5090", FontRole.PRIMARY, 1.0)
        run_numeric = measure_word(style, "5090", FontRole.NUMERIC, 1.0)

        # Both produce valid non-empty TextRun
        assert run_base.advance > 0
        assert run_numeric.advance > 0
        # Rajdhani-Bold has different advance than Space Grotesk Bold
        assert run_base.advance != run_numeric.advance

    def test_layout_hero_second_line_composition(self):
        video = VideoInfo(width=1080, height=1920, fps=30, duration=10.0)
        style = StyleConfig(
            font_path=str(FONT_REGISTRY["montserrat_bold"].path),
            editorial_font_path=str(FONT_REGISTRY["allura_regular"].path),
            font_size=52,
            caption_style_mode=CaptionStyleMode.DYNAMIC,
            creative_accent_roles=(SemanticFontRole.EMOTIONAL,),
        )
        layout = LayoutConfig(position="bottom-center-safe")
        engine = LayoutEngine(video, style, layout)

        plan = _make_plan(["and", "it", "reminds", "me", "of", "my", "family"])
        # Attach treatment plan requesting HERO_SECOND_LINE at "family" (idx 6)
        tp = CaptionTreatmentPlan(
            intent=CaptionIntent.EMOTIONAL_CONFESSION,
            emphasis_span=(6,),
            emphasis_role=SemanticFontRole.EMOTIONAL,
            composition=CaptionComposition.HERO_SECOND_LINE,
            typography_role=TypographyRole.ACCENT_EMOTIONAL,
            effect_profile=EffectProfileId.WARM_BLOOM,
            animation_profile=AnimationProfileId.EMOTIONAL_LAND,
            color_role=ColorRole.WARM_WHITE,
        )
        from dataclasses import replace
        plan = replace(plan, treatment_plan=tp)

        lines, *_ = engine._dynamic_caption_geometry(plan)
        # Should break into 2 lines with "family" on line 2
        assert len(lines) == 2
        line2_words = [w.text for _, w in lines[1]]
        assert line2_words == ["family"]
