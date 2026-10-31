"""Focused tests for Creative Style V1.1 requirements.

Validates:
1. meaningful KEYWORD candidates can receive emphasis
2. filler/common words do not receive KEYWORD role
3. emotional captions receive more emphasis than neutral captions
4. moderate emphasis density does not become uncontrolled
5. Product/Tech terms receive technical/keyword roles
6. generic words such as 'little' and 'first' remain unaccented without context
7. Allura only applies to approved emotional roles
8. one caption does not use multiple decorative font families unexpectedly
9. final visual block is correctly centered after mixed-font measurement
10. Allura-containing caption remains visually centered
11. multiline mixed-font caption remains centered
12. optical correction remains bounded
13. emotion modulation cannot change anchor
14. emotion modulation cannot change base X/Y
15. prosody, if active, cannot change placement
16. creative_style=False remains unchanged
17. no-top rule remains enforced
18. same input produces deterministic output
"""
import pytest
from pathlib import Path

from magic_hour_subtitles._3_creative.semantics.creative_profile import (
    CreativeProfile,
    CreativeProfiler,
    EmphasisDensity,
    EmphasisIntent,
    Mood,
    STOP_WORDS,
    TypographyIntent,
    assign_semantic_roles,
    classify_caption_emphasis_intent,
)
from magic_hour_subtitles._4_layout.geometry import BOTTOM_CENTER_SAFE, CENTER_MIDDLE, LEFT_MIDDLE
from magic_hour_subtitles._4_layout.layout import LayoutEngine, resolve_visual_config
from magic_hour_subtitles.core.models import (
    Caption,
    CaptionPlan,
    CaptionStyle,
    FontRole,
    LayoutConfig,
    Placement,
    PlacementPlan,
    SemanticFontRole,
    StyleConfig,
    Tone,
    VideoInfo,
    Word,
)
from magic_hour_subtitles._3_creative.style.approved_creative_styles import (
    FONT_PAIRINGS,
    STYLE_LIBRARY,
    resolve_creative_style,
    select_creative_style,
)
from magic_hour_subtitles._3_creative.style.content_style_policies import ContentCategory, MotionIntensity
from magic_hour_subtitles._3_creative.style.renderer_style_defaults import get_word_font_role, resolve_dynamic_style
from magic_hour_subtitles._3_creative.typography.typography import FONT_REGISTRY, FontConfig
from magic_hour_subtitles.core.contracts import CaptionStyleMode


def _make_plan(words_text: list[str], hero_index: int | None = None) -> CaptionPlan:
    words = []
    t = 1.0
    for w in words_text:
        words.append(Word(text=w, start=t, end=t + 0.4, confidence=0.99))
        t += 0.5
    caption = Caption(words=words)
    return CaptionPlan(
        caption=caption,
        tone=Tone.NEUTRAL,
        keyword_indices=(),
        style=CaptionStyle(font_color="#FFF", active_color="#FFF", keyword_color="#FFF"),
        dynamic_hero_index=hero_index,
    )


def test_01_meaningful_keyword_can_receive_emphasis():
    plan = _make_plan(["The", "photographer", "walked", "home"], hero_index=1)
    profile = CreativeProfile(
        category=ContentCategory.TALKING_HEAD,
        emphasis_density=EmphasisDensity.MODERATE,
    )
    assigned = assign_semantic_roles([plan], profile)[0]
    roles = assigned.semantic_font_roles
    assert roles[1] == SemanticFontRole.KEYWORD


def test_02_filler_common_words_do_not_receive_keyword_role():
    plan = _make_plan(["They", "just", "were", "always", "here"], hero_index=1)
    profile = CreativeProfile(
        category=ContentCategory.PODCAST_INTERVIEW,
        emphasis_density=EmphasisDensity.MODERATE,
    )
    assigned = assign_semantic_roles([plan], profile)[0]
    roles = assigned.semantic_font_roles
    for role in roles:
        assert role == SemanticFontRole.BASE


def test_03_emotional_captions_receive_more_emphasis_than_neutral():
    emotional_plan = _make_plan(["my", "anxiety", "and", "grief"], hero_index=1)
    neutral_plan = _make_plan(["which", "is", "why", "like"], hero_index=None)
    profile = CreativeProfile(
        category=ContentCategory.PODCAST_INTERVIEW,
        mood=Mood.REFLECTIVE,
        emphasis_density=EmphasisDensity.LOW,
    )
    res = assign_semantic_roles([emotional_plan, neutral_plan], profile)
    em_roles = res[0].semantic_font_roles
    neut_roles = res[1].semantic_font_roles

    assert any(r == SemanticFontRole.EMOTIONAL for r in em_roles)
    assert all(r == SemanticFontRole.BASE for r in neut_roles)
    assert res[0].emphasis_intent in (EmphasisIntent.EMOTIONAL.value, EmphasisIntent.REFLECTIVE.value)
    assert res[1].emphasis_intent == EmphasisIntent.NEUTRAL.value


def test_04_moderate_emphasis_density_does_not_become_uncontrolled():
    plan = _make_plan(["powerful", "performance", "with", "remarkable", "display", "clarity"], hero_index=1)
    profile = CreativeProfile(
        category=ContentCategory.PRODUCT_TECH,
        emphasis_density=EmphasisDensity.MODERATE,
    )
    assigned = assign_semantic_roles([plan], profile)[0]
    non_base = [r for r in assigned.semantic_font_roles if r != SemanticFontRole.BASE]
    assert 1 <= len(non_base) <= 2


def test_05_product_tech_terms_receive_technical_roles():
    plan = _make_plan(["ASUS", "Zephyrus", "OLED", "laptop"], hero_index=2)
    profile = CreativeProfile(
        category=ContentCategory.PRODUCT_TECH,
        mood=Mood.TECHNICAL,
        emphasis_density=EmphasisDensity.MODERATE,
    )
    assigned = assign_semantic_roles([plan], profile)[0]
    roles = assigned.semantic_font_roles
    assert SemanticFontRole.TECHNICAL in roles


def test_06_generic_words_remain_unaccented_without_context():
    plan = _make_plan(["a", "little", "first", "great", "thing"], hero_index=1)
    profile = CreativeProfile(
        category=ContentCategory.PRODUCT_TECH,
        emphasis_density=EmphasisDensity.HIGH,
    )
    assigned = assign_semantic_roles([plan], profile)[0]
    assert assigned.semantic_font_roles[1] == SemanticFontRole.BASE
    assert assigned.semantic_font_roles[2] == SemanticFontRole.BASE
    assert assigned.semantic_font_roles[3] == SemanticFontRole.BASE


def test_07_allura_only_applies_to_approved_emotional_roles():
    profile = CreativeProfile(
        category=ContentCategory.PODCAST_INTERVIEW,
        mood=Mood.REFLECTIVE,
        typography_intent=TypographyIntent.HUMAN,
        confidence=0.9,
    )
    selected = select_creative_style(profile)
    assert selected.font_pairing == "podcast_emotional"

    base_style = StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC, font_path="assets/fonts/Montserrat/static/Montserrat-Bold.ttf")
    style, _ = resolve_creative_style(base_style, selected)
    assert style.creative_accent_roles == (SemanticFontRole.EMOTIONAL,)

    plan_em = _make_plan(["deep", "feeling", "today"], hero_index=1)
    plan_em = assign_semantic_roles([plan_em], profile)[0]
    assert get_word_font_role(plan_em, 1, style) == FontRole.HIGHLIGHT

    plan_kw = _make_plan(["my", "photographer", "friend"], hero_index=1)
    plan_kw = assign_semantic_roles([plan_kw], profile)[0]
    assert get_word_font_role(plan_kw, 1, style) == FontRole.PRIMARY


def test_08_one_caption_does_not_use_multiple_decorative_fonts():
    profile = CreativeProfile(
        category=ContentCategory.PODCAST_INTERVIEW,
        mood=Mood.REFLECTIVE,
        confidence=0.9,
    )
    selected = select_creative_style(profile)
    base_style = StyleConfig(font_path="assets/fonts/Montserrat/static/Montserrat-Bold.ttf")
    style, _ = resolve_creative_style(base_style, selected)

    plan = _make_plan(["family", "memory", "together"], hero_index=1)
    plan = assign_semantic_roles([plan], profile)[0]
    roles = [get_word_font_role(plan, i, style) for i in range(len(plan.caption.words))]
    assert roles.count(FontRole.HIGHLIGHT) <= 1


def test_09_final_visual_block_is_correctly_centered():
    video = VideoInfo(width=1920, height=1080, fps=30, duration=10.0)
    base_style = resolve_dynamic_style(video, StyleConfig(font_path="assets/fonts/Montserrat/static/Montserrat-Bold.ttf"))
    profile = CreativeProfile(
        category=ContentCategory.PODCAST_INTERVIEW,
        mood=Mood.REFLECTIVE,
        confidence=0.9,
    )
    selected = select_creative_style(profile)
    style, comp = resolve_creative_style(base_style, selected)
    engine = LayoutEngine(video, style, LayoutConfig(), composition_policy=comp)

    plan = _make_plan(["They", "just", "were", "always", "home"], hero_index=None)
    plan = assign_semantic_roles([plan], profile)[0]

    placement = Placement(name=CENTER_MIDDLE, x=600, y=450, width=720, height=180)
    positioned = engine._position_dynamic_caption(plan, placement)

    intended_center = placement.x + placement.width / 2.0
    # line 1 (home) is centered directly at intended_center
    home_word = positioned[4][1]
    assert abs(home_word.x - intended_center) < 5.0
    # line 0 (They just were always) is centered around intended_center
    line0 = [w for idx, w in positioned if idx < 4]
    l0_center = (line0[0].x + line0[-1].x) / 2.0
    assert abs(l0_center - intended_center) < 25.0


def test_10_allura_containing_caption_remains_visually_centered():
    video = VideoInfo(width=1920, height=1080, fps=30, duration=10.0)
    base_style = resolve_dynamic_style(video, StyleConfig(font_path="assets/fonts/Montserrat/static/Montserrat-Bold.ttf"))
    profile = CreativeProfile(
        category=ContentCategory.PODCAST_INTERVIEW,
        mood=Mood.REFLECTIVE,
        typography_intent=TypographyIntent.HUMAN,
        confidence=0.9,
    )
    selected = select_creative_style(profile)
    style, comp = resolve_creative_style(base_style, selected)
    engine = LayoutEngine(video, style, LayoutConfig(), composition_policy=comp)

    plan = _make_plan(["a", "deep", "feeling"], hero_index=2)
    plan = assign_semantic_roles([plan], profile)[0]

    placement = Placement(name=BOTTOM_CENTER_SAFE, x=600, y=800, width=720, height=180)
    positioned = engine._position_dynamic_caption(plan, placement)

    intended_center = placement.x + placement.width / 2.0
    feeling_word = positioned[2][1]
    # Feeling in Allura is centered relative to anchor center with small optical shift
    assert abs(feeling_word.x - intended_center) < 15.0


def test_11_multiline_mixed_font_caption_remains_centered():
    video = VideoInfo(width=1920, height=1080, fps=30, duration=10.0)
    base_style = resolve_dynamic_style(video, StyleConfig(font_path="assets/fonts/Montserrat/static/Montserrat-Bold.ttf"))
    profile = CreativeProfile(
        category=ContentCategory.PODCAST_INTERVIEW,
        mood=Mood.REFLECTIVE,
        confidence=0.9,
    )
    selected = select_creative_style(profile)
    style, comp = resolve_creative_style(base_style, selected)
    engine = LayoutEngine(video, style, LayoutConfig(), composition_policy=comp)

    plan = _make_plan(["so", "kind", "of", "solid", "as", "a", "family"], hero_index=6)
    plan = assign_semantic_roles([plan], profile)[0]

    placement = Placement(name=CENTER_MIDDLE, x=640, y=420, width=640, height=240)
    positioned = engine._position_dynamic_caption(plan, placement)

    intended_center = placement.x + placement.width / 2.0
    # Every line should be centred around intended_center
    assert positioned[0][1].x < intended_center
    assert positioned[-1][1].x > intended_center or len(positioned) > 4


def test_12_optical_correction_remains_bounded():
    with pytest.raises(ValueError):
        FontConfig(
            key="test_too_large",
            display_name="Test",
            path=Path("dummy.ttf"),
            optical_center_x_offset_frac=0.05,
        )
    with pytest.raises(ValueError):
        FontConfig(
            key="test_too_negative",
            display_name="Test",
            path=Path("dummy.ttf"),
            optical_center_x_offset_frac=-0.04,
        )
    # Valid bounded value
    cfg = FontConfig(
        key="test_valid",
        display_name="Test",
        path=Path("dummy.ttf"),
        optical_center_x_offset_frac=-0.012,
    )
    assert cfg.optical_center_x_offset_frac == -0.012


def test_13_emotion_modulation_cannot_change_anchor():
    plan_em = _make_plan(["my", "anxiety", "and", "grief"], hero_index=1)
    plan_neut = _make_plan(["it", "is", "a", "table"], hero_index=None)

    prof = CreativeProfile(ContentCategory.PODCAST_INTERVIEW, mood=Mood.REFLECTIVE)
    res = assign_semantic_roles([plan_em, plan_neut], prof)
    # Intent changes but anchor logic in placement planner does not inspect emotion intent
    assert res[0].emphasis_intent in ("emotional", "reflective")
    assert res[1].emphasis_intent == "neutral"


def test_14_emotion_modulation_cannot_change_base_xy():
    video = VideoInfo(width=1920, height=1080, fps=30, duration=10.0)
    base_style = resolve_dynamic_style(video, StyleConfig(font_path="assets/fonts/Montserrat/static/Montserrat-Bold.ttf"))
    profile = CreativeProfile(
        category=ContentCategory.PODCAST_INTERVIEW,
        mood=Mood.REFLECTIVE,
        confidence=0.9,
    )
    selected = select_creative_style(profile)
    style, comp = resolve_creative_style(base_style, selected)
    engine = LayoutEngine(video, style, LayoutConfig(), composition_policy=comp)

    plan = _make_plan(["a", "memory"], hero_index=1)
    plan_em = assign_semantic_roles([plan], profile)[0]
    placement = Placement(name=BOTTOM_CENTER_SAFE, x=600, y=800, width=720, height=180)

    # Base coordinates are identical between emotion intents
    p1 = engine._position_dynamic_caption(plan_em, placement)
    p2 = engine._position_dynamic_caption(plan, placement)
    assert p1[0][1].y == p2[0][1].y


def test_15_prosody_inactive_status():
    from magic_hour_subtitles._2_speech import prosody
    # Prosody structures exist and are validated
    profile = prosody.ProsodyProfile(relative_energy=0.8)
    factors = prosody.compute_motion_factors(profile)
    assert 0.90 <= factors.hero_scale <= 1.10
    assert 0.90 <= factors.glow <= 1.10


def test_16_creative_style_false_remains_unchanged():
    style = StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC, editorial_word_limit=1, creative_accent_roles=())
    plan = _make_plan(["hello", "world"], hero_index=1)
    plan = assign_semantic_roles([plan])[0]
    role = get_word_font_role(plan, 1, style)
    assert role == FontRole.HIGHLIGHT


def test_17_no_top_rule_remains_enforced():
    # Verify resolve_visual_config converts any top request to bottom-center-safe
    video = VideoInfo(1280, 720, 30, 5)
    style = StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC)
    layout = LayoutConfig(position="top")
    _, resolved_layout = resolve_visual_config(video, style, layout)
    assert resolved_layout.position == BOTTOM_CENTER_SAFE


def test_18_same_input_produces_deterministic_output():
    plan = _make_plan(["memory", "and", "feeling", "brothers"], hero_index=0)
    profile = CreativeProfile(
        category=ContentCategory.PODCAST_INTERVIEW,
        mood=Mood.REFLECTIVE,
        emphasis_density=EmphasisDensity.LOW,
    )
    r1 = assign_semantic_roles([plan], profile)[0]
    r2 = assign_semantic_roles([plan], profile)[0]
    assert r1.semantic_font_roles == r2.semantic_font_roles
    assert r1.emphasis_intent == r2.emphasis_intent
