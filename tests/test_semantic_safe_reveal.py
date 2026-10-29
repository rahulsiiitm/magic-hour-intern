from __future__ import annotations

from dataclasses import replace

from magic_hour_subtitles._3_creative.planning.caption_analysis import analyze_captions
from magic_hour_subtitles._3_creative.style.caption_style_presets import (
    CaptionStylePresetName,
    apply_caption_style_preset,
)
from magic_hour_subtitles._4_layout.layout import LayoutEngine, resolve_visual_config
from magic_hour_subtitles.core.pipeline_support import _validate_state_coverage
from magic_hour_subtitles.core.models import Caption, LayoutConfig, StyleConfig, VideoInfo, Word
from magic_hour_subtitles.core.contracts import CaptionStyleMode


VIDEO = VideoInfo(720, 1280, 30.0, 12.0)


def _plan(tokens: list[str], *, start: float = 1.0, step: float = 0.35):
    words = [
        Word(
            token,
            start + index * step,
            start + (index + 1) * step - 0.05,
            aligned_start=start + index * step,
            aligned_end=start + (index + 1) * step - 0.05,
        )
        for index, token in enumerate(tokens)
    ]
    return analyze_captions([Caption(words)])[0]


def _engine(*, normal: bool = False) -> LayoutEngine:
    style, layout = resolve_visual_config(
        VIDEO,
        StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC, perceptual_word_offset_ms=30),
        LayoutConfig(position="bottom-center-safe", margin_x=72, margin_y=64),
    )
    if normal:
        style = apply_caption_style_preset(
            style, CaptionStylePresetName.NORMAL_SUBTITLE
        )
    return LayoutEngine(VIDEO, style, layout)


def _sequences(states):
    result = []
    for state in states:
        sequence = tuple(word.text for word in state.rendered_words)
        if sequence and (not result or sequence != result[-1]):
            result.append(sequence)
    return result


def test_weak_initial_tokens_reveal_individually():
    engine = _engine()
    for tokens in (["You", "can", "win"], ["at", "that", "age"]):
        sequences = _sequences(engine.build_dynamic_states([_plan(tokens)]))
        assert sequences == [tuple(tokens[:i]) for i in range(1, len(tokens) + 1)]


def test_and_what_prefix_reveals_word_by_word():
    sequences = _sequences(
        _engine().build_dynamic_states([_plan(["and", "what", "changed"])] )
    )
    assert sequences == [("and",), ("and", "what"), ("and", "what", "changed")]


def test_numeric_unit_pair_reveals_at_each_word_onset():
    plan = _plan(["16", "inch", "display"])
    states = _engine().build_dynamic_states([plan])
    sequences = _sequences(states)
    assert sequences[0] == ("16",)
    pair_state = next(
        state for state in states
        if tuple(word.text for word in state.rendered_words) == ("16", "inch")
    )
    assert pair_state.start >= plan.caption.words[1].aligned_start


def test_bounded_spec_prefix_reveals_before_model_number():
    plan = _plan(["RTX", "5090"])
    states = _engine().build_dynamic_states([plan])
    assert _sequences(states) == [("RTX",), ("RTX", "5090")]
    first_visible = next(state for state in states if state.rendered_words)
    assert first_visible.start >= plan.caption.words[0].aligned_start


def test_incomplete_glue_prefixes_do_not_accumulate_hidden_words():
    tokens = ["Now", "this", "is", "a", "very", "powerful", "laptop"]
    sequences = _sequences(_engine().build_dynamic_states([_plan(tokens)]))
    assert sequences == [tuple(tokens[:i]) for i in range(1, len(tokens) + 1)]


def test_single_word_caption_remains_visible_normally():
    plan = _plan(["Exactly."])
    states = _engine().build_dynamic_states([plan])
    assert _sequences(states) == [("Exactly.",)]
    assert states[0].start >= plan.caption.words[0].aligned_start


def test_no_word_is_early_final_geometry_and_source_words_are_unchanged():
    plan = _plan(["16", "inch", "display"])
    before = [replace(word) for word in plan.caption.words]
    engine = _engine()
    positioned = engine._position_dynamic_caption(plan, None)
    states = engine.build_dynamic_states([plan])
    final = states[-1]

    for state in states:
        for word in state.rendered_words:
            assert state.start >= word.aligned_start
    assert [word.text for word in final.rendered_words] == [
        word.text for word in plan.caption.words
    ]
    assert [(word.x, word.y) for word in final.rendered_words] == [
        (word.x, word.y) for _index, word in positioned
    ]
    assert plan.caption.words == before


def test_next_caption_opens_at_its_first_word():
    first = _plan(["Strong", "finish"], start=0.2)
    second = _plan(["and", "what", "changed"], start=2.0)
    states = _engine().build_dynamic_states([first, second])
    opening = next(state for state in states if state.start >= 2.0)
    assert [word.text for word in opening.rendered_words] == ["and"]
    assert opening.start >= second.caption.words[0].aligned_start


def test_progressive_timeline_and_coverage_remain_valid():
    plan = _plan(["and", "what", "changed"])
    states = _engine().build_dynamic_states([plan])
    _validate_state_coverage(plan.caption.words, states, progressive=True)
    assert all(state.end > state.start for state in states)
    assert all(left.end == right.start for left, right in zip(states, states[1:]))


def test_normal_preset_keeps_existing_word_by_word_reveal():
    states = _engine(normal=True).build_dynamic_states([_plan(["You", "can", "win"])] )
    assert _sequences(states) == [
        ("You",),
        ("You", "can"),
        ("You", "can", "win"),
    ]
