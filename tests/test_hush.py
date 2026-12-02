"""Hush (podcast-edit recreation): identity, groups, script accents and anchoring."""
from dataclasses import replace

from magic_hour_subtitles.core.contracts import CaptionStyleMode
from magic_hour_subtitles.core.models import Caption, LayoutConfig, StyleConfig, VideoInfo, Word
from magic_hour_subtitles._2_speech.caption_chunker import chunk_clause_char_blocks, split_long_captions
from magic_hour_subtitles._3_creative.planning.caption_analysis import analyze_captions
from magic_hour_subtitles._3_creative.style.caption_style_presets import apply_caption_style_preset
from magic_hour_subtitles._3_creative.style.hush_treatments import (
    GLOW_FLASH_END_ALPHA, GLOW_FLASH_PEAK_ALPHA, GLOW_FLASH_SECONDS, GLOW_REST_ALPHA, SCRIPT_MIN_GAP_SECONDS,
    SCRIPT_SCALE, apply_glow_flash, compile_hush_treatments,
    select_script_blocks)
from magic_hour_subtitles._3_creative.style.template_adaptation import (
    adapt_template_plans, apply_template_execution_settings, landscape_face_side_planner)
from magic_hour_subtitles._3_creative.style.template_registry import (
    DRAFT_TEMPLATE_IDS, resolve_production_template)
from magic_hour_subtitles._3_creative.typography.typography import FONT_REGISTRY
from magic_hour_subtitles._4_layout.layout import resolve_visual_config

VIDEO = VideoInfo(1280, 720, 30, 60.)
TEXT = ("What would not have been possible with that mentality? There are worse things in life "
        "than having someone throw money at you. I think that's a testament that we've done "
        "something right. How do you avoid the law of large numbers?")


def words(text=TEXT, step=.3, start=.2):
    return [Word(t, start + i * step, start + i * step + .25) for i, t in enumerate(text.split())]


def template():
    return resolve_production_template(explicit_template='hush').template


def fixture(text=TEXT, step=.3, video=VIDEO):
    spec = template()
    style, layout = resolve_visual_config(video, StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC),
                                          LayoutConfig())
    style = apply_caption_style_preset(style, spec.preset)
    style, layout = apply_template_execution_settings(style, layout, spec, video)
    captions = split_long_captions(chunk_clause_char_blocks(words(text, step), min_chars=0, max_chars=16),
                                   max_words=template().max_block_words,
                                   min_part_words=template().min_split_part_words,
                                   min_part_seconds=template().min_split_part_seconds)
    plans = adapt_template_plans(analyze_captions(captions), spec, style=style, layout=layout, video_info=video)
    return spec, style, layout, plans


def test_identity_fonts_bloom_and_motion():
    spec, style, layout, _ = fixture()
    assert 'hush' not in DRAFT_TEMPLATE_IDS and spec.label == 'Hush'  # final
    assert FONT_REGISTRY[spec.preset.primary_font].path.name == 'Figtree-Medium.ttf'
    assert FONT_REGISTRY[spec.preset.hero_font].path.name == 'Damion-Regular.ttf'
    assert FONT_REGISTRY[spec.preset.hero_font].license == 'OFL-1.1'
    assert style.font_size == round(720 * .099) and layout.max_lines == 2
    # A white bloom, stronger on script accents; no stroke, shadow or backing.
    assert style.white_glow_enabled and style.white_glow_color == (255, 255, 255)
    assert style.white_glow_alpha == style.white_glow_highlight_alpha == GLOW_REST_ALPHA == 65
    assert style.white_glow_blur_ratio == .13
    assert style.outline_width == 0 and style.shadow_alpha == 0 and not style.backplate_enabled
    assert not style.black_glow_enabled
    assert spec.preset.primary_tracking_em == -.06 and spec.composition.word_spacing_multiplier == .7
    # Words appear with no entrance; the glow flash is a separate pass.
    assert spec.motion.word_reveal_duration_ms == 0 and spec.motion.highlight_reveal_duration_ms == 0
    assert spec.face_side_shot_hold == 'fixed' and spec.frame_exact_export


def test_groups_are_short_and_held_until_the_next():
    _, _, _, plans = fixture()
    assert all(1 <= len(p.caption.words) <= 2 for p in plans)
    assert all(len(' '.join(w.text for w in p.caption.words)) <= 16 or len(p.caption.words) == 1
               for p in plans)
    for a, b in zip(plans, plans[1:]):
        assert (a.hold_until or a.caption.end) <= b.caption.start + 1e-9


def test_every_block_is_one_left_aligned_line_with_a_recorded_role():
    _, _, _, plans = fixture()
    for plan in plans:
        assert len(plan.resolved_lines) == 1 and plan.resolved_lines[0].alignment == 'left'
        assert len(plan.resolved_word_styles) == len(plan.caption.words)
        assert sum(r.startswith('hush:') for r in plan.prominence_reasons) == 1


def test_script_accent_is_the_last_content_words_of_a_clause():
    _, _, _, plans = fixture()
    script = [p for p in plans if 'hush:script' in p.prominence_reasons]
    assert len(script) >= 2
    for plan in script:
        span = plan.primary_span
        assert 1 <= len(span) <= 2 and span[-1] == len(plan.caption.words) - 1
        for k, role in enumerate(plan.resolved_word_styles):
            assert role.font_path.endswith('Damion-Regular.ttf' if k in span else 'Figtree-Medium.ttf')
            assert role.scale == (SCRIPT_SCALE if k in span else 1.) and not role.uppercase


def test_script_accents_are_spaced_and_skip_function_words():
    def block(text, start):
        return Caption(words(text, start=start))
    captions = [block("your mentality.", 0.), block("real numbers?", 5.), block("for you.", 30.),
                block("big dreams.", 40.)]
    picks = select_script_blocks(analyze_captions(captions))
    assert 2 not in picks  # "for you." has no content word
    assert picks.get(0, (1,)) == (1,)  # "your" stays in the body face
    times = [captions[i].start for i in picks]
    assert all(b - a >= SCRIPT_MIN_GAP_SECONDS for a, b in zip(times, times[1:]))


def test_sealed_plans_replay_unchanged():
    spec, style, layout, plans = fixture()
    again = adapt_template_plans(plans, spec, style=style, layout=layout, video_info=VIDEO)
    assert again == plans


def test_face_side_planner_is_the_hush_planner():
    from magic_hour_subtitles._3_creative.style.hush_treatments import plan_hush_face_side
    assert landscape_face_side_planner(template()) is plan_hush_face_side


def _state(words, start, end):
    from magic_hour_subtitles.core.models import RenderedWord, SubtitleState
    return SubtitleState([RenderedWord(t, 10 * i, 0, visual_reveal_time=r) for i, (t, r) in enumerate(words)],
                         start, end)


def test_glow_flash_keeps_opacity_positions_and_empty_states():
    from magic_hour_subtitles.core.models import SubtitleState
    empty = SubtitleState([], 0., 1.)
    states = apply_glow_flash([empty, _state([("not", 1.)], 1., 2.)], StyleConfig(), 30)
    assert states[0] == empty
    assert {(w.x, w.y, w.opacity) for s in states[1:] for w in s.rendered_words} == {(0, 0, 1.)}


def test_an_over_long_group_wraps_into_two_left_rows_instead_of_overflowing():
    plans = compile_hush_treatments(analyze_captions([Caption(words("neural network changes everything"))]),
                                    template())
    rows = plans[0].resolved_lines
    assert [(r.word_start, r.word_end) for r in rows] == [(0, 2), (2, 4)]
    assert all(r.alignment == 'left' for r in rows)


def test_each_new_word_flashes_then_eases_back_to_its_tight_halo():
    states = apply_glow_flash([_state([("What", 1.)], 1., 1.5), _state([("What", 1.), ("would", 1.4)], 1.5, 2.5)],
                              StyleConfig(), 30)
    assert states[0].start == 1. and states[-1].end == 2.5
    assert all(a.end == b.start for a, b in zip(states, states[1:]))

    def alpha_at(t, k):
        return next(s.rendered_words[k].resolved_glow_alpha for s in states
                    if s.start <= t < s.end and len(s.rendered_words) > k)

    # Holds the bloom for three frames, falls for three, eases out over
    # three (never a one-frame drop), then rests in its faint halo.
    curve = [alpha_at(1. + f / 30 + .001, 0) for f in range(10)]
    assert curve[:3] == [GLOW_FLASH_PEAK_ALPHA] * 3
    assert curve == sorted(curve, reverse=True) and curve[5] == GLOW_FLASH_END_ALPHA
    assert curve[8:] == [GLOW_REST_ALPHA] * 2 and curve[7] > GLOW_REST_ALPHA
    assert max(a - b for a, b in zip(curve, curve[1:])) <= 160
    # Only the new word flashes; the earlier one keeps its own course.
    assert alpha_at(1.52, 1) > GLOW_FLASH_END_ALPHA and alpha_at(1.52, 0) == GLOW_REST_ALPHA


def _rings(alpha, background=9.):
    """Brightness 1.5-4 px and 8-25 px from "possible" at the reference's 360p, over a flat background."""
    import cv2
    import numpy as np
    from magic_hour_subtitles.core.models import RenderedWord, SubtitleState
    from magic_hour_subtitles._5_render.renderer import SubtitleRenderer
    spec = template()
    style = StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC,
                        font_path=str(FONT_REGISTRY[spec.preset.primary_font].path), font_size=round(360 * .099),
                        primary_tracking_em=spec.preset.primary_tracking_em, white_glow_enabled=True,
                        white_glow_alpha=spec.preset.glow_alpha, white_glow_blur_ratio=spec.preset.glow_blur_ratio,
                        black_glow_enabled=False, shadow_alpha=0, outline_width=0, optical_core_glow_enabled=False)
    image = np.asarray(SubtitleRenderer(VideoInfo(640, 360, 30, 2.), style).render(SubtitleState(
        [RenderedWord("possible", 400, 150, resolved_glow_alpha=alpha)], 0., 1.))).astype(np.float32)
    over = background * (1 - image[..., 3] / 255) + image[..., 0] * image[..., 3] / 255
    text = (over > 200).astype(np.uint8)
    dist = cv2.distanceTransform(1 - text, cv2.DIST_L2, 5)
    return over[(dist >= 1.5) & (dist < 4)].mean(), over[(dist >= 8) & (dist < 25)].mean()


def test_glow_matches_the_reference_frame_by_frame():
    """The reference's dark shot ("possible", 1.67 s; background about 9):
    halo/haze rest 20/15, flash hold 95/45, fall ending 58/31."""
    rest_halo, rest_haze = _rings(GLOW_REST_ALPHA)
    peak_halo, peak_haze = _rings(GLOW_FLASH_PEAK_ALPHA)
    end_halo, end_haze = _rings(GLOW_FLASH_END_ALPHA)
    assert abs(rest_halo - 20) <= 5 and abs(rest_haze - 15) <= 6
    assert abs(peak_halo - 95) <= 8 and abs(peak_haze - 45) <= 6
    assert abs(end_haze - 31) <= 6 and end_halo - 58 <= 20



def test_a_question_ending_wins_the_script_accent():
    statement = [Caption(words("big dreams.", start=0.)), Caption(words("large numbers?", start=1.))]
    assert list(select_script_blocks(analyze_captions(statement))) == [1]


def test_trailing_stops_drop_but_question_marks_stay():
    spec = template()
    assert spec.preset.remove_trailing_punctuation
    from magic_hour_subtitles._3_creative.typography.display_text import remove_trailing_punctuation
    assert remove_trailing_punctuation("people.") == "people" and remove_trailing_punctuation("numbers?") == "numbers?"


def test_no_block_is_set_in_capitals():
    _, _, _, plans = fixture()
    assert not any(r.uppercase for p in plans for r in p.resolved_word_styles)
    assert not any(r == 'hush:caps-run' for p in plans for r in p.prominence_reasons)


def test_unpunctuated_speech_still_gets_script_accents():
    captions = [Caption(words("I believe", start=0.)), Caption(words("in manifestation", start=1.)),
                Caption(words("so I", start=2.)), Caption(words("watched it", start=3.))]
    assert select_script_blocks(analyze_captions(captions)) == {1: (1,)}


def test_a_too_wide_script_accent_falls_back_to_the_body_face():
    from magic_hour_subtitles._3_creative.style.hush_treatments import _without_script
    captions = [Caption(words("I believe", start=0.)), Caption(words("in manifestation", start=1.))]
    plans = compile_hush_treatments(analyze_captions(captions), template())
    assert 'hush:script' in plans[1].prominence_reasons
    plain = _without_script(plans[1])
    assert 'hush:script-dropped' in plain.prominence_reasons and 'hush:script' not in plain.prominence_reasons
    assert plain.primary_span == ()
    assert all(r.font_path.endswith('Figtree-Medium.ttf') and r.scale == 1. for r in plain.resolved_word_styles)


def test_the_glow_never_darkens_a_bright_background():
    import numpy as np
    from magic_hour_subtitles.core.models import RenderedWord, SubtitleState
    from magic_hour_subtitles._5_render.renderer import SubtitleRenderer
    _, style, _, _ = fixture()
    renderer = SubtitleRenderer(VIDEO, style)
    for alpha in (GLOW_REST_ALPHA, GLOW_FLASH_PEAK_ALPHA):
        image = np.asarray(renderer.render(SubtitleState(
            [RenderedWord("possible", 400, 300, resolved_glow_alpha=alpha)], 0., 1.))).astype(float)
        over = 200 * (1 - image[..., 3] / 255) + image[..., 0] * image[..., 3] / 255
        assert over.min() >= 199, alpha


def test_a_shot_cut_always_splits_a_group():
    from magic_hour_subtitles._2_speech.chunking_rules import split_utterances
    spoken = words("And don't do that", start=7.84, step=.4)
    assert template().min_cut_group_seconds == 0.
    assert len(split_utterances(spoken, [8.5])) == 1  # default keeps a short fragment joined
    assert [[w.text for w in g] for g in split_utterances(spoken, [8.5], min_cut_group_seconds=0.)] == [
        ["And", "don't"], ["do", "that"]]


def _width_measure(plan):
    """Fake measure: 30 px per letter (scaled), widest row; 100 px per row."""
    texts = [w.text for w in plan.caption.words]
    scale = min(r.scale for r in plan.resolved_word_styles)
    rows = [sum(len(t) for t in texts[line.word_start:line.word_end]) for line in plan.resolved_lines]
    return round(30 * scale * max(rows)), 100 * len(rows)


def _shot(*groups):
    captions = [Caption(words(text, start=2. * i)) for i, text in enumerate(groups)]
    return compile_hush_treatments(analyze_captions(captions), template())


def test_one_long_word_shrinks_alone_instead_of_moving_the_shot():
    from magic_hour_subtitles._3_creative.style.hush_treatments import shrink_outliers
    plans = _shot("so", "we", "go", "unconsciously", "on", "and", "on", "it", "is", "fine")
    fits = lambda sizes: max(w for w, _ in sizes.values()) <= 300
    shrunk = shrink_outliers(plans, range(len(plans)), _width_measure, fits)
    assert shrunk is not None and fits({i: _width_measure(p) for i, p in shrunk.items()})
    changed = [i for i in shrunk if shrunk[i] is not plans[i]]
    assert changed == [3]
    assert any(r.startswith('hush:group-scale:') for r in shrunk[3].prominence_reasons)


def test_a_too_wide_pair_wraps_before_it_shrinks():
    from magic_hour_subtitles._3_creative.style.hush_treatments import shrink_outliers
    plans = _shot("so", "neural network", "go", "on")
    shrunk = shrink_outliers(plans, range(len(plans)), _width_measure,
                             lambda sizes: max(w for w, _ in sizes.values()) <= 270)
    assert len(shrunk[1].resolved_lines) == 2 and 'hush:two-rows' in shrunk[1].prominence_reasons
    assert not any(r.startswith('hush:group-scale') for r in shrunk[1].prominence_reasons)


def test_a_shot_of_many_wide_groups_is_left_to_the_lower_line():
    from magic_hour_subtitles._3_creative.style.hush_treatments import shrink_outliers
    plans = _shot("unconsciously", "everywhere", "responsibility", "go", "on")
    assert shrink_outliers(plans, range(len(plans)), _width_measure,
                           lambda sizes: max(w for w, _ in sizes.values()) <= 200) is None
