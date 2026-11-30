"""Karaoke pill (style.karaoke_pill) and the Spotlight template."""

from dataclasses import replace

from magic_hour_subtitles._3_creative.style.caption_overrides import apply_overrides
from magic_hour_subtitles._3_creative.style.caption_style_presets import apply_caption_style_preset
from magic_hour_subtitles._3_creative.style.karaoke_pill import apply_karaoke_pill
from magic_hour_subtitles._3_creative.style.template_registry import FINAL_TEMPLATE_IDS, TEMPLATE_CATALOG
from magic_hour_subtitles._4_layout.layout import resolve_visual_config
from magic_hour_subtitles.core.models import (
    CaptionOverrides,
    LayoutConfig,
    RenderedWord,
    StyleConfig,
    SubtitleState,
    VideoInfo,
)
from magic_hour_subtitles.core.contracts import CaptionStyleMode

VIDEO = VideoInfo(720, 1280, 30., 3.)
SPEC = TEMPLATE_CATALOG["spotlight"]
PILL = SPEC.karaoke_pill


def style():
    base, _ = resolve_visual_config(VIDEO, StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC), LayoutConfig())
    return apply_caption_style_preset(base, "spotlight")


def word(text, x, start, end):
    return RenderedWord(text=text, x=x, y=1000, raw_start=start, raw_end=end, aligned_start=start, aligned_end=end,
                        asr_start=start, asr_end=end, visual_reveal_time=start)


def karaoke():
    first, second = word("JUST", 280, .2, .4), word("ONE.", 440, .5, 1.)
    # The layout's progressive reveal: one word, then both.
    states = [SubtitleState([first], 0., .5), SubtitleState([first, second], .5, 2.)]
    return apply_karaoke_pill(states, style(), PILL)


def test_spotlight_is_the_twelfth_final_template():
    assert len(FINAL_TEMPLATE_IDS) == 12 and FINAL_TEMPLATE_IDS[-1] == "spotlight"
    assert SPEC.listed and SPEC.label == "Spotlight"



def test_spotlight_text_is_a_quarter_larger_since_revision_four():
    # Founder 2026-11-28 asked 1.25-1.3x; Rahul chose 1.25x over 1.5x from renders.
    assert SPEC.version == 4
    assert (SPEC.font_height_ratio, SPEC.landscape_font_height_ratio) == (.065, .10625)
def test_whole_block_shows_from_its_start_and_states_are_contiguous():
    states = karaoke()
    assert all([w.text for w in s.rendered_words] == ["JUST", "ONE."] for s in states)
    assert states[0].start == 0. and states[-1].end == 2.
    assert all(a.end == b.start for a, b in zip(states, states[1:]))


def test_pill_follows_the_spoken_word():
    states = karaoke()
    active = [[w.text for w in s.rendered_words if w.is_current] for s in states]
    assert active == [[], ["JUST"], ["ONE."]]
    assert [len(s.decoration_lines) for s in states] == [0, 1, 1]
    just, one = states[1].decoration_lines[0], states[2].decoration_lines[0]
    assert just.x1 < 280 < just.x2 and one.x1 < 440 < one.x2
    assert just.color == one.color == PILL.color and just.radius > 0
    # Cap-height pills: the same height and centre for every word on a line.
    assert (just.y, just.thickness) == (one.y, one.thickness) and just.y < 1000


def test_spoken_word_takes_the_pill_text_colour():
    spoken = next(w for w in karaoke()[1].rendered_words if w.is_current)
    assert spoken.resolved_color == PILL.text_color


def test_highlight_colour_override_recolours_the_pill():
    spec = apply_overrides(SPEC, CaptionOverrides(highlight_color="#FF2D55"))
    assert spec.karaoke_pill.color == "#FF2D55"


def test_spotlight_sits_beside_the_face_with_a_classic_reading_line():
    from types import SimpleNamespace
    from magic_hour_subtitles._3_creative.style.template_registry import resolve_production_template
    from magic_hour_subtitles.pipeline import _uses_face_side_placement
    selection = resolve_production_template(explicit_template="spotlight")
    assert SPEC.face_side_placement and SPEC.portrait_person_rescue and SPEC.reading_line_placement
    assert _uses_face_side_placement(selection, SimpleNamespace(face_side_policy="auto"))
    assert not _uses_face_side_placement(selection, SimpleNamespace(face_side_policy="classic"))


def test_text_colour_override_leaves_the_word_on_the_pill():
    from magic_hour_subtitles._3_creative.style.caption_overrides import recolor_states
    # Pipeline order: the user's colours on the layout's states, then the karaoke pass.
    first, second = word("JUST", 280, .2, .4), word("ONE.", 440, .5, 1.)
    layout = [SubtitleState([first], 0., .5), SubtitleState([first, replace(second, is_current=True)], .5, 2.)]
    recolored = recolor_states(layout, style(), SPEC, CaptionOverrides(text_color="#FFE14D"))
    states = apply_karaoke_pill(recolored, style(), PILL)
    assert {w.text: w.resolved_color for w in states[1].rendered_words} == {"JUST": PILL.text_color, "ONE.": "#FFE14D"}
    assert {w.text: w.resolved_color for w in states[2].rendered_words} == {"JUST": "#FFE14D", "ONE.": PILL.text_color}


def two_blocks(block_colors):
    first, second = word("JUST", 280, .2, .4), word("ONE.", 440, 2.5, 3.)
    layout = [SubtitleState([first], .2, 1.), SubtitleState([second], 2.5, 3.)]
    states = apply_karaoke_pill(layout, style(), PILL, block_colors=block_colors)
    return [(s.decoration_lines[0].color, next(w.resolved_color for w in s.rendered_words if w.is_current))
            for s in states]


def test_each_block_takes_its_own_pill_colour_else_the_violet():
    assert two_blocks([(.2, "#3B57F5"), (2.5, None)]) == [
        ("#3B57F5", PILL.text_color), (PILL.color, PILL.text_color)]
    assert two_blocks(()) == [(PILL.color, PILL.text_color)] * 2


def test_a_light_pill_colour_deepens_so_the_word_stays_white():
    from magic_hour_subtitles._3_creative.style.readability import color_luma

    (gold, gold_text), (violet, violet_text) = two_blocks([(.2, "#E5C378"), (2.5, "#7C4DFF")])
    assert gold_text == violet_text == PILL.text_color and violet == "#7C4DFF"
    assert gold != "#E5C378" and (1.05 / (color_luma(gold) + .05)) >= 3.5
    red, green, blue = (int(gold[i:i + 2], 16) for i in (1, 3, 5))
    assert red > green > blue


def test_spotlight_colours_follow_speaker_then_shot_until_the_user_picks_one():
    assert SPEC.scene_accent and SPEC.character_colors and not SPEC.scene_accent_variety
    chosen = apply_overrides(SPEC, CaptionOverrides(highlight_color="#FF2D55"))
    assert not chosen.scene_accent and not chosen.character_colors


def shot_hold_placements(hold, *, face_from=0., face_until=10., cut_at=None):
    """Three short blocks over one shot; a face detected only between two times."""
    from test_sara import _face_frames, fixture

    from magic_hour_subtitles._3_creative.placement.placement import PlacementPlanner
    video = VideoInfo(1280, 720, 30, 10.)
    _, _, _, layout, plans = fixture(video)
    frames = [replace(frame, face_directions=frame.face_directions if face_from <= frame.timestamp < face_until else (),
                      scene_cut=cut_at is not None and abs(frame.timestamp - cut_at) < .01)
              for frame in _face_frames((.6, .2, .85, .62), facing="unknown")]
    planner = PlacementPlanner(video, layout, face_side_only=True, shot_hold="fixed" if hold else None)
    sizes = [(600, 80)] * len(plans)
    return plans, planner.plan_fixed_face_side(plans, frames, sizes)


def test_shot_hold_keeps_one_position_for_a_face_seen_in_part_of_the_shot():
    plans, placed = shot_hold_placements(True, face_until=3.2)
    assert len(plans) > 1
    assert len({(p.placement.x, p.placement.y) for p in placed}) == 1
    # Beside the face, also for the blocks shown while it is not detected.
    assert all(p.placement.name == "FACE_LEFT" and p.placement.x + p.placement.width <= .6 * 1280 for p in placed)


def test_without_the_shot_hold_the_same_blocks_move_inside_the_shot():
    _, placed = shot_hold_placements(False, face_until=3.2)
    assert len({(p.placement.x, p.placement.y) for p in placed}) > 1


def test_shot_hold_still_moves_at_a_cut():
    plans, placed = shot_hold_placements(True, face_until=3.2, cut_at=3.25)
    before = {(p.placement.x, p.placement.y) for plan, p in zip(plans, placed)
              if (plan.caption.start + p.display_end) / 2 < 3.25}
    after = {(p.placement.x, p.placement.y) for plan, p in zip(plans, placed)
             if plan.caption.start >= 3.25}
    assert len(after) == 1 and not before & after


def test_only_these_templates_hold_face_side_positions_per_shot():
    assert {k: v.face_side_shot_hold for k, v in TEMPLATE_CATALOG.items() if v.face_side_shot_hold} == {
        "caret": "steady", "spotlight": "fixed", "glow_script": "fixed", "hush": "fixed"}


def test_shot_hold_ignores_a_run_of_picture_changes_but_keeps_a_lone_one():
    from test_sara import _face_frames

    from magic_hour_subtitles._3_creative.placement.placement import PlacementPlanner
    frames = [replace(f, scene_cut=f.timestamp == 5.) for f in _face_frames()]
    # 2.0-2.5 is continuous motion; 7.0 changes alone; 5.0 is a reported cut.
    assert PlacementPlanner._shot_hold_cuts(frames, [2., 2.25, 2.5, 5., 5.25, 7.]) == [5., 7.]


def test_one_pill_colour_per_shot_from_the_blocks_choices():
    from magic_hour_subtitles._3_creative.style.karaoke_pill import shot_pill_colors

    def record(start, shot, accent, source="scene"):
        return dict(start=start, shot=shot, accent=accent, source=source)

    records = [record(0., 0, "#7C4DFF", "fallback"), record(1., 0, "#3F7BF3"), record(2., 0, "#3F7BF3"),
               record(3., 1, "#7C4DFF", "fallback"), record(4., 1, "#F67987"),
               record(5., 2, "#94F33F")]
    assert shot_pill_colors(records) == [
        (0., "#3F7BF3"), (1., "#3F7BF3"), (2., "#3F7BF3"), (3., None), (4., None), (5., "#94F33F")]
    assert shot_pill_colors(()) == []


def test_a_pill_that_would_vanish_into_the_backdrop_gives_way_to_the_violet():
    from magic_hour_subtitles._3_creative.style.karaoke_pill import shot_pill_colors

    def record(shot, accent, backdrop):
        return dict(start=float(shot), shot=shot, accent=accent, source="scene", backdrop_color=backdrop)

    records = [record(0, "#F67987", "#F0303C"),   # pink on a red screen
               record(1, "#F67987", "#20242C"),   # pink on a dark shot stays
               record(2, "#3F9BF3", "#46505A")]   # blue on grey-blue stays
    assert [color for _, color in shot_pill_colors(records, PILL.color)] == [None, "#F67987", "#3F9BF3"]
    # On a violet picture the violet is no better, so the shot colour stays.
    assert shot_pill_colors([record(0, "#8A50F0", "#7C4DFF")], PILL.color) == [(0., "#8A50F0")]


def test_backdrop_color_is_the_median_of_the_caption_band():
    import numpy as np

    from magic_hour_subtitles._3_creative.style.karaoke_pill import backdrop_color

    shot = np.zeros((100, 100, 3), np.uint8)
    shot[45:85] = (200, 30, 40)
    assert backdrop_color([shot] * 3, (.2, .45, .8, .85)) == "#C81E28"
    assert backdrop_color([], (.2, .45, .8, .85)) is None
