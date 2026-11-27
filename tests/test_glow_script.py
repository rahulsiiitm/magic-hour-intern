"""Glow script (VEED glow + script word) identity, segmentation and script-word grammar."""
from magic_hour_subtitles.core.models import Caption, LayoutConfig, StyleConfig, VideoInfo, Word
from magic_hour_subtitles._2_speech.caption_chunker import chunk_clause_char_blocks, split_long_captions
from magic_hour_subtitles._3_creative.planning.caption_analysis import analyze_captions
from magic_hour_subtitles._3_creative.style.caption_style_presets import apply_caption_style_preset
from magic_hour_subtitles._3_creative.style.script_word_treatments import SCRIPT_SCALE, SCRIPT_SPACE_EM, script_word_index
from magic_hour_subtitles._3_creative.style.template_adaptation import adapt_template_plans, apply_template_execution_settings
from magic_hour_subtitles._3_creative.style.template_registry import (FINAL_TEMPLATE_IDS, TEMPLATE_CATALOG,
                                                     resolve_production_template)
from magic_hour_subtitles._3_creative.typography.typography import FONT_REGISTRY
from magic_hour_subtitles._4_layout.layout import LayoutEngine, resolve_visual_config
from magic_hour_subtitles.core.contracts import CaptionStyleMode

TEXT = ("Close to them. I'd say sort of more than a memory, it is a feeling that we share "
        "and I can say all of my brothers had it. We were always there for each other")


def words(text=TEXT, step=.3):
    return [Word(t, .2 + i * step, .2 + i * step + .25) for i, t in enumerate(text.split())]


def test_short_clause_fillers_use_shared_readable_duration_merge():
    from magic_hour_subtitles._2_speech.caption_chunker import _merge_flashing_clause_blocks, MIN_CLAUSE_DISPLAY_SECONDS
    raw=[Word('No,',0,.1),Word('Uh,',.1,.2),Word('not',.2,.4),Word('today.',.4,.7)]
    blocks=chunk_clause_char_blocks(raw,min_chars=0,max_chars=26)
    blocks=_merge_flashing_clause_blocks(split_long_captions(blocks,max_words=5),26)
    assert len(blocks)==1 and blocks[0].words==raw
    assert MIN_CLAUSE_DISPLAY_SECONDS==.35
    separated=chunk_clause_char_blocks([Word('No,',0,.1),Word('later.',2,2.7)],min_chars=0,max_chars=26)
    assert len(separated)==2  # Never merge across a real speech pause.


def test_short_clause_redistributes_next_prefix_when_whole_merge_exceeds_budget():
    from magic_hour_subtitles._2_speech.caption_chunker import _merge_flashing_clause_blocks
    raw=[Word(t,s,s+.15) for t,s in zip('have you not changed? Like, this is a good thing.'.split(),
                                      (6.61,6.8,7.1,7.24,7.88,8.14,8.38,8.5,8.57,8.7))]
    blocks=_merge_flashing_clause_blocks([Caption(raw[:4]),Caption(raw[4:5]),Caption(raw[5:])],26)
    assert [w for c in blocks for w in c.words] == raw
    assert all(len(' '.join(w.text for w in c.words)) <=26 for c in blocks)
    assert all(b.start-a.start >=.35 for a,b in zip(blocks,blocks[1:]))
    assert [w.text for w in blocks[1].words] == ['Like,','this']


def fixture(video, text=TEXT):
    template = resolve_production_template(explicit_template='glow_script').template
    style, layout = resolve_visual_config(video, StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC), LayoutConfig())
    style = apply_caption_style_preset(style, template.preset)
    style, layout = apply_template_execution_settings(style, layout, template, video)
    captions = split_long_captions(chunk_clause_char_blocks(words(text), min_chars=0, max_chars=26),
                                   max_words=5)
    plans = adapt_template_plans(analyze_captions(captions), template, style=style, layout=layout,
                                 video_info=video)
    return template, style, layout, plans


def test_identity_fonts_and_glow():
    template, style, layout, _ = fixture(VideoInfo(1282, 720, 30, 40.))
    assert 'glow_script' in FINAL_TEMPLATE_IDS
    body, script = FONT_REGISTRY[template.preset.primary_font], FONT_REGISTRY[template.preset.hero_font]
    assert body.path.name == 'Inter_28pt-Bold.ttf' and script.path.name == 'DancingScript-Bold.ttf'
    assert style.font_size == round(720 * .067) and layout.max_lines == 3
    # Black glow: centred shade, halo and a wider bloom; no backing.
    assert style.white_glow_enabled and style.white_glow_color == (0, 0, 0)
    assert style.black_glow_enabled and style.black_glow_color == (0, 0, 0)
    assert style.black_glow_blur_ratio < style.white_glow_blur_ratio
    assert style.shadow_alpha == 150 and style.shadow_offset == 0 and style.shadow_blur > 0
    assert style.white_glow_alpha == 150 and style.black_glow_alpha == 180
    # No outline: a white stroke made Inter Bold read too heavy.
    assert style.outline_width == 0 and style.outline_alpha == 0 and not style.backplate_enabled
    assert template.motion.word_reveal_duration_ms == 70 and template.motion.highlight_reveal_duration_ms == 70
    assert template.frame_exact_export and template.reading_line_anchor == ('center', .5)


def test_authored_black_glow_is_the_only_readability_support():
    from magic_hour_subtitles._3_creative.style.visual_style_plan import resolve_visual_style_plan
    video = VideoInfo(1282, 720, 30, 40.)
    template, style, _layout, _ = fixture(video)
    policy = resolve_visual_style_plan(video, style, caption_style_preset=template.preset,
                                       preset_source='template').contrast_policy
    # No adaptive shade, edge or backing that could switch on for some words only.
    assert not (policy.allow_shadow_strengthening or policy.allow_edge_strengthening or policy.allow_backing)


def test_blocks_are_one_line_or_two_balanced_rows_in_portrait():
    for video in (VideoInfo(1282, 720, 30, 40.), VideoInfo(1080, 1920, 30, 40.)):
        _template, style, layout, plans = fixture(video)
        engine = LayoutEngine(video, style, layout)
        portrait = video.height > video.width
        assert style.font_size == round(video.height * (.045 if portrait else .067))
        for plan in plans:
            assert len(plan.caption.words) <= 5
            assert all(line.alignment == 'center' for line in plan.resolved_lines)
            assert len(plan.resolved_lines) <= (3 if portrait else 1)
            width, _height = engine.measure_dynamic_caption(plan)
            assert width <= video.width
        if portrait:
            assert any(len(p.resolved_lines) == 2 for p in plans)


def test_a_wide_portrait_script_word_steps_down_instead_of_shrinking_the_line():
    from magic_hour_subtitles._3_creative.typography.typography import shadow_padding
    video = VideoInfo(720, 1280, 30, 40.)
    template, style, layout, plans = fixture(video, "a negative connotation? Have you not changed?")
    engine = LayoutEngine(video, style, layout, composition_policy=template.composition)
    budget = video.width - 2 * layout.margin_x - 2 * shadow_padding(style)
    accents = []
    for plan in plans:
        assert engine.measure_dynamic_caption(plan)[0] - 2 * shadow_padding(style) <= budget
        for k, role in enumerate(plan.resolved_word_styles):
            if k in plan.primary_span:
                accents.append(role.scale)
            else:
                assert role.scale == 1.
    assert accents and all(1. <= scale <= SCRIPT_SCALE for scale in accents)
    assert any(scale < SCRIPT_SCALE for scale in accents)


def test_three_long_words_take_a_lone_word_row_instead_of_shrinking():
    from magic_hour_subtitles._3_creative.style.script_word_treatments import _fit_portrait_line
    from magic_hour_subtitles._3_creative.typography.typography import shadow_padding
    video = VideoInfo(1886, 1060, 30, 40.)  # one authored row, nothing pre-wrapped
    template, style, layout, plans = fixture(video, "another command that")
    engine = LayoutEngine(video, style, layout, composition_policy=template.composition)
    plan = plans[0]
    assert len(plan.caption.words) == 3 and len(plan.resolved_lines) == 1
    single = engine._resolved_plan_engine(plan)
    tokens = single._dynamic_display_tokens(plan)
    words = list(enumerate(plan.caption.words))
    # Room for any one word, but for no two neighbours.
    pairs = min(single._dynamic_line_width(words[a:a + 2], plan, tokens) for a in (0, 1))
    alone = max(single._dynamic_line_width(words[a:a + 1], plan, tokens) for a in range(3))
    assert alone < pairs
    budget = (alone + pairs) / 2
    padding = shadow_padding(style)
    fitted = _fit_portrait_line(plan, engine, budget, padding)
    assert engine.measure_dynamic_caption(fitted)[0] - 2 * padding <= budget
    # The accent may step down, so two rows can be enough; one holds a single body word.
    assert any(row.word_end - row.word_start == 1 and row.word_start not in fitted.primary_span
               for row in fitted.resolved_lines) and len(fitted.resolved_lines) >= 2
    assert all(role.scale == 1. for k, role in enumerate(fitted.resolved_word_styles)
               if k not in fitted.primary_span)


def test_script_word_picker():
    # The reference's adverbs/quantifiers first, then measured stress, then length.
    assert script_word_index(['say', 'all', 'of', 'my']) is None
    assert script_word_index(["I'd", 'say', 'sort', 'of', 'more'], [.1, .2, .1, .1, .9]) is None
    assert script_word_index(['as', 'a', 'family,'], [.9, .1, .2]) == 2      # 'as' never carries it
    assert script_word_index(['we', 'had', 'this', 'amazing'], [.1, .8, .2, .3]) == 3
    assert script_word_index(['we', 'had', 'this', 'amazing']) == 3          # no audio: longest
    assert script_word_index(['the', 'photographer.']) == 1                # measurement owns long-word fit
    assert script_word_index(['home,']) == 0                               # content remains eligible


def test_script_keywords_cover_two_phrase_windows_without_changing_type():
    _template, _style, _layout, plans = fixture(VideoInfo(1282, 720, 30, 40.))
    picked = [i for i, p in enumerate(plans) if p.primary_span]
    assert picked
    from magic_hour_subtitles._3_creative.planning.caption_analysis import rank_content_keywords
    eligible = [i for i, p in enumerate(plans) if rank_content_keywords(p.caption)]
    assert len(picked) >= (len(eligible)+1)//2
    assert all(plans[i].primary_span or plans[i+1].primary_span
               for i in range(len(plans)-1) if i in eligible or i+1 in eligible)
    for plan in plans:
        roles = plan.resolved_word_styles
        for i, role in enumerate(roles):
            script = i in plan.primary_span
            assert role.scale == (SCRIPT_SCALE if script else 1.) and role.color == '#FFFFFF'
            assert role.font_path.endswith('DancingScript-Bold.ttf' if script else 'Inter_28pt-Bold.ttf')
            assert role.space_em == (SCRIPT_SPACE_EM if script else None)
    # Re-adaptation is idempotent and timing never changes.
    template = resolve_production_template(explicit_template='glow_script').template
    assert adapt_template_plans(plans, template) == plans
    assert [w for p in plans for w in p.caption.words] == words()


def _frames(video, faces_at):
    """Synthetic evidence: ``faces_at(t)`` gives the normalized face boxes at t."""
    import numpy as np
    from magic_hour_subtitles.core.models import FaceDirectionEvidence, FrameAnalysis
    empty = np.zeros((60, 100), dtype=np.uint8)
    frames = []
    for i in range(24):
        t = i * video.duration / 24
        boxes = faces_at(t)
        frames.append(FrameAnalysis(t, i, 100, 60, empty, empty, empty, empty,
                                    person_confidence=.9 if boxes else 0., face_boxes=boxes,
                                    face_directions=tuple(FaceDirectionEvidence(b, 'frontal', .9) for b in boxes)))
    return frames


def test_face_column_centres_on_the_speaker_and_overlays_the_face():
    from magic_hour_subtitles._3_creative.placement.placement import PlacementPlanner
    from magic_hour_subtitles._3_creative.style.platform_presets import resolve_platform_safe_area
    video = VideoInfo(1886, 1060, 30, 12.)
    layout = LayoutConfig(margin_x=151, margin_y=0)
    plans = analyze_captions([Caption([Word('steady', i * 2., i * 2. + .4), Word('words', i * 2. + .4, i * 2. + .8)])
                              for i in range(6)])
    sizes = [(400, 100)] * len(plans)
    area = resolve_platform_safe_area(None, video.width, video.height)
    one = (.35, .30, .55, .60)                 # face centre at 45% of the width
    two = ((.10, .3, .25, .6), (.65, .3, .80, .6))

    def faces_at(t):
        return (one,) if t < 6. else (one, one) if t < 8. else two

    placed = PlacementPlanner(video, layout, production=True).plan_reading_line(
        plans, _frames(video, faces_at), sizes, safe_area=area, anchor=('center', .5), face_column=True)
    centres = [p.placement.x + p.placement.width / 2 for p in placed]
    # One face: centred on its column at mid height, never pushed off it.
    assert all(abs(c - .45 * video.width) <= 1 for c in centres[:3])
    assert all(abs(p.placement.y + p.placement.height / 2 - 530) <= 1 for p in placed)
    assert {p.change_reason for p in placed[:3]} <= {'initial-reading-line', 'stable-reading-line'}
    # Two faces: the frame centre.
    assert abs(centres[5] - video.width / 2) <= 1
    # Without face_column the same face pushes the line off it.
    plain = PlacementPlanner(video, layout, production=True).plan_reading_line(
        plans, _frames(video, faces_at), sizes, safe_area=area, anchor=('center', .5))
    assert plain[0].change_reason == 'face-occlusion-shift'


def test_script_word_has_clear_air_from_body_words():
    from magic_hour_subtitles.core.models import Placement
    from magic_hour_subtitles._4_layout.text_measurement import measure_rendered_word_bounds
    video = VideoInfo(1886, 1060, 30, 40.)
    _template, style, layout, plans = fixture(video)
    plan = next(p for p in plans if p.primary_span and 0 < p.primary_span[0] < len(p.caption.words) - 1)
    engine = LayoutEngine(video, style, layout)
    width, height = engine.measure_dynamic_caption(plan)
    placed = engine.position_caption_snapshot(plan, Placement('x', (video.width - width) // 2, 400, width, height))
    bounds = [measure_rendered_word_bounds(style, word) for _i, word in sorted(placed)]
    gaps = [(bounds[i + 1][0] - bounds[i][2]) / style.font_size for i in range(len(bounds) - 1)]
    k = plan.primary_span[0]
    # Ink never touches: the script word sits further from its neighbours
    # than body words sit from each other.
    body = [g for i, g in enumerate(gaps) if k not in (i, i + 1)]
    assert min(gaps[k - 1], gaps[k]) >= SCRIPT_SPACE_EM - .04  # whole-pixel slots
    assert all(g < SCRIPT_SPACE_EM - .05 for g in body)


def test_face_side_rows_are_balanced_and_clear_a_lower_script_word():
    from dataclasses import replace
    from magic_hour_subtitles._3_creative.style.script_word_treatments import SCRIPT_ROW_GAP_EM, _balanced_rows
    video = VideoInfo(1886, 1060, 30, 40.)
    template, style, layout, plans = fixture(video)
    engine = LayoutEngine(video, style, layout, composition_policy=template.composition)
    plan = next(p for p in plans if len(p.caption.words) >= 4)
    width, _ = engine.measure_dynamic_caption(plan)
    rows = _balanced_rows(plan, engine, width * .65)
    assert rows is not None and len(rows.resolved_lines) == 2
    assert [w for line in rows.resolved_lines for w in line.indices] == list(range(len(plan.caption.words)))
    assert all(line.alignment == 'center' and line.word_end - line.word_start >= 2 for line in rows.resolved_lines)
    from magic_hour_subtitles._3_creative.typography.typography import shadow_padding
    # Callers pass a content budget; the measured box adds the shadow padding.
    assert engine.measure_dynamic_caption(rows)[0] - 2 * shadow_padding(style) <= width * .65
    assert _balanced_rows(plan, engine, width * .2) is None            # never three rows or a squeezed word
    # A script word on the lower row gets extra room above it.
    lower = rows.resolved_lines[1].word_start
    scripted = replace(plan, primary_span=(lower,))
    assert _balanced_rows(scripted, engine, width * .65).resolved_lines[0].gap_after_em == SCRIPT_ROW_GAP_EM
    assert rows.resolved_lines[0].gap_after_em == (SCRIPT_ROW_GAP_EM if plan.primary_span
                                                   and plan.primary_span[0] >= lower else 0.)


def test_face_side_wrap_lets_a_wide_script_word_take_its_own_row():
    from magic_hour_subtitles._3_creative.style.script_word_treatments import SCRIPT_ROW_MAX_ROWS, _balanced_rows
    video = VideoInfo(1886, 1060, 30, 40.)
    template, style, layout, plans = fixture(video, "I'd say memory of home")
    engine = LayoutEngine(video, style, layout, composition_policy=template.composition)
    plan = plans[0]
    assert [w.text for w in plan.caption.words][plan.primary_span[0]] == 'memory'
    script = plan.primary_span[0]
    single = engine._resolved_plan_engine(plan)
    words = list(enumerate(plan.caption.words))
    tokens = single._dynamic_display_tokens(plan)
    # Room for each body pair and the script word alone, but no neighbour.
    budget = max(single._dynamic_line_width(words[a:b], plan, tokens)
                 for a, b in ((0, script), (script, script + 1), (script + 1, 5))) + 1
    assert budget < single._dynamic_line_width(words[script - 1:script + 1], plan, tokens)
    assert _balanced_rows(plan, engine, budget) is None
    rows = _balanced_rows(plan, engine, budget, SCRIPT_ROW_MAX_ROWS)
    assert [(l.word_start, l.word_end) for l in rows.resolved_lines] == [(0, script), (script, script + 1), (script + 1, 5)]


def test_professions_are_not_suppressed_by_nearby_accents_or_letter_count():
    _, style, layout, plans = fixture(VideoInfo(1886,1060,25.9,15.),
        "My dad is a comedian. My mum is a photographer. Her passion is photography.")
    wanted = {"comedian", "photographer", "photography"}
    chosen = {p.caption.words[k].text.strip('.').lower() for p in plans for k in p.primary_span}
    assert wanted <= chosen
    assert script_word_index(["professional", "photographers"]) is not None


def test_long_script_keyword_fits_verified_safe_band_without_shrinking_body():
    from magic_hour_subtitles._3_creative.style.script_word_treatments import plan_script_word_face_side
    from magic_hour_subtitles._3_creative.style.platform_presets import resolve_platform_safe_area
    from magic_hour_subtitles._3_creative.placement.placement import PlacementPlanner
    from magic_hour_subtitles._1_understanding.occupancy.track import EMPTY_TRACK
    video=VideoInfo(1886,1060,30,12.)
    template,style,layout,plans=fixture(video,"a photographer so to us")
    frames=_frames(video,lambda t: ((.30,.15,.55,.70),(.72,.15,.88,.70)))
    area=resolve_platform_safe_area(None,video.width,video.height)
    engine=LayoutEngine(video,style,layout,composition_policy=template.composition)
    planner=PlacementPlanner(video,layout,production=True,face_side_only=True,safe_area=area)
    initial=planner.plan_fixed_face_side(plans,frames,[engine.measure_dynamic_caption(p) for p in plans])
    assert any(p.degraded for p in initial)
    fitted,placed=plan_script_word_face_side(plans,template,style=style,layout=layout,
        video_info=video,analyses=frames,occupancy_track=EMPTY_TRACK,safe_area=area,
        reading_line=initial,measure=engine.measure_dynamic_caption)
    assert all(not p.degraded for p in placed)
    for old,new in zip(plans,fitted):
        assert new.caption == old.caption and new.primary_span == old.primary_span
        assert all(role.scale == 1. for i,role in enumerate(new.resolved_word_styles) if i not in new.primary_span)
        assert all(1.4 <= new.resolved_word_styles[i].scale < 2. for i in new.primary_span)


def test_long_keyword_rewraps_beside_face_after_bounded_accent_fit():
    from magic_hour_subtitles._3_creative.style.script_word_treatments import plan_script_word_face_side
    from magic_hour_subtitles._3_creative.style.platform_presets import resolve_platform_safe_area
    from magic_hour_subtitles._3_creative.placement.placement import PlacementPlanner
    from magic_hour_subtitles._1_understanding.occupancy.track import EMPTY_TRACK
    video=VideoInfo(1886,1060,30,12.)
    template,style,layout,plans=fixture(video,"a photographer so to us")
    frames=_frames(video,lambda t: ((.27,.05,.55,.70),))
    area=resolve_platform_safe_area(None,video.width,video.height)
    engine=LayoutEngine(video,style,layout,composition_policy=template.composition)
    planner=PlacementPlanner(video,layout,production=True,face_side_only=True,safe_area=area)
    initial=planner.plan_fixed_face_side(plans,frames,[engine.measure_dynamic_caption(p) for p in plans])
    assert initial[0].degraded
    fitted,placed=plan_script_word_face_side(plans,template,style=style,layout=layout,
        video_info=video,analyses=frames,occupancy_track=EMPTY_TRACK,safe_area=area,
        reading_line=initial,measure=engine.measure_dynamic_caption)
    assert not placed[0].degraded and placed[0].placement.name == 'FACE_RIGHT'
    assert len(fitted[0].resolved_lines) == 2
    assert 1.4 <= fitted[0].resolved_word_styles[1].scale < 2.
    assert all(role.scale == 1. for i,role in enumerate(fitted[0].resolved_word_styles) if i != 1)
    assert fitted[0].caption == plans[0].caption


def _lettering(video, *rects):
    from magic_hour_subtitles._1_understanding.occupancy.track import (EMPTY_TRACK, OccupancyClass,
                                                                       OccupancyRegion, OccupancyTrack)
    return OccupancyTrack(EMPTY_TRACK.schema_version, tuple(
        OccupancyRegion(rect, 'burned_text', OccupancyClass.FORBIDDEN, 1., 0., video.duration, 'test', ())
        for rect in rects))


def _place_over(rects, text="Close to them. I'd say more than a memory"):
    from magic_hour_subtitles._3_creative.style.script_word_treatments import plan_script_word_face_side
    from magic_hour_subtitles._3_creative.style.platform_presets import resolve_platform_safe_area
    video = VideoInfo(1920, 1080, 24, 12.)
    template, style, layout, plans = fixture(video, text)
    engine = LayoutEngine(video, style, layout, composition_policy=template.composition)
    fitted, placed = plan_script_word_face_side(plans, template, style=style, layout=layout,
        video_info=video, analyses=_frames(video, lambda t: ()), occupancy_track=_lettering(video, *rects),
        safe_area=resolve_platform_safe_area(None, video.width, video.height),
        reading_line=None, measure=engine.measure_dynamic_caption)
    return video, plans, fitted, placed


def _covers(video, placement, rect):
    x0, y0, x1, y1 = (rect[0] * video.width, rect[1] * video.height,
                      rect[2] * video.width, rect[3] * video.height)
    return (placement.x < x1 and placement.x + placement.width > x0
            and placement.y < y1 and placement.y + placement.height > y0)


def test_a_shot_keeps_one_caption_line():
    video, _plans, _fitted, placed = _place_over(())
    assert TEMPLATE_CATALOG['glow_script'].face_side_shot_hold == 'fixed'
    centres = [p.placement.y + p.placement.height / 2 for p in placed]
    assert max(centres) - min(centres) <= 1  # One line, to the pixel snap.


def test_a_large_card_moves_the_whole_shot_clear_of_it():
    card = (.15, .35, .85, .92)
    video, _plans, _fitted, placed = _place_over((card,))
    assert all(not _covers(video, p.placement, card) and not p.degraded for p in placed)
    assert {p.fallback_reason for p in placed} == {'source-lettering:clear-line'}
    centres = [p.placement.y + p.placement.height / 2 for p in placed]
    assert max(centres) - min(centres) <= 1  # One line, to the pixel snap.


def test_full_height_lettering_sends_a_short_line_to_a_column_without_shrinking_body_type():
    credits = (.40, .05, .95, .93)
    video, plans, fitted, placed = _place_over((credits,), "Yeah, I know.")
    assert all(not _covers(video, p.placement, credits) for p in placed)
    assert {p.fallback_reason for p in placed} == {'source-lettering:column-left'}
    for old, new in zip(plans, fitted):
        assert new.caption == old.caption
        assert all(role.scale == 1. for k, role in enumerate(new.resolved_word_styles) if k not in new.primary_span)


def test_lettering_with_no_free_spot_stays_disclosed():
    video, _plans, _fitted, placed = _place_over(((.05, .05, .95, .93),))
    assert all(p.degraded for p in placed)
    assert not any('source-lettering' in (p.fallback_reason or '') for p in placed)
