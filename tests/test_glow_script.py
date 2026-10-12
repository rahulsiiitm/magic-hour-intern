"""Glow script (VEED glow + script word) identity, segmentation and script-word grammar."""
from src.core.models import Caption, LayoutConfig, StyleConfig, VideoInfo, Word
from src._2_speech.caption_chunker import chunk_clause_char_blocks, split_long_captions
from src._3_creative.planning.caption_analysis import analyze_captions
from src._3_creative.style.caption_style_presets import apply_caption_style_preset
from src._3_creative.style.script_word_treatments import SCRIPT_SCALE, SCRIPT_SPACE_EM, script_word_index
from src._3_creative.style.template_adaptation import adapt_template_plans, apply_template_execution_settings
from src._3_creative.style.template_registry import (EXPERIMENTAL_TEMPLATE_IDS, LAUNCH_TEMPLATE_IDS,
                                                     resolve_production_template)
from src._3_creative.typography.typography import FONT_REGISTRY
from src._4_layout.layout import LayoutEngine, resolve_visual_config

TEXT = ("Close to them. I'd say sort of more than a memory, it is a feeling that we share "
        "and I can say all of my brothers had it. We were always there for each other")


def words(text=TEXT, step=.3):
    return [Word(t, .2 + i * step, .2 + i * step + .25) for i, t in enumerate(text.split())]


def test_short_clause_fillers_use_shared_readable_duration_merge():
    from src._2_speech.caption_chunker import _merge_flashing_clause_blocks, MIN_CLAUSE_DISPLAY_SECONDS
    raw=[Word('No,',0,.1),Word('Uh,',.1,.2),Word('not',.2,.4),Word('today.',.4,.7)]
    blocks=chunk_clause_char_blocks(raw,min_chars=0,max_chars=26)
    blocks=_merge_flashing_clause_blocks(split_long_captions(blocks,max_words=5),26)
    assert len(blocks)==1 and blocks[0].words==raw
    assert MIN_CLAUSE_DISPLAY_SECONDS==.35
    separated=chunk_clause_char_blocks([Word('No,',0,.1),Word('later.',2,2.7)],min_chars=0,max_chars=26)
    assert len(separated)==2  # Never merge across a real speech pause.


def test_short_clause_redistributes_next_prefix_when_whole_merge_exceeds_budget():
    from src._2_speech.caption_chunker import _merge_flashing_clause_blocks
    raw=[Word(t,s,s+.15) for t,s in zip('have you not changed? Like, this is a good thing.'.split(),
                                      (6.61,6.8,7.1,7.24,7.88,8.14,8.38,8.5,8.57,8.7))]
    blocks=_merge_flashing_clause_blocks([Caption(raw[:4]),Caption(raw[4:5]),Caption(raw[5:])],26)
    assert [w for c in blocks for w in c.words] == raw
    assert all(len(' '.join(w.text for w in c.words)) <=26 for c in blocks)
    assert all(b.start-a.start >=.35 for a,b in zip(blocks,blocks[1:]))
    assert [w.text for w in blocks[1].words] == ['Like,','this']


def test_white_glow_gains_dark_support_only_on_bright_backgrounds():
    import numpy as np
    from src.core.models import FrameAnalysis
    from src._3_creative.style.readability import apply_local_readability_support
    from src._3_creative.style.visual_style_plan import ContrastPolicy
    video=VideoInfo(1280,720,30,4.)
    template,style,layout,plans=fixture(video,'readable bright words')
    states=LayoutEngine(video,style,layout).build_dynamic_states(plans)
    state=states[-1]
    for luma in (35,220):
        gray=np.full((90,160),luma,np.uint8)
        frame=FrameAnalysis(state.start,0,160,90,gray,gray,gray,gray_map=gray)
        boxes=[[(0,0,1280,720)]*len(state.rendered_words)]
        after,records=apply_local_readability_support([state],style,video,[frame],boxes,ContrastPolicy())
        if luma<135:
            assert after[0] is state
        else:
            assert records[0]['treatment']=='dark_shadow'
            resolved=after[0].visual_style
            assert resolved.shadow_alpha>=220 and resolved.shadow_color=='#000000'
            assert resolved.white_glow_enabled and resolved.black_glow_color==(255,255,255)
            assert [w.text for w in after[0].rendered_words]==[w.text for w in state.rendered_words]


def fixture(video, text=TEXT):
    template = resolve_production_template(explicit_template='glow_script').template
    style, layout = resolve_visual_config(video, StyleConfig(style_v3=True), LayoutConfig())
    style = apply_caption_style_preset(style, template.preset)
    style, layout = apply_template_execution_settings(style, layout, template, video)
    captions = split_long_captions(chunk_clause_char_blocks(words(text), min_chars=0, max_chars=26),
                                   max_words=5)
    plans = adapt_template_plans(analyze_captions(captions), template, style=style, layout=layout,
                                 video_info=video)
    return template, style, layout, plans


def test_identity_fonts_and_glow():
    template, style, layout, _ = fixture(VideoInfo(1282, 720, 30, 40.))
    assert 'glow_script' in EXPERIMENTAL_TEMPLATE_IDS and 'glow_script' not in LAUNCH_TEMPLATE_IDS
    body, script = FONT_REGISTRY[template.preset.primary_font], FONT_REGISTRY[template.preset.hero_font]
    assert body.path.name == 'Inter_28pt-Bold.ttf' and script.path.name == 'PinyonScript-Regular.ttf'
    assert style.font_size == round(720 * .061) and layout.max_lines == 3
    # White halo under a white bloom: no shade, dark glow or backing.
    assert style.white_glow_enabled and style.white_glow_color == (255, 255, 255)
    assert style.black_glow_enabled and style.black_glow_color == (255, 255, 255)
    assert style.black_glow_blur_ratio < style.white_glow_blur_ratio and style.shadow_alpha == 0
    # A thin white outline sharpens the glyphs.
    assert style.outline_width == round(720 * .061 * .035) and style.outline_color == '#FFFFFF'
    assert style.outline_alpha == 255 and not style.backplate_enabled
    assert template.motion.word_reveal_duration_ms == 0 and template.motion.highlight_reveal_duration_ms == 70
    assert template.frame_exact_export and template.reading_line_anchor == ('center', .5)


def test_blocks_are_one_line_or_two_balanced_rows_in_portrait():
    for video in (VideoInfo(1282, 720, 30, 40.), VideoInfo(1080, 1920, 30, 40.)):
        _template, style, layout, plans = fixture(video)
        engine = LayoutEngine(video, style, layout)
        portrait = video.height > video.width
        assert style.font_size == round(video.height * (.045 if portrait else .061))
        for plan in plans:
            assert len(plan.caption.words) <= 5
            assert all(line.alignment == 'center' for line in plan.resolved_lines)
            assert len(plan.resolved_lines) <= (3 if portrait else 1)
            width, _height = engine.measure_dynamic_caption(plan)
            assert width <= video.width
        if portrait:
            assert any(len(p.resolved_lines) == 2 for p in plans)


def test_script_word_picker():
    # The reference's adverbs/quantifiers first, then measured stress, then length.
    assert script_word_index(['say', 'all', 'of', 'my']) == 1
    assert script_word_index(["I'd", 'say', 'sort', 'of', 'more'], [.1, .2, .1, .1, .9]) == 2
    assert script_word_index(['as', 'a', 'family,'], [.9, .1, .2]) == 2      # 'as' never carries it
    assert script_word_index(['we', 'had', 'this', 'amazing'], [.1, .8, .2, .3]) == 1
    assert script_word_index(['we', 'had', 'this', 'amazing']) == 3          # no audio: longest
    assert script_word_index(['the', 'photographer.']) is None              # too long for one line
    assert script_word_index(['home,']) is None                             # single word stays plain


def test_every_phrase_has_a_sized_script_word():
    _template, _style, _layout, plans = fixture(VideoInfo(1282, 720, 30, 40.))
    picked = [i for i, p in enumerate(plans) if p.primary_span]
    # Every phrase with an eligible word carries one (here all but one).
    assert picked == [i for i, p in enumerate(plans)
                      if script_word_index([w.text for w in p.caption.words]) is not None]
    assert len(picked) >= len(plans) - 2
    for plan in plans:
        roles = plan.resolved_word_styles
        for i, role in enumerate(roles):
            script = i in plan.primary_span
            assert role.scale == (SCRIPT_SCALE if script else 1.) and role.color == '#FFFFFF'
            assert role.font_path.endswith('PinyonScript-Regular.ttf' if script else 'Inter_28pt-Bold.ttf')
            assert role.space_em == (SCRIPT_SPACE_EM if script else None)
    # Re-adaptation is idempotent and timing never changes.
    template = resolve_production_template(explicit_template='glow_script').template
    assert adapt_template_plans(plans, template) == plans
    assert [w for p in plans for w in p.caption.words] == words()


def _frames(video, faces_at):
    """Synthetic evidence: ``faces_at(t)`` gives the normalized face boxes at t."""
    import numpy as np
    from src.core.models import FaceDirectionEvidence, FrameAnalysis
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
    from src._3_creative.placement.placement import PlacementPlanner
    from src._3_creative.style.presets import resolve_platform_safe_area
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
    from src.core.models import Placement
    from src._4_layout.text_measurement import measure_rendered_word_bounds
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
    from src._3_creative.style.script_word_treatments import SCRIPT_ROW_GAP_EM, _balanced_rows
    video = VideoInfo(1886, 1060, 30, 40.)
    template, style, layout, plans = fixture(video)
    engine = LayoutEngine(video, style, layout, composition_policy=template.composition)
    plan = next(p for p in plans if len(p.caption.words) >= 4)
    width, _ = engine.measure_dynamic_caption(plan)
    rows = _balanced_rows(plan, engine, width * .65)
    assert rows is not None and len(rows.resolved_lines) == 2
    assert [w for line in rows.resolved_lines for w in line.indices] == list(range(len(plan.caption.words)))
    assert all(line.alignment == 'center' and line.word_end - line.word_start >= 2 for line in rows.resolved_lines)
    from src._3_creative.typography.typography import shadow_padding
    # Callers pass a content budget; the measured box adds the shadow padding.
    assert engine.measure_dynamic_caption(rows)[0] - 2 * shadow_padding(style) <= width * .65
    assert _balanced_rows(plan, engine, width * .2) is None            # never three rows or a squeezed word
    # A script word on the lower row gets extra room above it.
    lower = rows.resolved_lines[1].word_start
    scripted = replace(plan, primary_span=(lower,))
    assert _balanced_rows(scripted, engine, width * .65).resolved_lines[0].gap_after_em == SCRIPT_ROW_GAP_EM
    assert rows.resolved_lines[0].gap_after_em == (SCRIPT_ROW_GAP_EM if plan.primary_span
                                                   and plan.primary_span[0] >= lower else 0.)
