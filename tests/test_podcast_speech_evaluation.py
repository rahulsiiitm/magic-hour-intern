"""Evaluation calculations must not invent policy events or alter rendered states."""
from dataclasses import replace
import pytest
from magic_hour_subtitles.core.models import SubtitleState, RenderedWord
from scripts.benchmark.evaluate_podcast_speech import anchor_metrics, temporal_flags, nonposition_signature, group_states
from test_podcast_placement import _make_plan


def row(**updates):
    result=dict(start=0.,end=.5,visible_start=.03,visible_end=.6,speech_duration=.5,
                anchor="LEFT_MIDDLE",switched=False,reversal=False,fallback=False,
                reason="current_best",decision={"score_improvement":0.},audit_samples=[],
                heuristics=[],speech_cut_times=[],visible_cut_times=[],composition_change_times=[])
    result.update(updates)
    return result


def test_hold_metric_accounts_for_terminal_run_and_silence():
    a=row(visible_start=1,visible_end=2)
    b=row(start=4,visible_start=4,visible_end=5)
    c=row(start=7,visible_start=7,visible_end=9,switched=True,reason="unsafe_escape")
    result=anchor_metrics([a,b,c])
    assert result["anchor_hold_seconds"]==[6,2]
    assert result["average_anchor_hold_seconds"]==4
    assert result["unsafe_escapes"]==1
    assert result["no_visible_audit_samples"]==3


def test_late_hold_intrusion_is_separate_from_speech_cut():
    r=row(end=1,visible_end=4,visible_cut_times=[2],
          audit_samples=[dict(time=.5,unsafe=False),dict(time=2.2,unsafe=True)])
    flags=temporal_flags(r,None,None)
    assert "became_unsafe_during_long_hold" in flags
    assert "unsafe_after_speech_end" in flags
    assert "caption_spans_detected_cut" not in flags
    assert "visible_span_crosses_detected_cut" in flags


def test_hold_block_requires_clear_improvement_and_correct_reason():
    r=row(reason="minimum_hold",decision={"score_improvement":.21})
    assert "hold_blocked_clear_improvement" in temporal_flags(r,None,None)
    assert "hold_blocked_clear_improvement" not in temporal_flags(row(reason="minimum_hold",decision={"score_improvement":.19}),None,None)


def test_short_switch_and_repeated_beats():
    a=row(start=0)
    b=row(start=.5,switched=True)
    c=row(start=1,switched=True)
    flags=temporal_flags(c,b,a)
    assert "short_caption_switch" in flags
    assert "repeated_speech_beat_switch" in flags


def test_render_signature_only_ignores_translation():
    state=SubtitleState([RenderedWord("word",10,20,raw_start=1,raw_end=2)],start=1,end=2)
    moved=replace(state,rendered_words=[replace(state.rendered_words[0],x=100,y=200)])
    assert nonposition_signature([state])==nonposition_signature([moved])
    assert nonposition_signature([state])!=nonposition_signature([replace(moved,end=3)])
    assert nonposition_signature([state])!=nonposition_signature([replace(moved,rendered_words=[replace(moved.rendered_words[0],scale=2)])])


def test_visible_state_grouping_uses_word_identity():
    plans=[_make_plan("one",1,2),_make_plan("two",3,4)]
    states=[SubtitleState([RenderedWord("two",10,10,raw_start=3,raw_end=4)],start=3,end=4)]
    assert group_states(plans,states)==[[],states]
    mixed=SubtitleState([RenderedWord("one",0,0,raw_start=1,raw_end=2),RenderedWord("two",0,0,raw_start=3,raw_end=4)])
    with pytest.raises(ValueError,match="multiple captions"):
        group_states(plans,[mixed])
