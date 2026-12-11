"""Footage edits (Luxe): whip blurs and exposure flashes on cuts."""
from __future__ import annotations

from types import SimpleNamespace

from magic_hour_subtitles._3_creative.motion import footage_moves as moves
from magic_hour_subtitles._3_creative.style.keyword_card_treatments import LUXE
from magic_hour_subtitles._5_render import footage_edit

MOTION = LUXE.footage


def analyses(cuts=(4., 8.), duration=12.):
    return [SimpleNamespace(timestamp=t / 10, scene_cut=any(abs(t / 10 - c) < 1e-9 for c in cuts))
            for t in range(int(duration * 10))]


def test_cuts_alternate_whip_and_flash_starting_with_a_whip():
    edit = moves.plan_footage_moves(analyses(cuts=(4., 8., 10.)), 12., MOTION)
    assert [w[0] for w in edit["whips"]] == [4., 10.] and [f[0] for f in edit["flashes"]] == [8.]


def test_no_cuts_no_edit():
    assert moves.plan_footage_moves(analyses(cuts=()), 12., MOTION) == {"whips": (), "flashes": ()}


def test_whip_filters_peak_on_the_cut_frame():
    text = footage_edit.whip_filters({"whips": ((2., .1, .1, 20.),)}, 1000, 30.)
    radii = [float(part.split("radius=")[1].split(":")[0]) for part in text.split(",dblur")]
    assert len(radii) == 7 and max(radii) == radii[3] == 100.
    assert "between(t,1.983333" in text and footage_edit.whip_filters(None, 1000, 30.) == ""


def test_flash_filters_peak_on_the_cut_and_fade_out():
    filters = footage_edit.flash_filters({"flashes": ((2., .2, .5),)}, 30.)
    amounts = [float(f.split("*")[1].split("'")[0]) for f in filters]
    assert amounts[0] == .5 and amounts == sorted(amounts, reverse=True) and len(filters) == 6
    assert "between(t,1.983333" in filters[0] and footage_edit.flash_filters(None, 30.) == []


def test_edited_frames_keep_their_size_and_clock(tmp_path):
    from magic_hour_subtitles._0_media.ffmpeg import get_video_info, run_ffmpeg
    edit = {"whips": ((.3, .1, .1, 20.),), "flashes": ((.6, .2, .5),)}
    output = tmp_path / "edited.mp4"
    run_ffmpeg("-y", "-f", "lavfi", "-i", "testsrc=size=64x96:rate=30:duration=1",
               "-vf", ",".join([*footage_edit.flash_filters(edit, 30.), footage_edit.whip_filters(edit, 64, 30.)]),
               "-pix_fmt", "yuv420p", str(output))
    info = get_video_info(output)
    assert (info.width, info.height) == (64, 96) and abs(info.duration - 1.) < .05


def test_a_saved_plan_keeps_the_footage_edit():
    import json
    from magic_hour_subtitles._3_creative.creative_plan_io import _execution_decode, _execution_encode
    edit = moves.plan_footage_moves(analyses(), 12., MOTION)
    saved = json.loads(json.dumps(_execution_encode({"footage_edit": edit})))
    assert _execution_decode(saved)["footage_edit"] == edit
