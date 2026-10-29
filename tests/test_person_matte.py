from __future__ import annotations

import numpy as np
import pytest

from magic_hour_subtitles._1_understanding.person_matte import (
    TEMPORAL_MAX_CHANGE, DensePersonMatte, attach_foreground, guided_filter, refine_edge_band, smooth_edge_band)


class FakeCapture:
    """Frames with irregular presentation times, as in variable-rate sources."""

    def __init__(self, times):
        self.times, self.index = times, -1

    def grab(self):
        self.index += 1
        return self.index < len(self.times)

    def retrieve(self):
        return True, np.full((2, 2, 3), self.index, dtype=np.uint8)

    def get(self, _prop):
        return self.times[self.index] * 1000.


def matte_over(times):
    matte = DensePersonMatte.__new__(DensePersonMatte)
    matte._capture = FakeCapture(times)
    matte._frame, matte._pending, matte._last_request = None, None, float("-inf")
    return matte


def test_frames_are_chosen_by_presentation_time_not_nominal_rate():
    # A nominal 23 fps index would put frame 3 at 0.13 s; it is shown at 0.40 s.
    matte = matte_over([0., .05, .10, .40, .45])
    assert matte._frame_at(.0)[0, 0, 0] == 0
    assert matte._frame_at(.13)[0, 0, 0] == 2
    assert matte._frame_at(.39)[0, 0, 0] == 2
    assert matte._frame_at(.40)[0, 0, 0] == 3
    assert matte._frame_at(9.)[0, 0, 0] == 4


def test_timestamps_must_not_decrease():
    matte = matte_over([0., .1, .2])
    matte._frame_at(.15)
    with pytest.raises(ValueError):
        matte._frame_at(.05)


def test_guided_filter_snaps_a_blurry_mask_to_the_guide_edge():
    guide = np.zeros((40, 40), np.float32)
    guide[:, 20:] = 1.
    coarse = np.clip((np.arange(40, dtype=np.float32) - 14) / 12, 0, 1)[None].repeat(40, 0)
    refined = guided_filter(guide, coarse, 4, 1e-3)
    assert refined[20, 12] < .1 and refined[20, 27] > .9
    assert np.abs(refined[20, 21] - refined[20, 18]) > np.abs(coarse[20, 21] - coarse[20, 18])


def test_unknown_backend_is_rejected_before_any_model_loads():
    with pytest.raises(ValueError, match="backend"):
        DensePersonMatte("missing.mp4", output_width=4, output_height=4, backend="matanyone")


def test_tracked_backend_resets_at_analysed_cuts_only():
    matte = DensePersonMatte.__new__(DensePersonMatte)
    matte.backend, matte._cuts = "sam2", [1.0, 2.5]
    assert matte.scene_cut_between(.5, 1.0)
    assert not matte.scene_cut_between(1.0, 2.0)
    assert matte.scene_cut_between(2.6, 2.4)
    matte.backend = "yolo"
    assert not matte.scene_cut_between(.5, 1.0)


def test_edge_band_keeps_the_tracked_core_and_background():
    tracked = np.zeros((40, 40), bool)
    tracked[10:30, 10:30] = True
    matte = np.full((40, 40), .5, np.float32)
    alpha, band = refine_edge_band(tracked, matte, 3)
    assert alpha[20, 20] == 1. and alpha[0, 0] == 0.
    assert alpha[10, 20] == .5 and band[10, 20] and not band[20, 20] and not band[0, 0]


def test_edge_smoothing_settles_shimmer_but_follows_motion():
    band = np.ones((1, 3), bool)
    band[0, 2] = False
    previous = np.array([[.4, .0, .0]], np.float32)
    current = np.array([[.5, .9, .3]], np.float32)
    smoothed = smooth_edge_band(current, previous, band)
    assert previous[0, 0] < smoothed[0, 0] < current[0, 0]
    assert abs(current[0, 1] - previous[0, 1]) >= TEMPORAL_MAX_CHANGE and smoothed[0, 1] == current[0, 1]
    assert smoothed[0, 2] == current[0, 2]
    assert smooth_edge_band(current, None, band) is current


def test_foreground_touching_the_person_stays_in_front_and_the_rest_does_not():
    tracked = np.zeros((40, 40), bool)
    tracked[5:35, 10:20] = True
    matte = np.zeros((40, 40), np.float32)
    matte[5:35, 10:20] = .9
    matte[15:20, 20:30] = .8  # a microphone in front of the person, touching them
    matte[30:38, 32:38] = .9  # a mug on the desk, apart from them
    kept = attach_foreground(tracked, matte)
    assert kept[17, 25] and not kept[34, 35] and kept[tracked].all()
    assert (attach_foreground(tracked, np.zeros_like(matte)) == tracked).all()


def tracked_matte_over(times, cuts=()):
    matte = matte_over(times)
    matte.backend, matte._cuts, matte._frame_interval = "sam2", list(cuts), .1
    matte.output_width = matte.output_height = 2
    matte._track, matte._previous_alpha, matte.tracked = "running", None, []

    def track(frame):
        matte.tracked.append(int(frame[0, 0, 0]))
        return np.ones((2, 2), np.float32)
    matte._tracked_alpha = track
    return matte


def test_a_gap_in_requests_restarts_tracking_with_a_preroll():
    matte = tracked_matte_over([round(.1 * k, 1) for k in range(12)])
    matte.mask_at(0.)
    matte.mask_at(.1)
    matte.mask_at(.8)  # gap: frames 5-7 are tracked first, then frame 8
    assert matte.tracked == [0, 1, 5, 6, 7, 8]
    assert matte._track is None  # re-seeded (the stub does not start a track)


def test_the_preroll_stops_at_the_previous_request_and_at_cuts():
    matte = tracked_matte_over([round(.1 * k, 1) for k in range(12)])
    matte.mask_at(.4)
    matte.mask_at(.7)
    assert matte.tracked == [4, 5, 6, 7]  # the pre-roll's 0.4 s is the previous request
    matte = tracked_matte_over([round(.1 * k, 1) for k in range(12)], cuts=[.65])
    matte.mask_at(.1)
    matte.mask_at(.9)
    assert matte.tracked == [1, 9]  # the cut resets tracking; no pre-roll across it
