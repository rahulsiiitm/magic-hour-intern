"""WordTransform execution on a single word's layer (renderer.apply_word_transform)."""

import numpy as np
import pytest

from magic_hour_subtitles._5_render.renderer import apply_word_transform
from magic_hour_subtitles.core.models import WordTransform


def word_layer():
    layer = np.zeros((200, 300, 4), np.uint8)
    layer[80:120, 100:220] = (240, 14, 14, 255)  # a red bar standing in for a word
    return layer


def centroid(layer):
    a = layer[..., 3].astype(float)
    ys, xs = np.indices(a.shape)
    return (xs * a).sum() / a.sum(), (ys * a).sum() / a.sum()


def tilt(layer):
    ys, xs = np.nonzero(layer[..., 3] > 127)
    pts = np.column_stack([xs, ys]).astype(float)
    vals, vecs = np.linalg.eigh(np.cov((pts - pts.mean(axis=0)).T))
    axis = vecs[:, np.argmax(vals)]
    return np.degrees(np.arctan2(axis[1], axis[0])) % 180


def test_identity_leaves_the_word_in_place():
    layer = word_layer()
    out = apply_word_transform(layer, WordTransform())
    assert np.abs(out.astype(int) - layer).max() <= 1


def test_offsets_are_sub_pixel():
    x, y = centroid(word_layer())
    nx, ny = centroid(apply_word_transform(word_layer(), WordTransform(dx=10.5, dy=-3.25)))
    assert nx - x == pytest.approx(10.5, abs=.05)
    assert ny - y == pytest.approx(-3.25, abs=.05)


def test_rotation_is_clockwise_degrees_about_the_ink_centre():
    out = apply_word_transform(word_layer(), WordTransform(rotation=10.))
    assert tilt(out) == pytest.approx(10., abs=.5)
    assert centroid(out) == pytest.approx(centroid(word_layer()), abs=.5)


def test_scale_grows_the_ink_about_its_centre():
    out = apply_word_transform(word_layer(), WordTransform(scale=1.3))
    xs = np.nonzero(out[..., 3].max(axis=0) > 127)[0]
    assert xs.max() - xs.min() + 1 == pytest.approx(120 * 1.3, abs=2)


def test_motion_blur_smears_along_its_direction_only():
    out = apply_word_transform(word_layer(), WordTransform(motion_blur=40.))
    cols = np.nonzero(out[..., 3].max(axis=0) > 0)[0]
    rows = np.nonzero(out[..., 3].max(axis=1) > 0)[0]
    assert cols.max() - cols.min() + 1 >= 120 + 36  # longer sideways
    assert rows.max() - rows.min() + 1 <= 40 + 2  # not taller
    assert out[..., 3].astype(float).sum() == pytest.approx(word_layer()[..., 3].astype(float).sum(), rel=.02)


def test_blurred_edges_keep_the_word_colour():
    out = apply_word_transform(word_layer(), WordTransform(blur=4., motion_blur=20.))
    edge = (out[..., 3] > 10) & (out[..., 3] < 245)
    assert edge.any()
    assert np.abs(out[edge][:, :3].astype(int) - (240, 14, 14)).max() <= 2  # no dark fringe


def test_a_word_moved_off_the_frame_is_clipped():
    out = apply_word_transform(word_layer(), WordTransform(dx=-150.))  # bar now spans x -50..70
    assert out[..., 3][:, 75:].max() == 0
    assert out[..., 3].max() > 0


def test_invalid_values_fail():
    with pytest.raises(ValueError):
        WordTransform(scale=0.)
    with pytest.raises(ValueError):
        WordTransform(blur=-1.)


def test_glow_spreads_the_glow_colour_behind_the_word_and_fades_with_distance():
    out = apply_word_transform(word_layer(), WordTransform(glow_color="#000000", glow_sigma=4., glow_alpha=.6))
    assert tuple(out[100, 160]) == (240, 14, 14, 255)  # the word itself is unchanged
    near, far = out[100, 223], out[100, 232]  # 3 and 12 px right of the ink
    assert tuple(near[:3]) == (0, 0, 0) and 20 < near[3] < 120  # dark, partly opaque (about 11% here)
    assert far[3] < near[3] / 4  # fading out
    assert out[100, 260, 3] == 0  # gone well away from it


def test_a_glow_needs_a_size_and_strength():
    with pytest.raises(ValueError):
        WordTransform(glow_color="#FF0000", glow_sigma=0., glow_alpha=.5)

