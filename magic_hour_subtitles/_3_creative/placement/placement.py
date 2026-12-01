"""Deterministic caption placement from reduced visual-analysis maps."""

from __future__ import annotations

from dataclasses import dataclass, replace
from contextlib import contextmanager
from math import hypot
from bisect import bisect_left, bisect_right

import cv2
import numpy as np

from magic_hour_subtitles.core.models import (
    CaptionPlan,
    FrameAnalysis,
    LayoutConfig,
    Placement,
    PlacementPlan,
    VideoInfo,
)
from ..style.content_style_policies import (
    CaptionBehaviorPolicy,
    CaptionStability,
    PlacementPolicyType,
)
from magic_hour_subtitles._1_understanding.vision import derive_upper_person_region
from magic_hour_subtitles._1_understanding.occupancy.track import (
    CONFIDENCE_MEDIUM,
    OccupancyTrack,
    candidate_overlap_severity,
    evaluate_candidate,
)


CANDIDATE_NAMES = (
    "top-left", "top-center", "top-right",
    "middle-left", "middle-right",
    "bottom-left", "bottom-center", "bottom-right",
)
PERSON_SAFE_THRESHOLD = 0.30
# Portrait person rescue: mean person-mask share of a block's box that counts
# as covering a body.
PORTRAIT_RESCUE_PERSON_COVER = .15
# Person head avoidance: a person-mask component without a verified face
# (mask, helmet, silhouette) protects its top share as a head box; the box is
# never taller than the component is wide. Tiny components are ignored.
PERSON_HEAD_SHARE = .40
PERSON_HEAD_MIN_AREA = .01
HEAD_SAFE_THRESHOLD = 0.24
ADAPTIVE_HEAD_SAFE_THRESHOLD = 0.03
PERSON_TIE_TOLERANCE = 0.03
NO_PERSON_CONTEXT_THRESHOLD = 0.03
PLACEMENT_CHANGE_THRESHOLD = 0.08
NO_PERSON_HYSTERESIS = PLACEMENT_CHANGE_THRESHOLD
NO_PERSON_QUALITY_TIE_BAND = 0.025
FOREGROUND_SAFE_THRESHOLD = 0.35
CLUTTER_UNSAFE_THRESHOLD = 0.65
MOTION_UNSAFE_THRESHOLD = 0.60
# Centered reading line: block center as a fraction of frame height. Portrait
# sits above the vertical-feed UI band; landscape uses the lower third.
# Face-side shot boundaries: mean gray-map change between consecutive analyzed
# frames that marks a cut, and a main-face size change that marks a new subject.
FACE_SIDE_CUT_DIFFERENCE = .10
# A smaller change still marks a cut when it is an isolated spike: at least the
# floor and this many times the change on either side (dark same-set shots).
FACE_SIDE_CUT_SPIKE_FLOOR = .04
FACE_SIDE_CUT_SPIKE_RATIO = 8.
# Holding per shot, a picture-change cut the vision pass did not report counts
# only with no other change this close: fast motion (anime action, camera pans)
# trips the picture test sample after sample, and each would move the captions.
SHOT_HOLD_LONE_CUT_SECONDS = .3
FACE_SIDE_SIZE_CHANGE = 1.25
FACE_SIDE_MOVE_THRESHOLD = .12
# Share of a block's visible frames that must contain a confident face.
FACE_SIDE_MIN_PRESENCE = .5
# A second confident face at least this share of the largest face's height
# makes a two-person shot: text stays centered instead of favouring either
# person. Smaller faces (thumbnails, posters) keep the lip-motion check.
TWO_PERSON_FACE_RATIO = .5
# Text line within the (margin-expanded) face box: lip level, so a caption
# reads like a speech bubble beside the speaker's mouth.
FACE_SIDE_LINE = .68
READING_LINE_PORTRAIT = .64
READING_LINE_LANDSCAPE = .76
# A face must be present over this share of a block's visible frames before
# the block moves; brief detections and hand false positives do not qualify.
READING_LINE_FACE_PRESENCE = .35
READING_LINE_FACE_PADDING = .01
# Share of the (already margin-expanded) face box the block must cover.
READING_LINE_FACE_OVERLAP = .20
# Only confident detector faces count (YuNet), never coarse upper-person proxies.
READING_LINE_FACE_CONFIDENCE = .7
# Vertical search step for the smallest shift that clears a conflict.
READING_LINE_STEP = .02
# Clearance (fraction of frame height) between a block and occupied regions.
READING_LINE_OCCUPANCY_CLEARANCE = .025
# Any medium-confidence ("strong cost") occupancy region, such as a burned-in
# card or lower third, is a verified conflict for text; soft costs are not.
# evaluate_candidate scores a strong-cost region as 0.35 x confidence.
READING_LINE_COST_CONFLICT = .35 * CONFIDENCE_MEDIUM
# After moving away, return to the primary line only after this many
# consecutive blocks in which it is clear (prevents ping-pong).
READING_LINE_RETURN_BLOCKS = 2
# Shot-held lines: a block whose anchored edge would land within this fraction
# of frame height of the previous block's keeps the previous edge when clear,
# even across a cut, so nearby captions never shift by a few pixels.
READING_LINE_SAME_START = .05
# Held spots compared by face area (a home kept across cuts, or a shot-held
# reading-line start): this much more
# mean face share still counts as covering no more.
FACE_COVER_TOLERANCE = .02
# Share of a face box an unverified fallback may graze (forehead and chin
# margin) and still count as clear of the face.
FACE_GRAZE_SHARE = .08
# A held block that runs at most this long past a cut does not leave its place
# when only the face clearance margin is touched there (not the face itself).
HOLD_BRIEF_CUT_TAIL_SECONDS = .35
# Focus placement: per shot, the line's start goes beside where the viewer
# looks. The subject is what BiRefNet segments in a few frames per shot
# (``subject_maps``: characters and the objects they use, also in drawings),
# plus confident faces and detected people, foreground or products; it is
# widened by FOCUS_SUBJECT_MARGIN of the width and averaged onto a grid
# FOCUS_GRID cells wide. Focus weights: faces, then people, then the rest.
FOCUS_WEIGHTS = dict(face=3., person=2., subject=1.5, foreground=1.)
FOCUS_SUBJECT_MARGIN = .015
FOCUS_GRID = 192
# Candidate starts every this share of the frame. A candidate may cover at
# most this mean share of subject cells; among those, the cost is its
# centre's distance from the focus centre plus, weighted, its start's
# distance from the previous shot's start (in frame diagonals). Without a
# clear candidate the least-covering one wins.
FOCUS_STEP = .02
FOCUS_MAX_COVER = .02
FOCUS_HOLD_WEIGHT = .5
# The previous shot's start stays while it is clear and its centre is at most
# this much (frame diagonals) farther from the new focus than the best start.
FOCUS_KEEP_SLACK = .12
# Diffuse evidence (half the mass spread over more than this share of the
# frame) names no focus: the previous start is kept.
FOCUS_MAX_HALF_MASS_AREA = .35
# Face-column lines keep their x until the face centre moves this fraction
# of the frame width (no chasing small head movements).
READING_LINE_FACE_COLUMN_HOLD = .06
# Card evidence that runs off three frame edges (full width, touching the top or
# bottom) and is this tall is a background plane such as a desk or floor, not an
# overlay: its luminance edge exists on one side only. Overlay cards are closed
# rectangles; full-width lower thirds are thinner than this.
READING_LINE_PLANE_MIN_HEIGHT = .15
NO_PERSON_BASELINE_PRIORITY = {
    "bottom-center": 0,
    "top-center": 1,
    "middle-left": 2,
    "middle-right": 2,
    "bottom-left": 3,
    "bottom-right": 3,
    "top-left": 4,
    "top-right": 4,
}


def face_side_epochs(placements):
    """Index groups sharing one face-side tracking epoch (reason chain)."""
    groups = []
    for i, p in enumerate(placements):
        if not groups or not (p.change_reason or '').startswith('stable-face-side'):
            groups.append([])
        groups[-1].append(i)
    return groups


def single_confident_face(analyses, start, end):
    """No active-speaker evidence exists; only one confident face is unambiguous."""
    frames = [f for f in analyses if start <= f.timestamp < end]
    counts = [sum(d.confidence >= .7 for d in f.face_directions) for f in frames]
    return bool(counts) and max(counts) <= 1


@dataclass(frozen=True)
class PlacementPreference:
    """Category defaults consumed by the existing safe candidate planner."""

    preferred_regions: tuple[str, ...]
    stability: CaptionStability
    auto_smart_placement: bool
    movement_threshold: float
    safe_fallback: PlacementPolicyType


def resolve_placement_preference(
    policy: CaptionBehaviorPolicy,
    *,
    base_hysteresis: float = PLACEMENT_CHANGE_THRESHOLD,
) -> PlacementPreference:
    """Translate behavior metadata without inventing new spatial regions."""
    movement_threshold = base_hysteresis
    if policy.stability is CaptionStability.BALANCED:
        # Reuse the existing quality tie band as the single relaxation rule.
        movement_threshold = max(
            0.0,
            base_hysteresis - NO_PERSON_QUALITY_TIE_BAND,
        )
    return PlacementPreference(
        preferred_regions=policy.smart_region_priority,
        stability=policy.stability,
        auto_smart_placement=policy.smart_placement_preferred,
        movement_threshold=movement_threshold,
        safe_fallback=policy.fallback_placement,
    )


def generate_candidates(
    video: VideoInfo,
    caption_size: tuple[int, int],
    layout: LayoutConfig,
) -> list[Placement]:
    """Create the eight supported rectangles inside configured safe margins."""
    width = min(max(1, int(caption_size[0])), video.width - 2 * layout.margin_x)
    height = min(max(1, int(caption_size[1])), video.height - 2 * layout.margin_y)
    left = layout.margin_x
    center_x = (video.width - width) // 2
    right = video.width - layout.margin_x - width
    top = layout.margin_y
    middle = (video.height - height) // 2
    bottom = video.height - layout.margin_y - height
    coordinates = {
        "top-left": (left, top),
        "top-center": (center_x, top),
        "top-right": (right, top),
        "middle-left": (left, middle),
        "middle-right": (right, middle),
        "bottom-left": (left, bottom),
        "bottom-center": (center_x, bottom),
        "bottom-right": (right, bottom),
    }
    return [Placement(name, *coordinates[name], width, height) for name in CANDIDATE_NAMES]


def generate_adaptive_candidates(video: VideoInfo, caption_size: tuple[int, int],
                                 layout: LayoutConfig) -> list[Placement]:
    """Offer interior reading positions as well as the safe outer positions."""
    candidates = generate_candidates(video, caption_size, layout)
    width, height = candidates[0].width, candidates[0].height
    by_name = {p.name: p for p in candidates}
    for row, cy in (("upper", .28), ("middle", .50), ("lower", .72)):
        for column, cx in (("left", .27), ("center", .50), ("right", .73)):
            x = round(min(video.width - layout.margin_x - width,
                          max(layout.margin_x, video.width * cx - width / 2)))
            y = round(min(video.height - layout.margin_y - height,
                          max(layout.margin_y, video.height * cy - height / 2)))
            name = f"{row}-{column}"
            by_name[name] = Placement(name, x, y, width, height)
    return list(by_name.values())


def region_score(frame_map: np.ndarray, placement: Placement, video: VideoInfo) -> float:
    """Return normalized mean occupancy for a source-coordinate rectangle."""
    if frame_map.size == 0:
        return 0.0
    map_height, map_width = frame_map.shape[:2]
    x0 = max(0, min(map_width - 1, int(placement.x * map_width / video.width)))
    y0 = max(0, min(map_height - 1, int(placement.y * map_height / video.height)))
    x1 = max(x0 + 1, min(map_width, int(np.ceil(
        (placement.x + placement.width) * map_width / video.width
    ))))
    y1 = max(y0 + 1, min(map_height, int(np.ceil(
        (placement.y + placement.height) * map_height / video.height
    ))))
    region = frame_map[y0:y1, x0:x1]
    if region.size == 0:
        return 0.0
    maximum = 255.0 if np.issubdtype(region.dtype, np.integer) else 1.0
    return float(np.clip(region.astype(np.float32).mean() / maximum, 0.0, 1.0))


def movement_penalty(
    current: Placement,
    previous: Placement | None,
    video: VideoInfo,
) -> float:
    if previous is None or current.name == previous.name:
        return 0.0
    current_center = (current.x + current.width / 2, current.y + current.height / 2)
    previous_center = (previous.x + previous.width / 2, previous.y + previous.height / 2)
    distance = hypot(
        current_center[0] - previous_center[0],
        current_center[1] - previous_center[1],
    )
    return min(1.0, distance / max(1.0, hypot(video.width, video.height)))


SHOT_HOLD_MODES = ("steady", "fixed")
# Steady shot hold: how many more blocks beside the face one move must
# bring. A side visit in the middle of a shot is two moves.
STEADY_MOVE_WORTH = 3
# Steady shot hold: the video's one lower line ends its tallest block here.
STEADY_LOWER_BOTTOM = .88


class PlacementPlanner:
    """Choose one stable measured position for every caption."""

    def __init__(
        self,
        video: VideoInfo,
        layout: LayoutConfig,
        *,
        hysteresis: float = PLACEMENT_CHANGE_THRESHOLD,
        percentile: float = 75.0,
        allow_occlusion: bool = False,
        occlusion_min_overlap: float = 0.08,
        occlusion_max_overlap: float = 0.30,
        person_safe_threshold: float = PERSON_SAFE_THRESHOLD,
        adaptive: bool = False,
        reveal_offset: float = 0.0,
        preference: PlacementPreference | None = None,
        production: bool = False,
        occupancy_track: OccupancyTrack | None = None,
        allowed_placements: tuple[str, ...] = (),
        subject_reading_zone: bool = False,
        face_side_only: bool = False,
        face_clear_recovery: bool = False,
        face_side_gap_ratio: float = .025,
        safe_area=None,
        motion_padding=None,
        font_size: int | None = None,
        portrait_person_rescue: bool = False,
        person_head_avoidance: bool = False,
        shot_hold: str | None = None,
    ) -> None:
        if motion_padding is not None and not face_side_only:
            raise ValueError("Motion reservation is only implemented for face-side placement")
        self.video = video
        self.font_size = font_size
        # (width, height) -> (left, top, right, bottom) pixels animated text may
        # need around its measured box; every safety check sees the reserved box.
        self.motion_padding = motion_padding
        self.motion_reserve_dropped = False
        self.layout = layout
        self.allowed_placements = tuple(allowed_placements)
        self.subject_reading_zone = subject_reading_zone
        # Clear space kept around faces by face-side placement, as a share of
        # the frame's shorter side.
        self.face_side_gap_ratio = face_side_gap_ratio
        # When True, a second face counts toward speaker ambiguity only at
        # TWO_PERSON_FACE_RATIO of the largest face's height or more (a photo
        # held up to the camera is not a second speaker). Off by default, so
        # approved templates keep their placements; Hush turns it on.
        self.comparable_faces_only = False
        self.face_side_only = face_side_only
        self.face_clear_recovery = face_clear_recovery
        # Face-side shot hold (SHOT_HOLD_MODES): with either mode only a cut
        # re-anchors, never a face that moves or turns. "steady" chooses a
        # shot's blocks together and may move them when that is clearly worth it
        # (_steady_shot); "fixed" gives every block of a shot one position
        # judged against all of the shot's faces.
        if shot_hold not in (None, *SHOT_HOLD_MODES):
            raise ValueError(f"Unknown face-side shot hold: {shot_hold!r}")
        self.shot_hold = shot_hold
        # Portrait only: an unverified face-side block may search the full safe
        # height (above heads too) and prefers lines clear of person bodies.
        self.portrait_person_rescue = portrait_person_rescue and video.height > video.width
        # Any orientation: person-mask heads without a verified face (masked,
        # helmeted, dark-silhouette people) block text like faces do.
        self.person_head_avoidance = person_head_avoidance
        self.safe_area = safe_area
        self.preference = preference
        self.production = production
        self.occupancy_track = occupancy_track
        self.hysteresis = (
            preference.movement_threshold if preference is not None else hysteresis
        )
        self.percentile = percentile
        self.person_safe_threshold = person_safe_threshold
        self.adaptive = adaptive and not production
        self.reveal_offset = max(0.0, reveal_offset)
        self.head_safe_threshold = ADAPTIVE_HEAD_SAFE_THRESHOLD if adaptive else HEAD_SAFE_THRESHOLD
        # Retain the old keyword arguments for call-site compatibility only.
        # Occlusion is evaluated after placement and never selects a candidate.

    def plan(
        self,
        captions: list[CaptionPlan],
        analyses: list[FrameAnalysis],
        caption_sizes: list[tuple[int, int]],
    ) -> list[PlacementPlan]:
        if self.face_side_only:
            return self._plan_face_side(captions, analyses, caption_sizes)
        if not self.adaptive or not analyses:
            return self._plan(captions, analyses, caption_sizes)
        if len(captions) != len(caption_sizes):
            raise ValueError("Every caption must have one measured bounding box.")
        cuts = sorted({f.timestamp for f in analyses if f.scene_cut})
        expanded, sizes, intervals = [], [], []
        for index, (caption, size) in enumerate(zip(captions, caption_sizes)):
            start = min(self.video.duration, caption.caption.start + self.reveal_offset)
            end = min(self.video.duration, captions[index + 1].caption.start + self.reveal_offset
                      if index + 1 < len(captions) else self.video.duration)
            bounds = [start] + [t for t in cuts if start < t < end] + [end]
            for left, right in zip(bounds, bounds[1:]):
                if right <= left:
                    continue
                expanded.append(caption)
                sizes.append(size)
                intervals.append((left, right))
        return self._plan(expanded, analyses, sizes, intervals)

    @staticmethod
    def _visual_cuts(frames):
        """Shot changes the decoder-time detector misses (same-set interviews).

        A large mean gray-map difference between consecutive analyzed frames
        marks a cut even when the color histograms of both shots are similar.
        A smaller difference marks one when it stands out from the changes
        before and after it, as between two dark shots of the same set.
        """
        changes, previous = [], None
        for frame in frames:
            gray = getattr(frame, "gray_map", None)
            change = None
            if isinstance(gray, np.ndarray) and isinstance(previous, np.ndarray) and gray.shape == previous.shape:
                change = np.abs(gray.astype(np.float32) - previous.astype(np.float32)).mean() / 255.
            changes.append(change)
            previous = gray
        cuts = []
        for i, (frame, change) in enumerate(zip(frames, changes)):
            if change is None:
                continue
            around = [c for c in changes[max(i-1, 0):i] + changes[i+1:i+2] if c is not None]
            if change >= FACE_SIDE_CUT_DIFFERENCE or (
                    around and change >= FACE_SIDE_CUT_SPIKE_FLOOR
                    and change >= FACE_SIDE_CUT_SPIKE_RATIO * max(around)):
                cuts.append(frame.timestamp)
        return cuts

    def face_side_contexts(self, captions, analyses, *, display_intervals=None,
                           anchor_face_envelope=False):
        """Hold a face-side reading axis until a cut, substantial move or turn.

        Only YuNet directions supply faces. Dense person/object maps never
        participate. A shot envelope reserves minor face motion without moving
        the text; lower-center fallback geometry is reserved once per shot.
        """
        frames = sorted(analyses, key=lambda f: f.timestamp)
        times = [f.timestamp for f in frames]
        cuts = sorted(set(f.timestamp for f in frames if f.scene_cut) | set(self._visual_cuts(frames)))
        if self.shot_hold == 'fixed':
            cuts = self._shot_hold_cuts(frames, cuts)
        w, h = self.video.width, self.video.height
        area = self.safe_area
        left = max(self.layout.margin_x, round(w * area.left) if area else 0)
        right = min(w-self.layout.margin_x, round(w*(1-area.right)) if area else w)
        top = max(self.layout.margin_y, round(h * area.top) if area else 0)
        bottom = min(h-self.layout.margin_y, round(h*(1-area.bottom)) if area else h)
        padding = min(w, h) * self.face_side_gap_ratio
        contexts, baseline, baseline_size, side, epoch = [], None, None, None, -1
        pending_side, pending_count = None, 0
        previous_start = -1.
        shot_faces = []  # Per epoch: the face a shot hold keeps, if any.
        for i, caption in enumerate(captions):
            start = caption.caption.start
            end = captions[i+1].caption.start if i+1 < len(captions) else self.video.duration
            if display_intervals is not None:
                start, end = display_intervals[i]
            tail_cuts = [t for t in cuts if caption.caption.end < t < end]
            if tail_cuts:
                end = tail_cuts[0]
            sampled = self._sample_visible_frames(start, end, frames, times) if frames else []
            directions = [d for f in sampled for d in f.face_directions if d.confidence >= .7]
            # The first available face anchors the shot. Every confident face
            # remains a hard exclusion, including secondary people.
            visible = [f for f in sampled if start <= f.timestamp < end]
            initial = next((f for f in visible if any(d.confidence >= .7 for d in f.face_directions)), None)
            main = max((d for d in initial.face_directions if d.confidence >= .7) if initial else (),
                       key=lambda d: (d.box[2]-d.box[0])*(d.box[3]-d.box[1]), default=None)
            if main is None and directions:
                main = directions[0]
            # A speaker's face persists across the block; a one-off detection
            # (laptop lid, hands, poster) does not anchor face-side text.
            if visible and sum(any(d.confidence >= .7 for d in f.face_directions) for f in visible) < (
                    FACE_SIDE_MIN_PRESENCE * len(visible)):
                main = None
            votes = [max((d for d in f.face_directions if d.confidence >= .7),
                         key=lambda d:(d.box[2]-d.box[0])*(d.box[3]-d.box[1]), default=None)
                     for f in visible]
            votes = [d.facing for d in votes if d is not None]
            facing = next((direction for direction in ('left','right')
                           if votes and votes.count(direction)/len(votes) >= .6), None)
            if main is None:
                facing = None
            center = ((main.box[0]+main.box[2])/2, (main.box[1]+main.box[3])/2) if main else None
            # A shot hold files a block under the shot showing most of it.
            anchor_time = (start+end)/2 if self.shot_hold == 'fixed' else start
            cut = any(previous_start < t <= anchor_time for t in cuts)
            size = (main.box[3]-main.box[1]) if main else None
            moved = baseline is not None and center is not None and (
                max(abs(a-b) for a,b in zip(center, baseline)) > FACE_SIDE_MOVE_THRESHOLD
                or (baseline_size and size and max(size/baseline_size, baseline_size/size) > FACE_SIDE_SIZE_CHANGE))
            if facing is not None and side is not None and facing != side:
                pending_count = pending_count+1 if pending_side == facing else 1
                pending_side = facing
            else:
                pending_side, pending_count = None, 0
            turned = pending_count >= 2
            if self.shot_hold:
                # Only a cut releases the position; every face in the shot
                # still has to stay clear of it.
                moved = turned = False
            reset = not contexts or cut or moved or turned
            reason = ('initial-face-side' if not contexts else 'scene-cut' if cut else
                      'large-face-move' if moved else 'face-turn' if turned else 'stable-face-side')
            if reset:
                epoch += 1
                baseline, baseline_size = center, size
                # Within a shot, a face move re-anchors the line but only a
                # confirmed turn changes the side.
                if not (moved and not cut and not turned and side is not None):
                    side = facing
                pending_side, pending_count = None, 0
                if main and side is None:
                    side = 'left' if main.box[0]*w-left > right-main.box[2]*w else 'right'
                line = (main.box[1]+FACE_SIDE_LINE*(main.box[3]-main.box[1]))*h if main else None
                shot_faces.append((side, line, baseline) if main else None)
            elif self.shot_hold == 'fixed' and shot_faces[epoch] is None and main is not None:
                # The shot's first blocks had no face; the first one found holds it.
                baseline, baseline_size = center, size
                side = facing or ('left' if main.box[0]*w-left > right-main.box[2]*w else 'right')
                line = (main.box[1]+FACE_SIDE_LINE*(main.box[3]-main.box[1]))*h
                shot_faces[epoch] = (side, line, baseline)
            contexts.append(dict(epoch=epoch, side=side, line=line, reason=reason,
                reference_center=baseline,
                minimum_word_scale=min((r.scale for r in caption.resolved_word_styles),default=1.),
                face_reliable=main is not None,
                frames=sampled, start=start, end=end, safe_left=left, safe_right=right,
                safe_top=top, safe_bottom=bottom))
            previous_start = anchor_time
        if self.shot_hold == 'fixed':
            self._share_shot_evidence(contexts, shot_faces, cuts)
        for group_id in range(epoch+1):
            group = [c for c in contexts if c['epoch'] == group_id]
            boxes = [d.box for c in group for f in c['frames'] for d in f.face_directions if d.confidence >= .7]
            first = group[0]
            if self.shot_hold == 'steady':
                # The shot's first visible face anchors every block in it,
                # including blocks spoken before or while it is hidden.
                first = next((c for c in group if c['side'] and c['line'] is not None), first)
                if first['side'] and first['line'] is not None:
                    for c in group:
                        c.update(side=first['side'], line=first['line'], face_reliable=True,
                                 reference_center=first['reference_center'])
            # The held face defines the inner edge, not a second person on
            # the far side of the frame. Reuse the tracking epoch's movement
            # tolerance; every confident face remains a collision exclusion.
            anchor_boxes = boxes
            if anchor_face_envelope and first['reference_center'] is not None:
                anchor_boxes = [b for b in boxes if max(
                    abs((b[j]+b[j+2])/2-first['reference_center'][j])
                    for j in (0,1)) <= FACE_SIDE_MOVE_THRESHOLD] or boxes
            pocket_left, pocket_right = left, right
            if anchor_boxes and first['side'] == 'left':
                pocket_right = min(b[0] for b in anchor_boxes)*w-padding
            elif anchor_boxes and first['side'] == 'right':
                pocket_left = max(b[2] for b in anchor_boxes)*w+padding
            width = max(0., pocket_right-pocket_left) if first['side'] else 0.
            # The pocket behind the held face (envelope callers only).
            opposite = None
            if anchor_face_envelope and anchor_boxes and first['side']:
                opposite = (('right', max(b[2] for b in anchor_boxes)*w+padding, right)
                            if first['side'] == 'left' else
                            ('left', left, min(b[0] for b in anchor_boxes)*w-padding))
            height = max(0., 2*min(first['line']-top, bottom-first['line'])) if first['line'] is not None else 0.
            # Faces split the band like any exclusion: a small face inside the
            # lower band (an inset thumbnail) must not push the band off-frame.
            bands = [(max(top, .55*h), bottom)]
            for b in boxes:
                occupied_top, occupied_bottom = b[1]*h-padding, b[3]*h+padding
                bands = [(a,min(b_,occupied_top)) for a,b_ in bands if a < occupied_top] + [
                         (max(a,occupied_bottom),b_) for a,b_ in bands if b_ > occupied_bottom]
            if self.occupancy_track:
                for region in self.occupancy_track.active(first['start'], group[-1]['end']):
                    if region.confidence < CONFIDENCE_MEDIUM or region.cls.value == 0:
                        continue
                    x0,y0,x1,y1 = region.rect
                    if x0*w >= right or x1*w <= left:
                        continue
                    occupied_top, occupied_bottom = y0*h-padding, y1*h+padding
                    bands = [(a,min(b,occupied_top)) for a,b in bands if a < occupied_top] + [
                             (max(a,occupied_bottom),b) for a,b in bands if b > occupied_bottom]
            band = max((b for b in bands if b[1] > b[0]), key=lambda b:b[1]-b[0], default=None)
            for c in group:
                c.update(width=width, height=height, center_x=(pocket_left+pocket_right)/2,
                         pocket_left=pocket_left, pocket_right=pocket_right, opposite=opposite,
                         fallback_band=band, emergency_band=(max(top,.55*h),bottom))
        return contexts

    @staticmethod
    def _shot_hold_cuts(frames, cuts):
        """Scene cuts, plus the other picture-change cuts that stand alone."""
        scene = {f.timestamp for f in frames if f.scene_cut}
        return [t for i, t in enumerate(cuts) if t in scene or all(
            abs(t-other) > SHOT_HOLD_LONE_CUT_SECONDS for j, other in enumerate(cuts) if j != i)]

    @staticmethod
    def _share_shot_evidence(contexts, shot_faces, cuts):
        """Give every block of a shot the same side, line, frames and interval.

        A face the detector finds in only some of a shot's frames (profiles,
        drawn faces) then still protects every block of that shot.
        """
        for epoch, held in enumerate(shot_faces):
            group = [c for c in contexts if c['epoch'] == epoch]
            first_middle, last_middle = ((c['start']+c['end'])/2 for c in (group[0], group[-1]))
            low = max((t for t in cuts if t <= first_middle), default=float('-inf'))
            high = min((t for t in cuts if t > last_middle), default=float('inf'))
            frames = {f.timestamp: f for c in group for f in c['frames'] if low <= f.timestamp < high}
            shared = dict(start=group[0]['start'], end=max(c['end'] for c in group))
            if frames:
                shared['frames'] = [frames[t] for t in sorted(frames)]
            if held:
                shared.update(side=held[0], line=held[1], reference_center=held[2], face_reliable=True)
            for c in group:
                c.update(shared)

    def face_side_candidate(self, context, size, *, fallback=False, degraded=False):
        """One measured rectangle on the reserved axis, with hard exclusions.

        With motion padding, the reserved box (text plus motion) is placed and
        checked; the returned placement is the text box inside it.
        """
        if self.motion_padding is None:
            return self._face_side_rect(context, size, fallback=fallback, degraded=degraded)
        left, top, right, bottom = self.motion_padding(*size)
        reserved = self._face_side_rect(context, (size[0] + left + right, size[1] + top + bottom),
                                        fallback=fallback, degraded=degraded)
        if reserved is None and degraded:
            # The degraded band must always export; motion is then contained
            # only by the frame (recorded as a degraded placement upstream).
            self.motion_reserve_dropped = True
            return self._face_side_rect(context, size, fallback=fallback, degraded=degraded)
        if reserved is None:
            return None
        return replace(reserved, x=reserved.x + left, y=reserved.y + top, width=size[0], height=size[1])

    def _face_side_rect(self, context, size, *, fallback=False, degraded=False):
        if not fallback and not self._face_side_type_is_readable(context.get('minimum_word_scale',1.)):
            self.face_side_rejection = 'font-below-readable-floor'
            return None
        width, height = size
        band = context['emergency_band'] if degraded else context['fallback_band']
        if fallback and band is None:
            return None
        if not fallback and not context['side']:
            return None
        if fallback:
            cx = (context['safe_left']+context['safe_right'])/2
        elif context['side'] == 'right':
            # Hug the face: the block's inner edge sits just past the face
            # margin, like a speech bubble, not centred in the free space.
            cx = context['pocket_left']+width/2
        else:
            cx = context['pocket_right']-width/2
        cy = (band[0]+band[1])/2 if fallback else context['line']
        x = (round(cx-width/2) if fallback else
             # Round away from the face so pixel snapping never steps into its margin.
             int(np.ceil(cx-width/2)) if context['side'] == 'right' else int(np.floor(cx-width/2)))
        y = context.get('hold_top') if not fallback else None
        p = Placement('bottom-center' if fallback else 'FACE_'+context['side'].upper(),
                      x, round(cy-height/2) if y is None else y, width, height, 'center')
        self.face_side_rejection = self._face_side_violation(context, p, bounds_only=degraded)
        return None if self.face_side_rejection else p

    def face_clear_spot(self, context, size):
        """The safe rectangle nearest the held speaker, anywhere in the frame.

        Recovery for a block that fits neither face pocket and whose centred
        fallback covers a face: close-ups often leave a free corner that no
        centred line reaches. Same hard checks as every face-side position.
        Anchored on the held face, else the largest face in the block's own
        frames; returns None without a face or when nothing is clear.
        """
        center, line = context['reference_center'], context['line']
        if center is None or line is None:
            box = max((d.box for f in context['frames'] for d in f.face_directions if d.confidence >= .7),
                      key=lambda b: (b[2]-b[0])*(b[3]-b[1]), default=None)
            if box is None:
                return None
            center = ((box[0]+box[2])/2, (box[1]+box[3])/2)
            line = (box[1]+FACE_SIDE_LINE*(box[3]-box[1]))*self.video.height
        width, height = size
        step = max(4, round(.012 * self.video.height))
        face_x = center[0] * self.video.width
        spots = ((x, y)
                 for y in range(int(np.ceil(context['safe_top'])), int(context['safe_bottom'] - height) + 1, step)
                 for x in range(int(np.ceil(context['safe_left'])), int(context['safe_right'] - width) + 1, step))
        # Nearest the speaker's reading line first; height counts double, so
        # text stays near lip level before it jumps above or below the face.
        for x, y in sorted(spots, key=lambda s: (abs(s[0] + width / 2 - face_x)
                                                 + 2 * abs(s[1] + height / 2 - line), s)):
            name = ('FACE_LEFT' if x + width <= face_x else 'FACE_RIGHT' if x >= face_x else 'bottom-center')
            p = Placement(name, x, y, width, height, 'center')
            if self._face_side_violation(context, p) is None:
                return p
        return None

    def _face_side_violation(self, context, p, *, bounds_only=False, faint_text_ok=False):
        """The first failed safety check for ``p`` over a context, or None.

        Safe bounds, then confident-face clearance, then occupancy (cards,
        logos, burned-in text) over the context's visible interval.
        ``faint_text_ok`` fails only for text that must never be covered.
        """
        width, height = p.width, p.height
        if (p.x < context['safe_left'] or p.x+width > context['safe_right'] or
                p.y < context['safe_top'] or p.y+height > context['safe_bottom']):
            return 'outside-safe-area'
        if bounds_only:
            return None
        padding = min(self.video.width,self.video.height)*self.face_side_gap_ratio
        if any(p.x < d.box[2]*self.video.width+padding and p.x+width > d.box[0]*self.video.width-padding
               and p.y < d.box[3]*self.video.height+padding and p.y+height > d.box[1]*self.video.height-padding
               for f in context['frames'] for d in f.face_directions if d.confidence >= .7):
            return 'face-overlap'
        if any(p.x < b[2]*self.video.width+padding and p.x+width > b[0]*self.video.width-padding
               and p.y < b[3]*self.video.height+padding and p.y+height > b[1]*self.video.height-padding
               for f in context['frames'] for b in self._unverified_person_heads(f)):
            return 'person-head-overlap'
        if self.occupancy_track:
            # Same breathing gap as the reading line: shadow ink must not touch
            # logos, cards or burned-in text.
            gap = READING_LINE_OCCUPANCY_CLEARANCE
            rect = (p.x/self.video.width-gap, p.y/self.video.height-gap,
                    (p.x+width)/self.video.width+gap, (p.y+height)/self.video.height+gap)
            if evaluate_candidate(rect,context['start'],context['end'],self.occupancy_track).verdict in (
                    ('hard_excluded',) if faint_text_ok else ('hard_excluded','costly')):
                return 'occupancy'
        return None

    def fixed_face_side_epochs(self, captions, analyses):
        """Tracking epochs as (caption indices, prepared contexts).

        Shared by Sara's row fitter and ``plan_fixed_face_side`` so both
        judge a block against the same pocket, bands and safe bottom. A block
        whose frames mostly hold two or more confident faces is speaker-
        ambiguous unless the existing lip-motion resolver decisively names
        the held face's half of the frame (face size is never evidence).
        """
        from .display_intervals import resolve_caption_display_intervals
        from .podcast_placement import resolve_active_speaker
        cuts = [f.timestamp for f in analyses if f.scene_cut]
        intervals = resolve_caption_display_intervals(captions, self.video.duration,
                                                      cuts, bounded_holds=True)
        with self._without_background_planes():
            contexts = self.face_side_contexts(captions, analyses, display_intervals=intervals,
                                               anchor_face_envelope=True)
        epochs = []
        for epoch in sorted({c['epoch'] for c in contexts}):
            indices = [i for i,c in enumerate(contexts) if c['epoch'] == epoch]
            group = []
            for i in indices:
                c = dict(contexts[i])
                c['safe_bottom'] = min(c['safe_bottom'], round(.90*self.video.height))
                if c['fallback_band'] is not None:
                    a,b = c['fallback_band']; c['fallback_band'] = (a,min(b,c['safe_bottom']))
                c['emergency_band'] = (c['safe_top'] if self.portrait_person_rescue else
                                       max(c['safe_top'],.55*self.video.height), c['safe_bottom'])
                frames = c['frames']
                count = _two_person_frame if self.comparable_faces_only else (
                    lambda f: sum(d.confidence >= .7 for d in f.face_directions) >= 2)
                multi = bool(frames) and sum(count(f) for f in frames) >= FACE_SIDE_MIN_PRESENCE*len(frames)
                shared = bool(frames) and sum(_two_person_frame(f) for f in frames) >= FACE_SIDE_MIN_PRESENCE*len(frames)
                c['speaker_evidence'], c['speaker_ambiguous'] = None, False
                if shared:
                    c['speaker_evidence'], c['speaker_ambiguous'] = 'two-person-shot', True
                elif multi and c['face_reliable'] and c['reference_center'] is not None:
                    speaker = resolve_active_speaker(frames, None)
                    held = 'left' if c['reference_center'][0] < .5 else 'right'
                    c['speaker_evidence'] = f"{speaker.speaker_id}@{speaker.confidence:.2f}"
                    c['speaker_ambiguous'] = not (speaker.confidence >= .85 and speaker.speaker_id == held)
                group.append(c)
            epochs.append((indices, group))
        return epochs

    @staticmethod
    def face_side_group(group, which):
        """The epoch's contexts on the facing or the opposite pocket (or None)."""
        if which == 'facing':
            return group
        if any(c.get('opposite') is None for c in group):
            return None
        return [dict(c, side=c['opposite'][0], pocket_left=c['opposite'][1], pocket_right=c['opposite'][2],
                     width=max(0., c['opposite'][2]-c['opposite'][1])) for c in group]

    def fixed_face_side_fits(self, group, maximum, which='facing'):
        """Whether one reserved size fits one side of the held face for a whole epoch."""
        sided = self.face_side_group(group, which)
        if sided is None or any(not c['face_reliable'] or c['speaker_ambiguous'] for c in group):
            return False
        with self._without_background_planes():
            return all(self.face_side_candidate(c, maximum) is not None for c in sided)

    def _text_severity(self, context, p):
        """2 over text that must stay visible, 1 over faint text, 0 clear."""
        if not self.occupancy_track:
            return 0
        gap = READING_LINE_OCCUPANCY_CLEARANCE
        rect = (p.x/self.video.width-gap, p.y/self.video.height-gap,
                (p.x+p.width)/self.video.width+gap, (p.y+p.height)/self.video.height+gap)
        verdict = evaluate_candidate(rect, context['start'], context['end'], self.occupancy_track).verdict
        return 2 if verdict == 'hard_excluded' else 1 if verdict == 'costly' else 0

    def _unverified_cost(self, contexts, blocks):
        """How bad a position nothing verifies is: faces first, then source text."""
        covered = max(self._face_coverage(p, c['frames']) for c, p in zip(contexts, blocks))
        faces = 0 if covered <= FACE_GRAZE_SHARE else round(covered/FACE_COVER_TOLERANCE)
        return faces, max(self._text_severity(c, p) for c, p in zip(contexts, blocks))

    def off_the_face(self, group, placement):
        """``placement``, or a centred spot covering less face, when nothing verifies.

        A position clear of faces is returned unchanged. One that covers a face
        gives way to the spot covering the least face anywhere in the safe
        height: a face is never covered just to keep text off source lettering.
        Ties go to less text, then the line nearest the lower band's centre.
        """
        cost = self._unverified_cost(group, [placement]*len(group))
        if not cost[0]:
            return placement
        c0 = group[0]
        width, height = placement.width, placement.height
        low, high = c0['safe_top'], c0['safe_bottom']
        cx = (c0['safe_left']+c0['safe_right'])/2
        home = (max(c0['emergency_band'][0], .55*self.video.height)+c0['emergency_band'][1])/2
        step = max(2, round(.01*self.video.height))
        spots = [Placement('bottom-center', round(cx-width/2), y, width, height, 'center')
                 for y in range(int(np.ceil(low)), int(high-height)+1, step)]
        if not spots:
            return placement

        def rank(p):
            return (*self._unverified_cost(group, [p]*len(group)), abs(p.y+height/2-home), p.y)
        best = min(spots, key=rank)
        return best if rank(best)[:2] < cost else placement

    def fixed_face_side_fallback(self, group, maximum):
        """One lower-center axis for an epoch: (placement, verified, note).

        The safe band must pass every block's face/occupancy check; otherwise
        the emergency band is searched outward from its centre for a verified
        position. Only if none exists is the unverified band (or the last
        resort for an oversized block) returned, naming the conflict.
        """
        h = self.video.height
        with self._without_background_planes():
            def violation(p):
                return next((v for v in (self._face_side_violation(c, p) for c in group) if v), None)
            band = self.face_side_candidate(group[0], maximum, fallback=True)
            if band is not None and violation(band) is None and not self._person_covered(group, band):
                return band, True, None
            c = group[0]
            low, high = c['emergency_band']
            cx = (c['safe_left']+c['safe_right'])/2
            # Person rescue widens the band upward only; distance still counts
            # from the lower band's centre, so face-only fallbacks stay low.
            centre = (max(low, .55*h)+high)/2
            step = max(2, round(.01*h))
            def at(y):
                return Placement('bottom-center', round(cx-maximum[0]/2), y, maximum[0], maximum[1], 'center')
            for y in sorted(range(int(np.ceil(low)), int(high-maximum[1])+1, step),
                            key=lambda y: (self._person_covered(group, at(y)), abs(y+maximum[1]/2-centre), y)):
                p = at(y)
                if violation(p) is None:
                    return p, True, 'verified-emergency-band'
            p = self.face_side_candidate(c, maximum, fallback=True, degraded=True)
            note = 'no-face-text-safe-lower-center-band'
            if p is None:
                p = Placement('bottom-center', round(cx-maximum[0]/2), round(centre-maximum[1]/2),
                              maximum[0], maximum[1], 'center')
                note = 'measured-block-exceeds-safe-fallback'
            p = self.off_the_face(group, p)
            return p, False, f"{note};unverified:{violation(p)}@{p.x},{p.y},{p.width}x{p.height}"

    def fixed_face_side_shot_line(self, group, sizes):
        """One centred line for every block of a held shot: (centre y, verified, note).

        The clear line nearest the lower band's centre wins. When no line is
        clear, take the line that covers the least of the faces, then the least
        source text, lowest first, and disclose it as unverified.
        """
        c0 = group[0]
        low, high = c0['emergency_band']
        cx = (c0['safe_left']+c0['safe_right'])/2
        centre = (max(low, .55*self.video.height)+high)/2
        step = max(2, round(.01*self.video.height))
        tallest = max(height for _, height in sizes)
        lines = list(range(int(np.ceil(low+tallest/2)), int(high-tallest/2)+1, step)) or [round(centre)]

        def blocks(cy):
            return [Placement('bottom-center', round(cx-width/2), round(cy-height/2), width, height, 'center')
                    for width, height in sizes]

        with self._without_background_planes():
            def violations(cy):
                return [v for c, p in zip(group, blocks(cy)) if (v := self._face_side_violation(c, p))]

            clear = [cy for cy in lines if not violations(cy)]
            if clear:
                best = min(clear, key=lambda cy: (any(self._person_covered(group, p) for p in blocks(cy)),
                                                  abs(cy-centre), cy))
                return best, True, 'shot-line'

            def cost(cy):
                return (*self._unverified_cost(group, blocks(cy)), -cy)

            best = min(lines, key=cost)
            return best, False, f"shot-line;unverified:{violations(best)[0]}@y={best}"

    def fixed_face_side_runs(self, group, sizes, anchor):
        """Per-block recovery once no shared lower-center axis verifies.

        Blocks stay horizontally centred and move only vertically within the
        emergency band. Starting at each unplaced block, the centre line that
        verifies the longest run of consecutive blocks wins (ties: closest to
        the shot's ``anchor`` line), so blocks share a line wherever possible.
        A block with no verified line keeps the anchor and stays unverified.
        Returns (placement, verified, note) per block.
        """
        c0 = group[0]
        low, high = c0['emergency_band']
        cx = (c0['safe_left']+c0['safe_right'])/2
        step = max(2, round(.01*self.video.height))
        centres = sorted({round(anchor)} | set(range(int(np.ceil(low)), int(high)+1, step)),
                         key=lambda y: (abs(y-anchor), y))

        def at(k, cy):
            width, height = sizes[k]
            return Placement('bottom-center', round(cx-width/2), round(cy-height/2), width, height, 'center')

        with self._without_background_planes():
            def ok(k, cy, body_clear=False):
                p = at(k, cy)
                return (p.y >= low and self._face_side_violation(group[k], p) is None
                        and not (body_clear and self._person_covered([group[k]], p)))
            out, k = [None]*len(group), 0
            while k < len(group):
                best = None
                # Person rescue tries lines clear of bodies first, then faces only.
                for body_clear in ((True, False) if self.portrait_person_rescue else (False,)):
                    for cy in centres:
                        if not ok(k, cy, body_clear):
                            continue
                        j = k
                        while j+1 < len(group) and ok(j+1, cy, body_clear):
                            j += 1
                        if best is None or j > best[1]:
                            best = (cy, j)
                        if j == len(group)-1:
                            break
                    if best is not None:
                        break
                if best is None:
                    j = k
                    while j+1 < len(group) and not any(ok(j+1, cy) for cy in centres):
                        j += 1
                    widest, tallest = (max(w for w, _ in sizes[k:j+1]), max(h for _, h in sizes[k:j+1]))
                    held = Placement('bottom-center', round(cx-widest/2), round(anchor-tallest/2),
                                     widest, tallest, 'center')
                    shared = self.off_the_face(group[k:j+1], held)
                    line = anchor if shared is held else shared.y+shared.height/2
                    for m in range(k, j+1):
                        p = at(m, line)
                        out[m] = (p, False, f"per-block;unverified:{self._face_side_violation(group[m], p)}"
                                            f"@{p.x},{p.y},{p.width}x{p.height}")
                    k = j+1
                    continue
                cy, j = best
                for m in range(k, j+1):
                    out[m] = (at(m, cy), True, f"verified-per-block-line:dy={round(cy-anchor)}")
                k = j+1
        return out

    def _person_covered(self, group, p):
        """Whether portrait person rescue sees ``p`` over a person body in any context frame."""
        if not self.portrait_person_rescue:
            return False
        return any(region_score(f.person_map, p, self.video) >= PORTRAIT_RESCUE_PERSON_COVER
                   for c in group for f in c['frames'] if isinstance(f.person_map, np.ndarray))

    @contextmanager
    def _without_background_planes(self):
        track, self.occupancy_track = self.occupancy_track, _without_background_planes(self.occupancy_track)
        try:
            yield
        finally:
            self.occupancy_track = track

    def _steady_lower(self, group, sizes, home):
        """Lower-line positions for a shot: (placement, verified, note) per block.

        Every block starts at ``home``, the video's one lower top edge, so the
        first row sits at one height. A block leaves it only for a face or text
        that must not be covered, for the edge clear for most such blocks in a
        row, nearest home. Faint text never moves it (a small dodge reads as
        shivering); such a block, or one with no clear edge, stays home,
        unverified.
        """
        low, high = group[0]['emergency_band']
        cx = (group[0]['safe_left']+group[0]['safe_right'])/2
        step = max(2, round(.01*self.video.height))
        edges = sorted(set(range(int(np.ceil(low)), int(high)+1, step)) - {home},
                       key=lambda y: (abs(y-home), y))

        def at(k, top):
            width, height = sizes[k]
            return Placement('bottom-center', round(cx-width/2), top, width, height, 'center')

        with self._without_background_planes():
            def clear(k, top, bodies=True):
                p = at(k, top)
                return (self._face_side_violation(group[k], p) is None
                        and not (bodies and self._person_covered([group[k]], p)))
            def stays(k):
                return (self._face_side_violation(group[k], at(k, home), faint_text_ok=True) is None
                        and not self._person_covered([group[k]], at(k, home)))
            out, k = [], 0
            while k < len(group):
                if clear(k, home):
                    out.append((at(k, home), True, 'lower-line'))
                    k += 1
                    continue
                if stays(k):
                    out.append((at(k, home), False, 'lower-line;over-faint-text'))
                    k += 1
                    continue
                best = None
                # Portrait first looks for an edge clear of bodies too.
                for bodies in ((True, False) if self.portrait_person_rescue else (False,)):
                    for top in edges:
                        if top < low or top+sizes[k][1] > high or not clear(k, top, bodies):
                            continue
                        last = k
                        while (last+1 < len(group) and not clear(last+1, home) and not stays(last+1)
                               and top+sizes[last+1][1] <= high and clear(last+1, top, bodies)):
                            last += 1
                        if best is None or last > best[1]:
                            best = (top, last)
                    if best:
                        break
                if best is None:
                    p = self.off_the_face([group[k]], at(k, home))
                    out.append((p, False, f"lower-line;unverified:{self._face_side_violation(group[k], p)}"
                                          f"@{p.x},{p.y},{p.width}x{p.height}"))
                    k += 1
                    continue
                top, last = best
                out += [(at(m, top), True, f"lower-line-moved:dy={top-home}") for m in range(k, last+1)]
                k = last+1
        return out

    def _steady_shot(self, group, sizes, home):
        """Positions for a shot that no single side holds: (side, placement, verified, note) per block.

        Every block may sit on the facing side, the opposite side or the lower
        line. Over the whole shot the choice covers the fewest conflicts, then
        trades moves against blocks left on the lower line: a move is taken
        only for at least ``STEADY_MOVE_WORTH`` more blocks beside the face.
        """
        options = []
        for k, (c, size) in enumerate(zip(group, sizes)):
            block = {}
            for which in ('facing', 'opposite'):
                if self.fixed_face_side_fits([c], size, which):
                    with self._without_background_planes():
                        p = self.face_side_candidate(self.face_side_group([c], which)[0], size)
                    block[which] = (which, p, True, None)
            options.append(block)
        for block, (p, verified, note) in zip(options, self._steady_lower(group, sizes, home)):
            block['lower'] = (None, p, verified, note)

        def moved(a, b):
            if a[0] != b[0]:
                return True
            return a[0] is None and a[1].y != b[1].y

        def score(total, previous, choice):
            conflicts, weighed, moves = total
            move = previous is not None and moved(previous, choice)
            return (conflicts + (not choice[2]),
                    weighed + STEADY_MOVE_WORTH * move + (choice[0] is None), moves + move)

        # Cheapest way to end on each option, block by block.
        best = {name: (score((0, 0, 0), None, choice), (choice,)) for name, choice in options[0].items()}
        for block in options[1:]:
            step = {}
            for name, choice in block.items():
                step[name] = min(((score(total, path[-1], choice), path + (choice,))
                                  for total, path in best.values()), key=lambda ranked: ranked[0])
            best = step
        return list(min(best.values(), key=lambda s: s[0])[1])

    def plan_fixed_face_side(self, captions, analyses, sizes):
        """Fixed-composition tracking with a held face envelope per epoch.

        Reserve the largest measured block, then translate each original size.
        With ``shot_hold`` an epoch is a whole shot; "steady" blocks
        are chosen together (``_steady_shot``) rather than one by one.
        Never invoke a typography fitter or clamp a block's dimensions. An
        Prefer a shared side, then fit each block independently when an oversized
        neighbour prevents it. Try facing and opposite pockets before a verified
        lower-center axis; an unverified axis is degraded and says why.
        """
        if len(captions) != len(sizes):
            raise ValueError('Every caption must have one measured bounding box.')
        epochs = self.fixed_face_side_epochs(captions, analyses)
        result = [None] * len(captions)
        home = None
        if self.shot_hold == 'steady' and sizes:
            # One lower top edge for the whole video; the tallest block fits it.
            home = (min([round(STEADY_LOWER_BOTTOM*self.video.height)]
                        + [c['safe_bottom'] for _, group in epochs for c in group])
                    - max(height for _, height in sizes))
        for indices, group in epochs:
            maximum = (max(sizes[i][0] for i in indices), max(sizes[i][1] for i in indices))
            if self.shot_hold == 'steady':
                for c in group:
                    if c['line'] is not None:
                        c['hold_top'] = round(c['line'] - maximum[1]/2)
            which = next((w for w in ('facing', 'opposite') if self.fixed_face_side_fits(group, maximum, w)), None)
            line = None
            if which:
                sided, verified, note = self.face_side_group(group, which), True, None
            elif self.shot_hold == 'fixed':
                line, verified, note = self.fixed_face_side_shot_line(group, [sizes[i] for i in indices])
                base = ('ambiguous-speaker' if any(c['speaker_ambiguous'] for c in group) else
                        'no-reliable-face' if not all(c['face_reliable'] for c in group) else
                        'epoch-composition-does-not-fit-beside-face')
                fallback = runs = None
            else:
                # A steady shot has its own lower line (_steady_lower).
                fallback, verified, note = ((None, True, None) if self.shot_hold == 'steady' else
                                            self.fixed_face_side_fallback(group, maximum))
                base = ('ambiguous-speaker' if any(c['speaker_ambiguous'] for c in group) else
                        'no-reliable-face' if not all(c['face_reliable'] for c in group) else
                        'epoch-composition-does-not-fit-beside-face')
                # No shared axis verifies: recover block by block, keeping
                # the shared line wherever consecutive blocks allow it.
                runs = None if verified else self.fixed_face_side_runs(
                    group, [sizes[i] for i in indices], fallback.y+maximum[1]/2)
            steady = (self._steady_shot(group, [sizes[i] for i in indices], home)
                      if self.shot_hold == 'steady' and not which else None)
            with self._without_background_planes():
                for k,(i,c) in enumerate(zip(indices,group)):
                    block_verified, block_note = verified, note
                    block_which = which or (None if self.shot_hold == 'fixed' else next(
                        (w for w in ('facing', 'opposite')
                         if self.fixed_face_side_fits([c], sizes[i], w)), None))
                    if steady:
                        block_which, p, block_verified, block_note = steady[k]
                    elif block_which:
                        block_context = self.face_side_group([c], block_which)[0]
                        p = self.face_side_candidate(block_context, sizes[i])
                        block_verified, block_note = True, None
                    elif runs:
                        p, block_verified, run_note = runs[k]
                        block_note = 'shared-axis-rejected;'+run_note
                    else:
                        width,height = sizes[i]
                        cx = (c['safe_left']+c['safe_right'])/2 if line is not None else fallback.x + maximum[0]/2
                        cy = line if line is not None else fallback.y + maximum[1]/2
                        p = Placement('bottom-center',round(cx-width/2),round(cy-height/2),width,height,'center')
                    spot = (self.face_clear_spot(c, sizes[i]) if self.face_clear_recovery and not block_which
                            and not block_verified and 'face-overlap' in (block_note or '') else None)
                    if spot is not None:
                        p, block_verified, block_note = spot, True, 'face-clear-spot'
                    reason = (c['reason'] + (':opposite-side' if block_which == 'opposite' else '') if block_which
                              else c['reason']+(':face-clear-spot' if spot is not None
                                                else ':fixed-composition-fallback'))
                    previous = result[i-1].placement.name if i and result[i-1] else ''
                    result[i] = PlacementPlan(captions[i],p,persistent_anchor=p.name,previous_anchor=previous,
                        anchor_retained=c['reason']=='stable-face-side',change_reason=reason,
                        scene_cut=c['reason']=='scene-cut',display_start=c['start'],display_end=c['end'],
                        person_present=c['face_reliable'],degraded=not block_verified,
                        fallback_reason=None if block_which else ';'.join(x for x in (base, block_note) if x))
        return result

    def _plan_face_side(self, captions, analyses, sizes):
        if len(captions) != len(sizes):
            raise ValueError('Every caption must have one measured bounding box.')
        contexts = self.face_side_contexts(captions, analyses)
        result, fallback_epochs, degraded_epochs = [], set(), {}
        for caption, context in zip(captions, contexts):
            fit_reason = next((r.split('redline:degraded:',1)[1] for r in caption.prominence_reasons
                               if r.startswith('redline:degraded:')), None)
            if fit_reason:
                degraded_epochs[context['epoch']] = fit_reason
        # One position per epoch: a block that cannot fit beside the face moves
        # its whole epoch to the held lower-center line, never only itself.
        sided = [None if 'redline:lower-center-fit' in caption.prominence_reasons
                 else self.face_side_candidate(context,size)
                 for caption, size, context in zip(captions, sizes, contexts)]
        unfit = {context['epoch'] for context, p in zip(contexts, sided) if p is None}
        for size, context in zip(sizes, contexts):
            if context['epoch'] in unfit and self.face_side_candidate(context,size,fallback=True) is None:
                degraded_epochs.setdefault(context['epoch'],'no-face-text-safe-lower-center-band')
        for caption, size, context, p in zip(captions, sizes, contexts, sided):
            reason = context['reason']
            if p is None or context['epoch'] in unfit:
                reason = 'side-fit-fallback' if p is None else 'epoch-side-fit-fallback'
                p = None
                if context['reason'] in ('scene-cut','large-face-move','face-turn'):
                    reason = context['reason']+':'+reason
                fallback_epochs.add(context['epoch'])
                fit_reason = next((r.split('redline:degraded:',1)[1] for r in caption.prominence_reasons
                                   if r.startswith('redline:degraded:')), None)
                if fit_reason:
                    degraded_epochs[context['epoch']] = fit_reason
                p = self.face_side_candidate(context,size,fallback=True)
                if context['epoch'] in degraded_epochs or p is None:
                    degraded_epochs.setdefault(context['epoch'],'no-face-text-safe-lower-center-band')
                    p = self.face_side_candidate(context,size,fallback=True,degraded=True)
            if p is None:
                # Last resort remains one lower-center position, never a grid.
                # The fitter normally guarantees these bounds; bad evidence
                # must not prevent an export.
                width=min(size[0],context['safe_right']-context['safe_left'])
                height=min(size[1],context['emergency_band'][1]-context['emergency_band'][0])
                p=self.face_side_candidate(context,(width,height),fallback=True,degraded=True)
                degraded_epochs[context['epoch']]='measured-block-exceeds-safe-fallback'
            previous = result[-1].placement.name if result else ''
            result.append(PlacementPlan(caption,p,persistent_anchor=p.name,previous_anchor=previous,
                anchor_retained=reason.startswith('stable'),change_reason=reason,
                scene_cut=context['reason']=='scene-cut',display_start=context['start'],display_end=context['end'],
                head_overlaps={p.name:0.},person_present=bool(context['side']),
                fallback_reason=degraded_epochs.get(context['epoch'],reason if p.name=='bottom-center' else None),
                degraded=context['epoch'] in degraded_epochs))
        return result

    def _plan(self, captions, analyses, caption_sizes, intervals=None):
        if len(captions) != len(caption_sizes):
            raise ValueError("Every caption must have one measured bounding box.")
        if not analyses:
            return []

        analyses = sorted(analyses, key=lambda frame: frame.timestamp)
        timestamps = [frame.timestamp for frame in analyses]
        persistent_anchor: str | None = None
        planned: list[PlacementPlan] = []
        previous_start = 0.0
        previous_subject_center = None
        previous_subject_size = None
        # Evaluate the measured complete block and its local faces. Reserving
        # a long caption's width across every phrase erases useful side pockets.
        cuts = sorted({f.timestamp for f in analyses if f.scene_cut})
        shot_ids = [bisect_right(cuts, p.caption.start) for p in captions]
        for index, (caption, size) in enumerate(zip(captions, caption_sizes)):
            display_start = caption.caption.start + self.reveal_offset
            display_end = (captions[index + 1].caption.start + self.reveal_offset
                           if index + 1 < len(captions) else self.video.duration)
            if intervals is not None:
                display_start, display_end = intervals[index]
            block_frames = self._sample_visible_frames(display_start, display_end, analyses, timestamps)
            subject_changed = False
            center = None
            subject_size = None
            if self.subject_reading_zone:
                boxes, _ = self._subject_evidence(block_frames)
                center = (sum((b[0]+b[2])/2 for b in boxes)/len(boxes),
                          sum((b[1]+b[3])/2 for b in boxes)/len(boxes)) if boxes else None
                subject_size = (sum(b[2]-b[0] for b in boxes)/len(boxes),
                                sum(b[3]-b[1] for b in boxes)/len(boxes)) if boxes else None
                subject_changed = bool(center and previous_subject_center and
                    (max(abs(a-b) for a,b in zip(center,previous_subject_center)) > .12
                     or max((max(a/b,b/a) for a,b in zip(subject_size,previous_subject_size)
                             if a>0 and b>0), default=1.) > 1.3))
            candidates = (generate_adaptive_candidates if self.adaptive else generate_candidates)(
                self.video, size, self.layout)
            if self.production:
                candidates = [p for p in candidates if not p.name.startswith(("top", "upper"))]
                width,height=candidates[0].width,candidates[0].height
                candidates.append(Placement("middle-center",(self.video.width-width)//2,
                                             (self.video.height-height)//2,width,height))
                if self.video.height > self.video.width:
                    candidates = [p for p in candidates if p.name in {"bottom-center", "middle-center"}]
            if self.subject_reading_zone and self._face_side_type_is_readable(
                    min((r.scale for r in caption.resolved_word_styles),default=1.)):
                candidates.extend(self._subject_candidates(
                    size, block_frames, retained_name=persistent_anchor
                    if index and shot_ids[index] == shot_ids[index-1] and not subject_changed else None))
            if self.allowed_placements:
                # Authored design vocabulary only narrows existing candidates;
                # scoring, occupancy gates and degraded fallback remain shared.
                candidates = [p for p in candidates if p.name in self.allowed_placements]
                if not candidates:
                    raise ValueError("Template placement vocabulary has no supported candidates")
            by_name = {candidate.name: candidate for candidate in candidates}
            # Occupancy pre-filter: remove hard-excluded candidates and
            # record cost penalties for remaining costly ones, before scoring.
            # When occupancy_track is None or empty this is a no-op.
            (
                candidates,
                by_name,
                occ_cost_map,
                is_degraded,
                degraded_reason,
                occupancy_evaluated_count,
                occupancy_hard_excluded,
                occupancy_affected,
            ) = self._apply_occupancy_filter(
                candidates, by_name, display_start, display_end
            )
            if persistent_anchor is not None and persistent_anchor not in by_name:
                # The previously locked anchor was hard-excluded; release it.
                persistent_anchor = None
            sampled = (self._sample_visible_frames(display_start, display_end, analyses, timestamps)
                       if self.adaptive else self._sample_caption_frames(caption, analyses, timestamps))
            if self.subject_reading_zone:
                sampled = block_frames
            # These maps depend on the sampled frame, not on the candidate.
            head_maps = {id(frame): derive_upper_person_region(frame.person_map) for frame in sampled}
            scene_cut = any(
                frame.scene_cut
                and caption.caption.start <= frame.timestamp <= caption.caption.end
                for frame in sampled
            )
            if self.adaptive:
                # A cut during a held caption or between phrases must release
                # the old anchor at the next phrase, too.
                scene_cut = any(f.scene_cut for f in analyses[
                    bisect_right(timestamps, previous_start):bisect_right(timestamps, display_start)])
            if self.subject_reading_zone:
                scene_cut = index > 0 and shot_ids[index] != shot_ids[index - 1]
            previous_start = display_start
            anchor_placement = (
                by_name[persistent_anchor]
                if persistent_anchor is not None and not scene_cut
                else None
            )
            metrics = {
                candidate.name: self._candidate_metrics(
                    candidate,
                    sampled,
                    anchor_placement,
                    head_maps,
                )
                for candidate in candidates
            }
            qualities = {
                name: 1.0 - values["penalty"]
                for name, values in metrics.items()
            }
            # Apply occupancy cost penalties after normal scoring.
            for name, penalty in occ_cost_map.items():
                if name in qualities:
                    qualities[name] = max(0.0, qualities[name] - penalty)
            no_person_context = max(
                values["person"] for values in metrics.values()
            ) < NO_PERSON_CONTEXT_THRESHOLD
            portrait = self.video.height > self.video.width
            person_present = not no_person_context
            baseline_name = "bottom-center" if portrait else "scene-aware"
            bottom_center_available = "bottom-center" in by_name
            bottom_center_safe, _ = (
                self._anchor_safety(
                    metrics["bottom-center"],
                    self.person_safe_threshold, self.head_safe_threshold,
                )
                if bottom_center_available
                else (False, "unavailable")
            )
            effective_hysteresis = self.hysteresis
            best_raw_name = max(qualities, key=qualities.get)
            normal_choice = self._safe_choice(metrics, qualities)
            safety_override = normal_choice != best_raw_name
            previous_anchor = persistent_anchor or ""
            baseline_tiebreak_applied = False
            movement_improvement = 0.0
            change_reason = "initial-anchor"
            anchor_retained = False

            # Keep a safe reading zone across adjacent phrases. A cut alone
            # does not justify asking the viewer to search for the next line.
            retained_safe = (
                self.production and (portrait or self.subject_reading_zone)
                and not (self.subject_reading_zone and normal_choice.startswith("FACE_")
                         and normal_choice != persistent_anchor
                         and (scene_cut or subject_changed or not (persistent_anchor or '').startswith('FACE_')))
                and persistent_anchor in metrics
                and self._anchor_safety(
                    metrics[persistent_anchor], self.person_safe_threshold, self.head_safe_threshold
                )[0]
            )
            if retained_safe:
                anchor_retained = True
                change_reason = "stable-reading-zone"
            elif self.subject_reading_zone and normal_choice.startswith("FACE_"):
                persistent_anchor = normal_choice
                change_reason = "face-facing-reading-zone"
            elif portrait and bottom_center_safe and (
                self.preference is None or not self.preference.preferred_regions
                or self.preference.preferred_regions[0] == "bottom-center"
            ):
                persistent_anchor = "bottom-center"
                anchor_retained = previous_anchor == "bottom-center"
                movement_improvement = (
                    qualities["bottom-center"] - qualities[previous_anchor]
                    if previous_anchor in qualities
                    else 0.0
                )
                change_reason = (
                    "return-to-bottom"
                    if (
                        previous_anchor not in {"", "bottom-center"}
                    )
                    else "baseline-bottom"
                )
            elif persistent_anchor is None or scene_cut or (
                portrait and (persistent_anchor == "bottom-center" or persistent_anchor not in by_name)
            ):
                persistent_anchor, baseline_tiebreak_applied = (
                    self._new_anchor_choice(
                        metrics,
                        qualities,
                        normal_choice,
                        apply_portrait_tiebreak=portrait,
                    )
                )
                if scene_cut:
                    change_reason = "scene-cut"
                elif portrait:
                    change_reason = (
                        self._bottom_obstruction_reason(metrics["bottom-center"])
                        if "bottom-center" in metrics
                        else "occupancy-avoidance"
                    )
                else:
                    change_reason = "initial-anchor"
            else:
                if persistent_anchor not in metrics:
                    persistent_anchor, baseline_tiebreak_applied = (
                        self._new_anchor_choice(
                            metrics,
                            qualities,
                            normal_choice,
                            apply_portrait_tiebreak=portrait,
                        )
                    )
                    change_reason = "anchor-unavailable"
                else:
                    anchor_safe, unsafe_reason = self._anchor_safety(
                        metrics[persistent_anchor], self.person_safe_threshold, self.head_safe_threshold
                    )
                    movement_improvement = (
                        qualities[normal_choice] - qualities[persistent_anchor]
                    )
                    if not anchor_safe:
                        replacement, baseline_tiebreak_applied = (
                            self._new_anchor_choice(
                                metrics,
                                qualities,
                                normal_choice,
                                apply_portrait_tiebreak=portrait,
                            )
                        )
                        if replacement != persistent_anchor:
                            persistent_anchor = replacement
                            change_reason = self._obstruction_reason(
                                metrics.get(previous_anchor, next(iter(metrics.values()))),
                                fallback=unsafe_reason,
                            )
                            safety_override = True
                        else:
                            anchor_retained = True
                            change_reason = self._retained_reason(
                                person_present,
                                portrait=portrait,
                            )
                    elif self._should_change_anchor(movement_improvement):
                        persistent_anchor = normal_choice
                        change_reason = self._obstruction_reason(
                            metrics.get("bottom-center", next(iter(metrics.values()))),
                            fallback=self._quality_change_reason(
                                metrics.get(previous_anchor, next(iter(metrics.values()))),
                                metrics[persistent_anchor],
                            ),
                        )
                    else:
                        anchor_retained = True
                        change_reason = self._retained_reason(
                            person_present,
                            portrait=portrait,
                        )

            if persistent_anchor not in by_name:
                persistent_anchor = normal_choice if normal_choice in by_name else next(iter(by_name))
            selected_name = persistent_anchor
            if self.subject_reading_zone and center and (previous_subject_center is None
                    or subject_changed or previous_anchor != selected_name):
                previous_subject_center = center
                previous_subject_size = subject_size

            hysteresis_applied = (
                anchor_retained
                and normal_choice != persistent_anchor
                and not scene_cut
            )
            hysteresis_reason = (
                f"applied (improvement {movement_improvement:.3f} < "
                f"{effective_hysteresis:.3f})"
                if hysteresis_applied
                else "not needed"
            )
            previous_person_overlap = (
                metrics[previous_anchor]["person"]
                if previous_anchor in metrics
                else None
            )
            selected = by_name[selected_name]
            planned.append(PlacementPlan(
                caption_plan=caption,
                placement=selected,
                scores={name: round(score, 4) for name, score in qualities.items()},
                person_overlaps={
                    name: round(values["person"], 4)
                    for name, values in metrics.items()
                },
                head_overlaps={
                    name: round(values["head"], 4)
                    for name, values in metrics.items()
                },
                best_raw_candidate=best_raw_name,
                hysteresis_applied=hysteresis_applied,
                hysteresis_reason=hysteresis_reason,
                safety_override=safety_override,
                previous_person_overlap=previous_person_overlap,
                occlusion_opportunity=False,
                opportunity_score=0.0,
                no_person_context=no_person_context,
                effective_hysteresis=effective_hysteresis,
                baseline_tiebreak_applied=baseline_tiebreak_applied,
                foreground_overlaps={
                    name: round(values["foreground"], 4)
                    for name, values in metrics.items()
                },
                foreground_type=_foreground_type(sampled),
                persistent_anchor=persistent_anchor,
                previous_anchor=previous_anchor,
                anchor_retained=anchor_retained,
                movement_improvement=round(movement_improvement, 4),
                move_threshold=effective_hysteresis,
                change_reason=change_reason,
                temporary_placement=False,
                scene_cut=scene_cut,
                baseline_placement=baseline_name,
                person_present=person_present,
                bottom_center_safe=bottom_center_safe,
                display_start=display_start,
                display_end=display_end,
                preferred_regions=(
                    self.preference.preferred_regions
                    if self.preference is not None
                    else ()
                ),
                fallback_reason=degraded_reason if is_degraded else None,
                degraded=is_degraded,
                occupancy_evaluated_candidate_count=occupancy_evaluated_count,
                occupancy_hard_excluded_candidates=occupancy_hard_excluded,
                occupancy_affected=occupancy_affected,
            ))
        return planned

    def plan_reading_line(self, captions, analyses, caption_sizes, *, safe_area, anchor=None,
                          anchor_inset=0, left=None, face_overlap=READING_LINE_FACE_OVERLAP,
                          lock_shot=False, face_column=False, bottom_inset=None, bottom_overhangs=None,
                          focus=False, subject_maps=None, focus_variants=(), pinned=False):
        """Hold every block on one horizontally centered reading line.

        The primary position centers each block on a lower-middle line inside
        ``safe_area`` (normalized platform insets). A block moves only for a
        verified conflict: a detected face across its visible interval, hard
        occupancy, or high occupancy cost. It then takes the smallest vertical
        shift on the same centered axis that clears the conflict, keeps that
        line while it stays clear, and returns to the primary line only after
        consecutive clear blocks. Deterministic; no face chasing.

        ``anchor`` = (edge, fraction) pins that block edge ("top", "center",
        "bottom") at a fraction of frame height instead of the default line.
        ``anchor_inset`` is the effect padding inside the measured block, so the
        anchored edge is the text box rather than its shadow margin. ``left``
        pins the text box's left edge at that fraction of frame width instead
        of centering; a block that would cross the right safe inset moves left
        only as far as needed (never past the frame edge). ``face_overlap`` is
        the share of a face box the block must cover to count as occlusion.

        ``face_column`` centres each block on the speaker instead of the frame
        when one verified face is in most of its sampled frames (median face
        centre, held while it moves less than READING_LINE_FACE_COLUMN_HOLD of
        the width), and lets the line overlay that face: only occupancy
        conflicts move it.

        ``bottom_inset`` raises the safe area's bottom inset to at least that
        fraction of frame height; ``bottom_overhangs`` (px per block) is visible
        ink below each measured box that must also stay above it.

        ``lock_shot`` holds the anchored edge for a shot and keeps the previous
        block's edge when the new one would land within READING_LINE_SAME_START
        (also across cuts) or every position conflicts; a conflicting previous
        start is kept only if it also covers no more face area than the best
        position, not merely a face in no more frames. With an ``anchor``, the
        line itself rises once for the whole video, by up to that distance, so
        every block near it fits above the bottom bound at the same edge.

        ``focus`` (a top-anchored, ``left``-pinned line) instead takes each
        shot's start beside the shot's visual focus (``focus_starts``, with
        ``subject_maps``), in clear space; conflicts, holds and same-start
        rules then apply as usual. ``focus_variants`` are narrower
        compositions, each (captions, sizes) index-aligned and widest first: a
        shot whose blocks cannot sit clear of the subject takes the first that
        can, and its PlacementPlans carry those captions.

        ``pinned`` keeps every block on the anchored line: no conflict moves it.
        """
        if len(captions) != len(caption_sizes):
            raise ValueError("Every caption must have one measured bounding box.")
        analyses = sorted(analyses, key=lambda frame: frame.timestamp)
        timestamps = [frame.timestamp for frame in analyses]
        if bottom_inset is not None:
            safe_area = replace(safe_area, bottom=max(bottom_inset, safe_area.bottom))
        track, self.occupancy_track = self.occupancy_track, _without_background_planes(self.occupancy_track)
        try:
            result = self._plan_reading_line(captions, analyses, timestamps, caption_sizes,
                                            safe_area, anchor, anchor_inset, left, face_overlap, lock_shot,
                                            face_column, bottom_overhangs, focus, subject_maps,
                                            focus_variants, pinned)
            return result
        finally:
            self.occupancy_track = track

    def _plan_reading_line(self, captions, analyses, timestamps, caption_sizes, safe_area, anchor, anchor_inset,
                           left=None, face_overlap=READING_LINE_FACE_OVERLAP, lock_shot=False, face_column=False,
                           bottom_overhangs=None, focus=False, subject_maps=None, focus_variants=(),
                           pinned=False):
        portrait = self.video.height > self.video.width
        line = (READING_LINE_PORTRAIT if portrait else READING_LINE_LANDSCAPE) * self.video.height
        top = int(np.ceil(self.video.height * safe_area.top))
        bottom = self.video.height - int(np.ceil(self.video.height * safe_area.bottom))
        step = max(1, round(READING_LINE_STEP * self.video.height))
        held, held_edge, clear_streak, previous, planned = None, None, 0, None, []
        previous_edge, column = None, None
        home_edge, starts = None, None
        if focus and anchor is not None and anchor[0] == 'top' and left is not None:
            options = [list(caption_sizes), *(list(sizes) for _, sizes in focus_variants)]
            starts, chosen = self.focus_starts(captions, analyses, options, safe_area, top, bottom,
                                               (round(left * self.video.width - anchor_inset),
                                                anchor[1] * self.video.height - anchor_inset), bottom_overhangs,
                                               subject_maps)
            variants = [(captions, caption_sizes), *focus_variants]
            captions = [variants[k][0][i] for i, k in enumerate(chosen)]
            caption_sizes = [options[k][i] for i, k in enumerate(chosen)]
        elif lock_shot and anchor is not None:
            edge, fraction = anchor
            sign = {'top': -1, 'center': 0, 'bottom': 1}[edge]
            home_edge = fraction * self.video.height + sign * anchor_inset
            # Lowest anchored edge each block can take above the bottom bound.
            bounds = [bottom - (bottom_overhangs[i] if bottom_overhangs else 0) - h + (sign + 1) * h / 2
                      for i, h in enumerate(min(int(size[1]), bottom - top) for size in caption_sizes)]
            home_edge = min([home_edge, *(b for b in bounds
                                          if home_edge - b <= READING_LINE_SAME_START * self.video.height)])
        for index, (caption, (width, height)) in enumerate(zip(captions, caption_sizes)):
            start = caption.caption.start
            cut = index > 0 and any(f.scene_cut and captions[index-1].caption.start < f.timestamp <= start
                                   for f in analyses)
            if lock_shot and cut:
                held, held_edge, clear_streak = None, None, 0
            end = captions[index + 1].caption.start if index + 1 < len(captions) else self.video.duration
            frames = self._sample_visible_frames(start, end, analyses, timestamps) if analyses else []
            width = min(int(width), self.video.width - 2 * self.layout.margin_x)
            height = min(int(height), bottom - top)
            x = (self.video.width - width) // 2
            if left is not None:
                limit = self.video.width - int(np.ceil(self.video.width * safe_area.right)) - width
                x = max(0, min(round(left * self.video.width - anchor_inset), limit))
                if starts is not None:
                    x = max(0, min(starts[index][0], limit))
            if face_column:
                centre = self._single_face_centre(frames)
                if centre is None:
                    column = None
                elif column is None or abs(centre - column) > READING_LINE_FACE_COLUMN_HOLD * self.video.width:
                    column = centre
                if column is not None:
                    x = max(self.layout.margin_x,
                            min(round(column - width / 2), self.video.width - self.layout.margin_x - width))
            low, high = top + height / 2, bottom - height / 2
            if bottom_overhangs is not None:
                high = max(low, high - bottom_overhangs[index])
            if anchor is not None:
                edge, fraction = anchor
                line = fraction * self.video.height + {"top": height / 2 - anchor_inset, "center": 0.,
                                                       "bottom": anchor_inset - height / 2}[edge]
                if home_edge is not None:
                    line = home_edge + {"top": height / 2, "center": 0., "bottom": -height / 2}[edge]
                if starts is not None:
                    line = starts[index][1] + height / 2
            primary_center = max(low, min(high, line))
            edge = anchor[0] if anchor else 'center'
            if lock_shot and held_edge is not None:
                held = held_edge + {'top':height/2,'center':0.,'bottom':-height/2}[edge]
            evaluated = {}

            def evaluate(center):
                center = max(low, min(high, center))
                if center not in evaluated:
                    name = "lower-center" if center == primary_center else "offset-center"
                    placement = Placement(name, x, round(center - height / 2), width, height)
                    # Visible ink (edge, shadow) extends past the measured block;
                    # keep a breathing gap from cards and burned-in text.
                    gap = round(READING_LINE_OCCUPANCY_CLEARANCE * self.video.height)
                    probe = Placement(name, x - gap, placement.y - gap, width + 2 * gap, height + 2 * gap)
                    (_, _, cost_map, excluded, _, count, hard, affected) = self._apply_occupancy_filter(
                        [probe], {name: probe}, start, end)
                    face = self._face_presence(placement, frames, face_overlap)
                    cost = cost_map.get(name, 0.)
                    blocked = None if pinned else ("hard-occupancy" if excluded else "occupancy-cost"
                               if cost >= READING_LINE_COST_CONFLICT else "face-occlusion"
                               if face >= READING_LINE_FACE_PRESENCE and not face_column else None)
                    evaluated[center] = (placement, blocked, face, cost, count, hard, affected)
                return evaluated[center]

            primary = evaluate(primary_center)
            clear_streak = clear_streak + 1 if primary[1] is None else 0
            degraded = False
            if held is None and primary[1] is None:
                chosen, reason = primary, "initial-reading-line" if previous is None else "stable-reading-line"
            elif not lock_shot and held is not None and primary[1] is None and clear_streak >= READING_LINE_RETURN_BLOCKS:
                chosen, reason, held = primary, "return-to-reading-line", None
            elif held is not None and evaluate(held)[1] is None:
                chosen, reason = evaluate(held), "stable-offset-line"
            else:
                blocked = (evaluate(held)[1] if held is not None else None) or primary[1]
                # Smallest shift first; on equal distance prefer moving down,
                # away from faces and toward the conventional caption area.
                offsets = sorted({k * step * sign for k in range(1, int((high - low) / step) + 2)
                                  for sign in (1, -1)}, key=lambda d: (abs(d), d < 0))
                centers = [c for c in dict.fromkeys(max(low, min(high, primary_center + d)) for d in offsets)
                           if c != primary_center]
                clear = next((c for c in centers if evaluate(c)[1] is None), None)
                if clear is not None:
                    chosen, reason, held = evaluate(clear), f"{blocked}-shift", clear
                else:
                    # Every position conflicts: prefer no hard occupancy, then
                    # least face presence and cost, then the smallest shift.
                    # Shot-locked lines (Pastor) rank least face area covered
                    # before cost: in a close-up every position touches the
                    # face in every frame, and covering the head is worse than
                    # sharing the band with soft occupancy.
                    least = min([primary_center, *centers], key=lambda c: (
                        evaluate(c)[1] == "hard-occupancy", evaluate(c)[2],
                        round(self._face_coverage(evaluate(c)[0], frames), 3) if lock_shot else 0.,
                        evaluate(c)[3],
                        abs(c - primary_center)))
                    chosen, reason, degraded = evaluate(least), f"{blocked}-least-bad", True
                    held = None if least == primary_center else least
            if lock_shot and previous_edge is not None:
                kept_center = previous_edge + {'top': height / 2, 'center': 0., 'bottom': -height / 2}[edge]
                kept = evaluate(kept_center)
                reachable = abs(kept[0].y + height / 2 - kept_center) <= .5
                near = abs(kept[0].y - chosen[0].y) <= READING_LINE_SAME_START * self.video.height
                # When every position conflicts, moving trades one conflict for
                # another: stay unless that adds hard occupancy or face cover.
                no_worse = (degraded and chosen[1] is not None
                            and (kept[1] != "hard-occupancy" or chosen[1] == "hard-occupancy")
                            and kept[2] <= max(chosen[2], READING_LINE_FACE_PRESENCE - 1e-9))
                if no_worse:
                    # Equal frame counts can hide a start that covers far more face.
                    no_worse = (self._face_coverage(kept[0], frames)
                                <= self._face_coverage(chosen[0], frames) + FACE_COVER_TOLERANCE)
                if reachable and kept[0].y != chosen[0].y and ((kept[1] is None and near) or no_worse):
                    chosen, reason = kept, "same-start-held" if kept[1] is None else f"{reason}:held"
                    degraded = kept[1] is not None
                    held = None if kept[0].y == primary[0].y else max(low, min(high, kept_center))
            placement, _, face, cost, count, hard, affected = chosen
            planned.append(PlacementPlan(
                caption_plan=caption, placement=placement,
                scores={"primary": round(1. - primary[2] - primary[3], 4),
                        "selected": round(1. - face - cost, 4)},
                best_raw_candidate=primary[0].name,
                # Held off the primary line although it is clear this block.
                hysteresis_applied=placement.name != primary[0].name and primary[1] is None,
                hysteresis_reason=f"return after {READING_LINE_RETURN_BLOCKS} clear blocks",
                safety_override=placement.name != primary[0].name,
                effective_hysteresis=float(READING_LINE_RETURN_BLOCKS),
                persistent_anchor=placement.name, previous_anchor=previous.name if previous else "",
                anchor_retained=previous is not None and (
                    previous.y + previous.height / 2 == placement.y + placement.height / 2),
                change_reason=reason, baseline_placement=primary[0].name, scene_cut=cut,
                person_present=any(self._protected_heads(f) for f in frames),
                display_start=start, display_end=end,
                fallback_reason="all_reading_line_positions_conflict" if degraded else None,
                degraded=degraded, occupancy_evaluated_candidate_count=count,
                occupancy_hard_excluded_candidates=hard, occupancy_affected=affected,
            ))
            previous = placement
            if lock_shot:
                # Hold the authored edge, using each block's actual size.
                # Reserving the shot's largest rectangle can erase otherwise
                # clear face-side and below-face positions for smaller blocks.
                held_edge = placement.y + {'top':0.,'center':height/2,'bottom':height}[edge]
                held = placement.y + height/2
                previous_edge = held_edge
        return planned

    def focus_starts(self, captions, analyses, size_options, safe_area, top, bottom, home, overhangs=None,
                     subject_maps=None):
        """Per block, its shot's (left x, top y) start beside the visual focus and its size option.

        ``size_options`` holds index-aligned block sizes per composition, widest
        first; each shot takes the first whose largest block has a clear start,
        else the one covering least.

        Each shot's largest block goes where it covers no subject
        (``_subject_cells``, scored for every block over its own display, the
        worst block counting), its centre nearest the focus centre
        (``_focus_map``) while staying near the previous shot's start
        (``home`` for the first), and keeps that start while it is still clear
        and close to the focus. A shot without evidence or with diffuse
        evidence keeps the previous start. ``subject_maps`` maps analysed
        timestamps to boolean subject masks. Deterministic for given masks.
        """
        subject_maps = subject_maps or {}
        cuts = [i for i in range(1, len(captions))
                if any(f.scene_cut and captions[i - 1].caption.start < f.timestamp <= captions[i].caption.start
                       for f in analyses)]
        groups = [list(range(a, b)) for a, b in zip([0, *cuts], [*cuts, len(captions)])]
        left_bound = int(np.ceil(self.video.width * safe_area.left))
        right_bound = self.video.width - int(np.ceil(self.video.width * safe_area.right))
        diagonal = float(np.hypot(self.video.width, self.video.height))
        cols = FOCUS_GRID
        rows = max(1, round(cols * self.video.height / self.video.width))
        sy, sx = rows / self.video.height, cols / self.video.width
        starts, previous, chosen = [home] * len(captions), home, [0] * len(captions)
        for group in groups:
            first = captions[group[0]].caption.start
            last = captions[group[-1] + 1].caption.start if group[-1] + 1 < len(captions) else self.video.duration
            frames = [f for f in analyses if first <= f.timestamp < last]
            cells = [self._subject_cells(f, subject_maps.get(f.timestamp), (rows, cols)) for f in frames]
            density = self._focus_map(frames, cells)
            if density is None:
                for i in group:
                    starts[i] = previous
                continue
            # Per block, over its own display and frames with evidence only
            # (most analysed frames carry no subject mask; a caption group can
            # straddle a cut).
            seen = [c for c, evidence in cells if evidence]
            shot_ink = sum(seen) / len(seen)
            inks = []
            for i in group:
                end = captions[i + 1].caption.start if i + 1 < len(captions) else self.video.duration
                own = [c for f, (c, evidence) in zip(frames, cells)
                       if evidence and captions[i].caption.start <= f.timestamp < end]
                inks.append(np.pad((sum(own) / len(own) if own else shot_ink).cumsum(0).cumsum(1),
                                   ((1, 0), (1, 0))))
            ys, xs = np.mgrid[0:rows, 0:cols]
            fy, fx = (density * (ys + .5)).sum() / sy, (density * (xs + .5)).sum() / sx

            def cover(x, y, width, height):
                r0, r1 = int(y * sy), max(int(y * sy) + 1, int(np.ceil((y + height) * sy)))
                c0, c1 = int(x * sx), max(int(x * sx) + 1, int(np.ceil((x + width) * sx)))
                return max((ink[r1, c1] - ink[r0, c1] - ink[r1, c0] + ink[r0, c0]) / ((r1 - r0) * (c1 - c0))
                           for ink in inks)

            def distance(x, y, width, height):
                return np.hypot(x + width / 2 - fx, y + height / 2 - fy) / diagonal

            step = max(1, round(FOCUS_STEP * self.video.height))
            picked = None
            for option, sizes in enumerate(size_options):
                width = min(max(int(sizes[i][0]) for i in group), right_bound - left_bound)
                height = min(max(int(sizes[i][1]) + (overhangs[i] if overhangs else 0) for i in group),
                             bottom - top)
                best = None
                for y in range(top, max(top, bottom - height) + 1, step):
                    for x in range(left_bound, max(left_bound, right_bound - width) + 1, step):
                        covered = cover(x, y, width, height)
                        cost = (distance(x, y, width, height)
                                + FOCUS_HOLD_WEIGHT * np.hypot(x - previous[0], y - previous[1]) / diagonal)
                        key = (covered > FOCUS_MAX_COVER, covered if covered > FOCUS_MAX_COVER else 0., cost)
                        if best is None or key < best[0]:
                            best = (key, x, y)
                x, y = previous
                keep = (group[0] > 0 and x + width <= right_bound and y + height <= bottom
                        and cover(x, y, width, height) <= FOCUS_MAX_COVER
                        and distance(x, y, width, height) <= distance(best[1], best[2], width, height) + FOCUS_KEEP_SLACK)
                candidate = (best[0][:2], option, previous if keep else best[1:])
                if picked is None or candidate[0] < picked[0]:
                    picked = candidate
                if not best[0][0]:
                    break  # widest composition with a clear start
            _, option, previous = picked
            for i in group:
                starts[i], chosen[i] = previous, option
        return starts, chosen

    def _subject_cells(self, frame, subject, shape):
        """(subject cells, has evidence) of one frame on the focus grid.

        Cells hold the share of subject pixels: the BiRefNet ``subject`` mask
        widened by FOCUS_SUBJECT_MARGIN, confident faces, and detected people,
        foreground or products.
        """
        import cv2
        rows, cols = shape
        cell = np.zeros(shape, np.float32)
        evidence = False
        if isinstance(subject, np.ndarray) and subject.size:
            radius = max(1, round(FOCUS_SUBJECT_MARGIN * subject.shape[1]))
            widened = cv2.dilate(subject.astype(np.uint8), np.ones((2 * radius + 1, 2 * radius + 1), np.uint8))
            cell = np.maximum(cell, cv2.resize(widened.astype(np.float32), (cols, rows), interpolation=cv2.INTER_AREA))
            evidence = True
        for name in ('person_map', 'foreground_map', 'product_map'):
            part = getattr(frame, name)
            if isinstance(part, np.ndarray) and part.size and part.max() > 0:
                part = (part >= .5 * part.max()).astype(np.float32)
                cell = np.maximum(cell, cv2.resize(part, (cols, rows), interpolation=cv2.INTER_AREA))
                evidence = True
        for e in frame.face_directions:
            if e.confidence >= READING_LINE_FACE_CONFIDENCE:
                l, t, r, b = e.box
                cell[int(t * rows):int(np.ceil(b * rows)), int(l * cols):int(np.ceil(r * cols))] = 1.
                evidence = True
        return cell, evidence

    def _focus_map(self, frames, cells):
        """Where the viewer looks across ``frames``: a grid map summing to 1, or None.

        Confident faces, then people, then the segmented subject, then
        foreground or products, each normalized per frame. None without
        evidence or when the evidence is diffuse.
        """
        import cv2
        total = None
        for frame, (subject, evidence) in zip(frames, cells):
            if not evidence:
                continue
            rows, cols = subject.shape
            faces = np.zeros((rows, cols), np.float32)
            for e in frame.face_directions:
                if e.confidence >= READING_LINE_FACE_CONFIDENCE:
                    l, t, r, b = e.box
                    faces[int(t * rows):int(np.ceil(b * rows)), int(l * cols):int(np.ceil(r * cols))] = 1.
            parts = [(FOCUS_WEIGHTS['face'], faces), (FOCUS_WEIGHTS['subject'], subject)]
            for name, weight in (('person_map', FOCUS_WEIGHTS['person']),
                                 ('foreground_map', FOCUS_WEIGHTS['foreground']),
                                 ('product_map', FOCUS_WEIGHTS['foreground'])):
                part = getattr(frame, name)
                if isinstance(part, np.ndarray) and part.size:
                    parts.append((weight, cv2.resize(part.astype(np.float32), (cols, rows),
                                                     interpolation=cv2.INTER_AREA)))
            combined = np.zeros((rows, cols), np.float32)
            for weight, part in parts:
                if part.sum() > 0:
                    combined += weight * part / float(part.sum())
            if combined.sum() > 0:
                combined /= combined.sum()
                total = combined if total is None else total + combined
        if total is None:
            return None
        total /= total.sum()
        ordered = np.sort(total.ravel())[::-1]
        half = int(np.searchsorted(np.cumsum(ordered), .5)) + 1
        return None if half / total.size > FOCUS_MAX_HALF_MASS_AREA else total

    def hold_shot_placements(self, captions, analyses, placements, *, left_aligned=False, bottom_inset=None,
                             across_cuts=False):
        """Hold a shot's reading edge/centre X unless its measured box conflicts.

        Runs after a template's face-side selection so mode changes cannot
        release the held composition while faces and text still leave it clear.
        ``left_aligned`` (a left-pinned reading line) holds the top-left
        corner, where every row starts reading, instead. A held spot that is
        clear until a cut, and then only touches the next shot's face margin
        for a brief tail, is kept (``_clear_but_for_cut_tail``). ``bottom_inset``
        (fraction of frame height) tightens the safe bottom held blocks keep.
        ``across_cuts``: the first block's position is the home for the whole
        video; a conflicting block takes its own placement for that block only.
        When the home and that placement both touch a face, the home is kept
        only if it covers no more face area, so a lower spot grazing a face
        margin is not traded for a home across the face. Without
        ``across_cuts`` a shot holds between two such fallbacks as before.
        With it, consecutive blocks of a shot that left home for the lower
        band also share one bottom line (``_share_lower_line``).
        """
        intervals = [(p.display_start if p.display_start is not None else c.caption.start,
                      p.display_end if p.display_end is not None else c.caption.end)
                     for c,p in zip(captions,placements)]
        contexts = self.face_side_contexts(captions,analyses,display_intervals=intervals)
        cuts = sorted({f.timestamp for f in analyses if f.scene_cut})
        result, held, previous_shot = [], None, None
        for caption,entry,context in zip(captions,placements,contexts):
            tail_only = False
            if bottom_inset is not None:
                context = dict(context,safe_bottom=min(context['safe_bottom'],(1-bottom_inset)*self.video.height))
            shot = bisect_right(cuts,caption.caption.start)
            # A block still spoken past the cut shows its spot in this shot,
            # so the shot keeps that spot, but only while it is fully clear.
            carried = (shot != previous_shot and not across_cuts and held is not None and shot > 0
                       and self._spoken_into_shot(result[-1], cuts[shot - 1]))
            if shot != previous_shot and not across_cuts and not carried:
                held = None
            candidate, conflict = entry.placement, None
            held_degraded = False
            if held is not None:
                # A below-face block holds its bottom reading edge. Growing
                # support rows then extend upward within the lower band rather
                # than falling outside the frame and jumping back to the top.
                y = (held.y+held.height-candidate.height if held.y+held.height/2 > self.video.height/2
                     else held.y)
                if held.name.startswith('FACE_'):
                    y = round(held.y+held.height/2-candidate.height/2)
                x = round(held.x+held.width/2-candidate.width/2)
                if left_aligned:
                    x, y = held.x, held.y
                kept = replace(candidate, name=held.name, x=x, y=y)
                conflict = self._face_side_violation(context,kept)
                tail_only = (conflict == 'face-overlap'
                             and self._clear_but_for_cut_tail(context, kept, cuts))
                if tail_only:
                    conflict = None
                if conflict is None:
                    candidate = kept
                elif (not carried and conflict == 'face-overlap'
                      and self._face_side_violation(context,candidate) == conflict
                      and (not across_cuts or self._face_coverage(kept, context['frames'])
                           <= self._face_coverage(candidate, context['frames']) + FACE_COVER_TOLERANCE)):
                    # Two face-conflicting fallbacks are not a safe reason to
                    # jump across the shot. Hold until a clear slot is available.
                    candidate, held_degraded = kept, True
            reason = ('shot-held-degraded:face-overlap' if held_degraded else
                      'shot-held:brief-cut-tail' if tail_only else
                      'shot-held:spoken-across-cut' if carried and conflict is None else
                      'shot-held' if held is not None and conflict is None else
                      f'shot-conflict:{conflict}' if conflict and not carried else
                      'scene-cut' if previous_shot is not None else 'initial-shot')
            result.append(replace(entry,placement=candidate,change_reason=reason,
                                  anchor_retained=reason.startswith('shot-held'),scene_cut=shot != previous_shot,
                                  degraded=entry.degraded or held_degraded,
                                  fallback_reason='shot-has-no-clear-face-position' if held_degraded else entry.fallback_reason,
                                  persistent_anchor=candidate.name))
            if not (across_cuts and held is not None):  # across cuts the home never moves
                held = candidate
            previous_shot = shot
        if across_cuts:
            result = self._share_lower_line(captions, result, contexts, cuts)
        return result

    def _share_lower_line(self, captions, placements, contexts, cuts):
        """Give consecutive lower-band blocks of a shot one bottom reading line.

        Each such block picked its own height, so a caption below a speaker
        stepped up and down within the shot. A run takes one of its own bottom
        edges that suits every member: inside the safe area, no more face area
        than before and no new face or source-text conflict. The run ends
        where no single edge does. Home and beside-face blocks never move.
        """
        result = list(placements)

        def lower(i):
            p = result[i].placement
            return (not p.name.startswith('FACE_') and p.y + p.height / 2 > self.video.height / 2
                    and not result[i].change_reason.startswith(('shot-held', 'initial-shot')))

        def accepts(i, bottom):
            context, own = contexts[i], result[i].placement
            moved = replace(own, y=round(bottom - own.height))
            if moved.y == own.y:
                return True
            if self._face_side_violation(context, moved, bounds_only=True):
                return False
            # Source text is checked apart from faces: the first failed check
            # alone would hide it behind a face conflict.
            unseen = dict(context, frames=[])
            if self._face_side_violation(unseen, moved) and not self._face_side_violation(unseen, own):
                return False
            if self._face_side_violation(context, moved) and not self._face_side_violation(context, own):
                return False
            return (self._face_coverage(moved, context['frames'])
                    <= self._face_coverage(own, context['frames']) + FACE_COVER_TOLERANCE)

        def shared(members):
            edges = [result[i].placement.y + result[i].placement.height for i in members]
            fitting = [edge for edge in dict.fromkeys(edges) if all(accepts(i, edge) for i in members)]
            # The edge most members already hold, then the lowest.
            return max(fitting, key=lambda edge: (edges.count(edge), edge), default=None)

        shots = [bisect_right(cuts, c.caption.start) for c in captions]
        start = 0
        while start < len(result):
            if not lower(start):
                start += 1
                continue
            stop, edge = start + 1, None
            while stop < len(result) and shots[stop] == shots[start] and lower(stop):
                joined = shared(range(start, stop + 1))
                if joined is None:
                    break
                stop, edge = stop + 1, joined
            if edge is not None:
                for i in range(start, stop):
                    own = result[i].placement
                    if round(edge - own.height) != own.y:
                        result[i] = replace(result[i], placement=replace(own, y=round(edge - own.height)),
                                            change_reason=f'{result[i].change_reason}:shared-lower-line')
            start = stop
        return result

    @staticmethod
    def _spoken_into_shot(previous, cut):
        """Whether ``previous`` (a placed block) is still spoken, so still shown, after ``cut``.

        Silent holds are trimmed at cuts (``trim_post_speech_tails_at_cuts``).
        """
        words = previous.caption_plan.caption.words
        return bool(words) and max(w.end for w in words) > cut

    def _clear_but_for_cut_tail(self, context, placement, cuts):
        """Whether ``placement`` is blocked only by margin contact in a brief tail past a cut.

        A block spanning a cut by a few frames would otherwise move for its whole
        display, jumping inside the shot it is read in. Every check must pass
        before the cut; after it, no face box itself may lie under the block.
        """
        cut = next((t for t in cuts if context['start'] < t < context['end']
                    and context['end'] - t <= HOLD_BRIEF_CUT_TAIL_SECONDS), None)
        if cut is None:
            return False
        before = dict(context, end=cut, frames=[f for f in context['frames'] if f.timestamp < cut])
        if self._face_side_violation(before, placement):
            return False
        # Bounds and occupancy over the whole display, faces aside.
        if self._face_side_violation(dict(context, frames=[]), placement):
            return False
        width, height = self.video.width, self.video.height
        return not any(placement.x < box[2] * width and placement.x + placement.width > box[0] * width
                       and placement.y < box[3] * height and placement.y + placement.height > box[1] * height
                       for f in context['frames'] if cut <= f.timestamp < context['end']
                       for box in self._verified_faces(f))

    def _single_face_centre(self, frames):
        """Median centre x (px) of the one verified face in most frames, else None."""
        centres = [(faces[0][0] + faces[0][2]) / 2 * self.video.width
                   for faces in (self._verified_faces(frame) for frame in frames) if len(faces) == 1]
        return float(np.median(centres)) if frames and len(centres) * 2 > len(frames) else None

    @staticmethod
    def _verified_faces(frame):
        """Confident detector faces only; never coarse upper-person proxies."""
        return [d.box for d in getattr(frame, "face_directions", ())
                if d.confidence >= READING_LINE_FACE_CONFIDENCE]

    def _protected_heads(self, frame):
        """Verified faces plus, under person head avoidance, faceless person heads."""
        return [*self._verified_faces(frame), *self._unverified_person_heads(frame)]

    def _unverified_person_heads(self, frame):
        """Normalized head boxes of person-mask components holding no verified face.

        A masked or helmeted person, or a dark silhouette, is still a person:
        the face detector misses them but the person mask does not. Empty
        unless ``person_head_avoidance`` is enabled.
        """
        mask = getattr(frame, 'person_map', None)
        if not self.person_head_avoidance or not isinstance(mask, np.ndarray) or mask.size == 0:
            return []
        rows, cols = mask.shape[:2]
        maximum = 255. if np.issubdtype(mask.dtype, np.integer) else 1.
        binary = (mask.astype(np.float32) >= .5 * maximum).astype(np.uint8)
        count, _labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        faces = self._verified_faces(frame)
        heads = []
        for label in range(1, count):
            x, y, w, h, area = stats[label]
            if area < PERSON_HEAD_MIN_AREA * rows * cols:
                continue
            box = (x / cols, y / rows, (x + w) / cols, (y + h) / rows)
            if any(box[0] <= (f[0]+f[2])/2 <= box[2] and box[1] <= (f[1]+f[3])/2 <= box[3] for f in faces):
                continue
            head = min(PERSON_HEAD_SHARE * h / rows, (w / cols) * self.video.width / self.video.height)
            heads.append((box[0], box[1], box[2], box[1] + head))
        return heads

    def _face_presence(self, placement, frames, face_overlap=READING_LINE_FACE_OVERLAP):
        """Share of frames in which the padded block covers a verified face.

        Detector boxes already include a forehead/chin margin, so grazing that
        margin is not occlusion: the block must cover READING_LINE_FACE_OVERLAP
        of the face box.
        """
        if not frames:
            return 0.
        pad = READING_LINE_FACE_PADDING * min(self.video.width, self.video.height)
        x0, y0 = placement.x - pad, placement.y - pad
        x1, y1 = placement.x + placement.width + pad, placement.y + placement.height + pad

        def covered(box):
            bx0, by0 = box[0] * self.video.width, box[1] * self.video.height
            bx1, by1 = box[2] * self.video.width, box[3] * self.video.height
            overlap = max(0., min(x1, bx1) - max(x0, bx0)) * max(0., min(y1, by1) - max(y0, by0))
            return overlap >= face_overlap * max(1., (bx1 - bx0) * (by1 - by0))

        hits = sum(any(covered(box) for box in self._protected_heads(frame)) for frame in frames)
        return hits / len(frames)

    def _face_coverage(self, placement, frames):
        """Mean share of the most-covered verified face box under the padded block."""
        if not frames:
            return 0.
        pad = READING_LINE_FACE_PADDING * min(self.video.width, self.video.height)
        x0, y0 = placement.x - pad, placement.y - pad
        x1, y1 = placement.x + placement.width + pad, placement.y + placement.height + pad

        def share(box):
            bx0, by0 = box[0] * self.video.width, box[1] * self.video.height
            bx1, by1 = box[2] * self.video.width, box[3] * self.video.height
            overlap = max(0., min(x1, bx1) - max(x0, bx0)) * max(0., min(y1, by1) - max(y0, by0))
            return overlap / max(1., (bx1 - bx0) * (by1 - by0))

        return sum(max((share(box) for box in self._protected_heads(frame)), default=0.)
                   for frame in frames) / len(frames)

    def _subject_evidence(self, frames):
        """Resolve one local face envelope and a stable facing preference.

        Only unambiguous, confident single-face blocks qualify. Existing YuNet
        orientation prefers the facing side; unknown direction uses safe space.
        Unknown/multi-person footage retains the conventional safe vocabulary.
        """
        if not frames:
            return (), None
        directions = [d for f in frames for d in getattr(f, "face_directions", ())
                      if d.confidence >= .7]
        if directions:
            if any(len(f.face_directions) > 1 for f in frames):
                return (), None
            boxes = [d.box for d in directions]
        else:
            if any(len(f.face_boxes) > 1 for f in frames):
                return (), None
            boxes = [f.face_boxes[0] for f in frames
                     if len(f.face_boxes) == 1 and f.person_confidence >= .7]
        if not boxes or len(boxes) / len(frames) < .5:
            return (), None
        left = sum(d.facing == "left" for d in directions)
        right = sum(d.facing == "right" for d in directions)
        preferred = ("FACE_LEFT" if directions and left / len(directions) >= .6 else
                     "FACE_RIGHT" if directions and right / len(directions) >= .6 else None)
        return boxes, preferred

    def _face_side_type_is_readable(self, minimum_scale):
        from magic_hour_subtitles._4_layout.resolved_caption_fit import minimum_readable_font_size
        return self.font_size is None or round(self.font_size*minimum_scale) >= minimum_readable_font_size(self.video)

    def _subject_candidates(self, size, frames, *, retained_name=None):
        """Reuse existing face-relative geometry; no active-speaker inference."""
        boxes, preferred = self._subject_evidence(frames)
        if not boxes:
            return []
        from .podcast_placement import (
            FACE_LEFT, FACE_RIGHT, SpeakerState, compute_speaker_relative_coordinates,
        )
        face = (min(b[0] for b in boxes), min(b[1] for b in boxes),
                max(b[2] for b in boxes), max(b[3] for b in boxes))
        speaker = SpeakerState("single-person", face_box=face, confidence=.7)
        result = []
        padding = min(self.video.width, self.video.height) * .025
        for name in (FACE_LEFT, FACE_RIGHT):
            p = compute_speaker_relative_coordinates(
                name, self.video, self.layout, size, speaker, [], face_margin=padding+1)
            # Coordinate clamping must not turn an aside into text across eyes.
            if any(p.x < b[2]*self.video.width + padding
                   and p.x+p.width > b[0]*self.video.width - padding
                   and p.y < b[3]*self.video.height + padding
                   and p.y+p.height > b[1]*self.video.height - padding for b in boxes):
                continue
            result.append(p)
        # Prefer head-facing space only when orientation agrees across the
        # visible block. Safety still wins if that side cannot contain the ink.
        preferred_candidates = [p for p in result if p.name in (preferred, retained_name)]
        return preferred_candidates or result

    def _safe_choice(
        self,
        metrics: dict[str, dict[str, float]],
        qualities: dict[str, float],
    ) -> str:
        eligible = self._eligible_anchor_names(metrics, self.person_safe_threshold, self.head_safe_threshold)
        if self.subject_reading_zone:
            # A detected-face aside is the authored reading position, provided
            # it passes every safety gate. Clutter scoring must not silently
            # send a valid aside back to the generic bottom baseline.
            adjacent = [name for name in eligible if name.startswith("FACE_")
                        and self._anchor_safety(metrics[name], self.person_safe_threshold,
                                                self.head_safe_threshold)[0]]
            if adjacent:
                return max(adjacent, key=lambda name: (qualities[name], name))
        if self.preference is not None:
            return self._preferred_choice(eligible, qualities)
        return max(eligible, key=lambda name: qualities[name])

    def _preferred_choice(
        self,
        eligible: list[str],
        qualities: dict[str, float],
    ) -> str:
        """Prefer policy order only among candidates already near-best."""
        best_quality = max(qualities[name] for name in eligible)
        comparable = [
            name for name in eligible
            if best_quality - qualities[name] <= NO_PERSON_QUALITY_TIE_BAND
        ]
        priority = {
            name: index
            for index, name in enumerate(self.preference.preferred_regions)
        }
        return min(
            comparable,
            key=lambda name: (
                priority.get(name, len(priority)),
                NO_PERSON_BASELINE_PRIORITY.get(name, 2),
                -qualities[name],
                name,
            ),
        )

    @staticmethod
    def _eligible_anchor_names(
        metrics: dict[str, dict[str, float]],
        person_safe_threshold: float = PERSON_SAFE_THRESHOLD,
        head_safe_threshold: float = HEAD_SAFE_THRESHOLD,
    ) -> list[str]:
        head_safe = [
            name
            for name, values in metrics.items()
            if values["head"] <= head_safe_threshold
        ]
        if head_safe:
            eligible = head_safe
        else:
            minimum_head = min(
                values["head"] for values in metrics.values()
            )
            eligible = [
                name
                for name, values in metrics.items()
                if values["head"] <= minimum_head + PERSON_TIE_TOLERANCE
            ]

        person_safe = [
            name
            for name in eligible
            if metrics[name]["person"] <= person_safe_threshold
        ]
        if person_safe:
            eligible = person_safe
        else:
            minimum_person = min(metrics[name]["person"] for name in eligible)
            eligible = [
                name for name in eligible
                if metrics[name]["person"]
                <= minimum_person + PERSON_TIE_TOLERANCE
            ]
        foreground_safe = [
            name for name in eligible
            if metrics[name]["object_foreground"] <= FOREGROUND_SAFE_THRESHOLD
        ]
        if foreground_safe:
            eligible = foreground_safe
        clutter_safe = [
            name for name in eligible
            if metrics[name]["clutter"] <= CLUTTER_UNSAFE_THRESHOLD
        ]
        if clutter_safe:
            eligible = clutter_safe
        motion_safe = [
            name for name in eligible
            if metrics[name]["motion"] <= MOTION_UNSAFE_THRESHOLD
        ]
        return motion_safe or eligible

    def _new_anchor_choice(
        self,
        metrics: dict[str, dict[str, float]],
        qualities: dict[str, float],
        normal_choice: str,
        *,
        apply_portrait_tiebreak: bool,
    ) -> tuple[str, bool]:
        if not apply_portrait_tiebreak or (
            self.preference is not None and self.preference.preferred_regions
            and self.preference.preferred_regions[0] != "bottom-center"
        ):
            return normal_choice, False
        return self._baseline_choice(
            qualities,
            normal_choice,
            candidate_names=self._eligible_anchor_names(metrics, self.person_safe_threshold, self.head_safe_threshold),
        )

    @staticmethod
    def _anchor_safety(metrics: dict[str, float], person_safe_threshold: float = PERSON_SAFE_THRESHOLD,
                       head_safe_threshold: float = HEAD_SAFE_THRESHOLD) -> tuple[bool, str]:
        if metrics["head"] > head_safe_threshold:
            return False, "person-safety"
        if metrics["person"] > person_safe_threshold:
            return False, "person-safety"
        if metrics["object_foreground"] > FOREGROUND_SAFE_THRESHOLD:
            return False, "foreground-safety"
        if metrics["clutter"] > CLUTTER_UNSAFE_THRESHOLD:
            return False, "clutter-improvement"
        if metrics["motion"] > MOTION_UNSAFE_THRESHOLD:
            return False, "motion-improvement"
        return True, "retained-anchor"

    @staticmethod
    def _obstruction_reason(
        metrics: dict[str, float],
        *,
        fallback: str,
    ) -> str:
        if (
            metrics["person"] > PERSON_SAFE_THRESHOLD
            or metrics["head"] > HEAD_SAFE_THRESHOLD
        ):
            return "person-obstruction"
        if metrics["object_foreground"] > FOREGROUND_SAFE_THRESHOLD:
            return "foreground-obstruction"
        return fallback

    @classmethod
    def _bottom_obstruction_reason(cls, metrics: dict[str, float]) -> str:
        if metrics["clutter"] > CLUTTER_UNSAFE_THRESHOLD:
            fallback = "clutter-improvement"
        elif metrics["motion"] > MOTION_UNSAFE_THRESHOLD:
            fallback = "motion-improvement"
        else:
            fallback = "foreground-obstruction"
        return cls._obstruction_reason(
            metrics,
            fallback=fallback,
        )

    @staticmethod
    def _retained_reason(person_present: bool, *, portrait: bool) -> str:
        if not portrait:
            return "retained-anchor"
        return (
            "person-aware-retained"
            if person_present
            else "foreground-obstruction"
        )

    def _should_change_anchor(self, improvement: float) -> bool:
        return improvement >= self.hysteresis

    @staticmethod
    def _quality_change_reason(
        current: dict[str, float],
        replacement: dict[str, float],
    ) -> str:
        if current["clutter"] - replacement["clutter"] >= 0.20:
            return "clutter-improvement"
        if current["motion"] - replacement["motion"] >= 0.20:
            return "motion-improvement"
        return "quality-improvement"

    @staticmethod
    def _baseline_choice(
        qualities: dict[str, float],
        normal_choice: str,
        *,
        candidate_names: list[str] | None = None,
    ) -> tuple[str, bool]:
        allowed = candidate_names or list(qualities)
        best_quality = max(qualities[name] for name in allowed)
        comparable = [
            name
            for name in allowed
            if best_quality - qualities[name] <= NO_PERSON_QUALITY_TIE_BAND
        ]
        selected = min(
            comparable,
            key=lambda name: (
                NO_PERSON_BASELINE_PRIORITY.get(name, 2),
                -qualities[name],
                name,
            ),
        )
        return selected, selected != normal_choice

    def _candidate_metrics(
        self,
        candidate: Placement,
        frames: list[FrameAnalysis],
        previous: Placement | None,
        head_maps: dict[int, np.ndarray] | None = None,
    ) -> dict[str, float]:
        person = self._robust([
            region_score(frame.person_map, candidate, self.video) for frame in frames
        ])
        foreground = self._robust([
            region_score(_foreground_map(frame), candidate, self.video)
            for frame in frames
        ])
        object_foreground = max(0.0, foreground - person)
        head = self._robust([
            region_score(head_maps[id(frame)] if head_maps is not None
                         else derive_upper_person_region(frame.person_map), candidate, self.video)
            for frame in frames
        ])
        if self.subject_reading_zone:
            # Coarse person-map averages dilute a face intersection when a
            # large display block grows. Apply the existing detected face
            # exclusion to conventional candidates as well as face-aside ones.
            pad = min(self.video.width, self.video.height) * .025
            # Reliable detected faces supersede the coarse upper-body proxy.
            # Otherwise shoulders can incorrectly veto genuine face-side space.
            # Person/foreground/occupancy gates still apply independently.
            if sum(any(d.confidence >= .7 for d in getattr(f, "face_directions", ()))
                   for f in frames) >= len(frames)*.5:
                head = 0.
            if any(candidate.x < b[2]*self.video.width + pad
                   and candidate.x+candidate.width > b[0]*self.video.width - pad
                   and candidate.y < b[3]*self.video.height + pad
                   and candidate.y+candidate.height > b[1]*self.video.height - pad
                   for f in frames
                   for b in ([d.box for d in getattr(f, "face_directions", ()) if d.confidence >= .7]
                             or (f.face_boxes if f.person_confidence >= .7 else ()))):
                head = 1.
        clutter = self._robust([
            region_score(frame.clutter_map, candidate, self.video) for frame in frames
        ])
        motion = self._robust([
            region_score(frame.motion_map, candidate, self.video) for frame in frames
        ])
        clearance = 0.0
        if self.adaptive:
            # A brief face/hand intrusion must not disappear in a percentile.
            person = max(region_score(f.person_map, candidate, self.video) for f in frames)
            head = max(region_score(head_maps[id(f)] if head_maps is not None
                                    else derive_upper_person_region(f.person_map), candidate, self.video) for f in frames)
            pad = round(min(self.video.width, self.video.height) * .025)
            halo = Placement(candidate.name, max(0, candidate.x - pad), max(0, candidate.y - pad),
                             candidate.width + 2 * pad, candidate.height + 2 * pad)
            clearance = max(region_score(f.person_map, halo, self.video) for f in frames)
            # Measure object occupancy per frame, before reducing over time.
            object_foreground = max(max(0., region_score(_foreground_map(f), candidate, self.video)
                                        - region_score(f.person_map, candidate, self.video)) for f in frames)
            foreground = max(region_score(_foreground_map(f), candidate, self.video) for f in frames)
        edge = self._edge_margin_penalty(candidate)
        safe_zone = self._portrait_safe_zone_penalty(candidate)
        movement = movement_penalty(candidate, previous, self.video)
        non_person_penalty = (
            0.12 * object_foreground
            + 0.20 * clutter
            + 0.10 * motion
            + 0.05 * edge
            + 0.04 * safe_zone
            + 0.14 * movement
        )
        if self.adaptive:
            # Readable negative space near the action beats a distant corner
            # with marginally fewer background edges.
            non_person_penalty += .18 * edge + .30 * clearance
        penalty = (
            0.52 * person
            + 0.12 * head
            + non_person_penalty
        )
        return {
            "person": person,
            "foreground": foreground,
            "object_foreground": object_foreground,
            "head": head,
            "clutter": clutter,
            "motion": motion,
            "edge": edge,
            "safe_zone": safe_zone,
            "movement": movement,
            "clearance": clearance,
            "non_person_penalty": non_person_penalty,
            "penalty": min(1.0, penalty),
        }

    @staticmethod
    def _sample_visible_frames(start, end, analyses, timestamps):
        """Cover the entire visible hold, including its boundary samples."""
        first = max(0, bisect_right(timestamps, start) - 1)
        last = min(len(analyses), bisect_left(timestamps, end))
        # A post-cut frame belongs to the next placement segment, not this one.
        if last < len(analyses) and not analyses[last].scene_cut:
            last += 1
        return analyses[first:max(first + 1, last)]

    def _sample_caption_frames(
        self,
        caption: CaptionPlan,
        analyses: list[FrameAnalysis],
        timestamps: list[float] | None = None,
    ) -> list[FrameAnalysis]:
        start = caption.caption.start
        duration = max(0.0, caption.caption.end - start)
        targets = [start + duration * fraction for fraction in (0.25, 0.50, 0.75)]
        selected: list[FrameAnalysis] = []
        seen: set[int] = set()
        if timestamps is None:
            analyses = sorted(analyses, key=lambda frame: frame.timestamp)
            timestamps = [frame.timestamp for frame in analyses]
        for target in targets:
            index = bisect_left(timestamps, target)
            neighbors = analyses[max(0, index - 1):min(len(analyses), index + 1)]
            nearest = min(neighbors, key=lambda frame: abs(frame.timestamp - target))
            if nearest.frame_index not in seen:
                selected.append(nearest)
                seen.add(nearest.frame_index)
        return selected

    def _robust(self, values: list[float]) -> float:
        return float(np.percentile(values, self.percentile)) if values else 0.0

    def _edge_margin_penalty(self, placement: Placement) -> float:
        center_x = placement.x + placement.width / 2
        center_y = placement.y + placement.height / 2
        horizontal = abs(center_x - self.video.width / 2) / max(
            1.0,
            self.video.width / 2,
        )
        vertical = abs(center_y - self.video.height / 2) / max(
            1.0,
            self.video.height / 2,
        )
        return min(1.0, (horizontal + vertical) / 2)

    def _portrait_safe_zone_penalty(self, placement: Placement) -> float:
        if self.video.height <= self.video.width:
            return 0.0
        top_gap = placement.y / max(1.0, self.video.height)
        bottom_gap = (
            self.video.height - placement.y - placement.height
        ) / max(1.0, self.video.height)
        comfortable = 0.08
        nearest = min(top_gap, bottom_gap)
        return max(0.0, min(1.0, (comfortable - nearest) / comfortable))

    def _apply_occupancy_filter(
        self,
        candidates: list[Placement],
        by_name: dict[str, Placement],
        display_start: float,
        display_end: float,
    ) -> tuple[
        list[Placement],
        dict[str, Placement],
        dict[str, float],
        bool,
        str,
        int,
        tuple[str, ...],
        bool,
    ]:
        """Filter candidates against the occupancy track before scoring.

        Returns (filtered_candidates, filtered_by_name, occ_cost_map, is_degraded, degraded_reason)
        where occ_cost_map maps candidate names to additive quality penalties.

        When occupancy_track is None or empty, returns the inputs unchanged
        with is_degraded=False and an empty penalty map.

        If all candidates are hard-excluded (degenerate state), selects the
        deterministic least-bad candidate as an explicit degraded fallback
        with machine-readable reason 'all_candidates_forbidden_degraded'.
        Never restores or automatically chooses hard-excluded candidates.
        """
        track = self.occupancy_track
        if track is None or not track.regions:
            return candidates, by_name, {}, False, "", 0, (), False

        w = max(1, self.video.width)
        h = max(1, self.video.height)
        legal: list[Placement] = []
        cost_map: dict[str, float] = {}
        evaluations: dict[str, tuple[Any, tuple[float, float, float, float]]] = {}

        for cand in candidates:
            rect_norm = (
                max(0.0, min(1.0, cand.x / w)),
                max(0.0, min(1.0, cand.y / h)),
                max(0.0, min(1.0, (cand.x + cand.width) / w)),
                max(0.0, min(1.0, (cand.y + cand.height) / h)),
            )
            if rect_norm[2] <= rect_norm[0] or rect_norm[3] <= rect_norm[1]:
                legal.append(cand)
                continue
            result = evaluate_candidate(rect_norm, display_start, display_end, track)
            evaluations[cand.name] = (result, rect_norm)
            if result.is_legal:
                legal.append(cand)
                if result.cost_penalty > 0.0:
                    cost_map[cand.name] = result.cost_penalty

        if not legal:
            # Degenerate: every candidate is hard-excluded.
            # Select the deterministic least-bad candidate only as an explicit degraded fallback.
            def _candidate_rank(cand: Placement) -> tuple[float, float, str]:
                eval_data = evaluations.get(cand.name)
                if eval_data is None:
                    return (0.0, 0.0, cand.name)
                eval_res, r_norm = eval_data
                return (*candidate_overlap_severity(r_norm, eval_res), cand.name)

            least_bad = min(candidates, key=_candidate_rank)
            filtered = [least_bad]
            hard_excluded = tuple(sorted(
                name for name, (result, _) in evaluations.items()
                if not result.is_legal
            ))
            affected = any(
                result.hard_excluded_by or result.costly_by or result.soft_cost_by
                for result, _ in evaluations.values()
            )
            return (
                filtered,
                {least_bad.name: least_bad},
                {},
                True,
                "all_candidates_forbidden_degraded",
                len(evaluations),
                hard_excluded,
                affected,
            )

        filtered_by_name = {c.name: c for c in legal}
        hard_excluded = tuple(sorted(
            name for name, (result, _) in evaluations.items()
            if not result.is_legal
        ))
        affected = any(
            result.hard_excluded_by or result.costly_by or result.soft_cost_by
            for result, _ in evaluations.values()
        )
        return (
            legal,
            filtered_by_name,
            cost_map,
            False,
            "",
            len(evaluations),
            hard_excluded,
            affected,
        )




def _two_person_frame(frame: FrameAnalysis) -> bool:
    """Two confident faces of comparable height share the frame."""
    heights = sorted((d.box[3]-d.box[1] for d in frame.face_directions if d.confidence >= .7), reverse=True)
    return len(heights) >= 2 and heights[1] >= TWO_PERSON_FACE_RATIO*heights[0]


def _foreground_map(frame: FrameAnalysis) -> np.ndarray:
    foreground = frame.foreground_map
    if isinstance(foreground, np.ndarray) and foreground.size:
        return foreground
    return frame.person_map


def _foreground_type(frames: list[FrameAnalysis]) -> str:
    types = {
        frame.foreground_type
        for frame in frames
        if frame.foreground_type in {"person", "object", "mixed"}
    }
    if "mixed" in types or ({"person", "object"} <= types):
        return "mixed"
    if "person" in types:
        return "person"
    if "object" in types:
        return "object"
    if any(np.any(frame.person_map) for frame in frames):
        return "person"
    return "none"


def plan_normal_mode_placements(
    plans: list[CaptionPlan],
    video_info: VideoInfo,
    layout: LayoutConfig,
    placement_engine: Any,
    occupancy_track: OccupancyTrack | None = None,
    cut_timestamps: tuple[float, ...] = (),
) -> list[PlacementPlan]:
    """Plan conservative placements for NORMAL subtitle mode with emergency occupancy escape.

    NORMAL Mode Placement Contract:
    1. Default anchor is BOTTOM_CENTER_SAFE for all captions.
    2. If and only if the caption rectangle at BOTTOM_CENTER_SAFE intersects a high-confidence
       FORBIDDEN occupancy region during that caption's visible interval (including hold tail):
       - Attempt a restrained emergency placement to MIDDLE_CENTER_SAFE.
       - Use only production-safe non-top anchors; prefer MIDDLE_CENTER_SAFE (smallest
         displacement from conventional location, no creative side placement).
       - Do not enable creative side placement, category styling, or dynamic motion.
       - Record machine-readable reason: 'normal_mode_forbidden_escape'.
    3. If MIDDLE_CENTER_SAFE is also hard-excluded (all safe candidates forbidden):
       - Select the deterministic least-bad candidate between BOTTOM_CENTER_SAFE and
         MIDDLE_CENTER_SAFE using candidate overlap severity.
       - Mark degraded=True with fallback_reason='all_candidates_forbidden_degraded'.
    4. Top/upper placements are strictly forbidden.
    5. When occupancy_track is None or empty, all captions remain at BOTTOM_CENTER_SAFE.
    """
    from ..._4_layout.geometry import BOTTOM_CENTER_SAFE, MIDDLE_CENTER_SAFE
    from .podcast_placement import compute_placement_coordinates
    from .display_intervals import resolve_caption_display_intervals

    placement_plans: list[PlacementPlan] = []
    w = max(1, video_info.width)
    h = max(1, video_info.height)
    display_intervals = resolve_caption_display_intervals(
        plans, video_info.duration, cut_timestamps
    )

    for idx, plan in enumerate(plans):
        caption_size = placement_engine.measure_dynamic_caption(plan)
        display_start, display_end = display_intervals[idx]

        default_cand = compute_placement_coordinates(
            BOTTOM_CENTER_SAFE, video_info, layout, caption_size
        )

        if occupancy_track is None or not occupancy_track.regions:
            placement_plans.append(
                PlacementPlan(
                    caption_plan=plan,
                    placement=default_cand,
                    scores={BOTTOM_CENTER_SAFE: 1.0},
                    best_raw_candidate=BOTTOM_CENTER_SAFE,
                    persistent_anchor=BOTTOM_CENTER_SAFE,
                    change_reason="baseline-bottom",
                    baseline_placement=BOTTOM_CENTER_SAFE,
                    display_start=display_start,
                    display_end=display_end,
                    candidate_anchors=(BOTTOM_CENTER_SAFE,),
                    fallback_reason=None,
                    degraded=False,
                    occupancy_evaluated_candidate_count=0,
                )
            )
            continue

        default_rect_norm = (
            max(0.0, min(1.0, default_cand.x / w)),
            max(0.0, min(1.0, default_cand.y / h)),
            max(0.0, min(1.0, (default_cand.x + default_cand.width) / w)),
            max(0.0, min(1.0, (default_cand.y + default_cand.height) / h)),
        )
        default_eval = evaluate_candidate(
            default_rect_norm, display_start, display_end, occupancy_track
        )

        if default_eval.is_legal:
            placement_plans.append(
                PlacementPlan(
                    caption_plan=plan,
                    placement=default_cand,
                    scores={BOTTOM_CENTER_SAFE: 1.0 - default_eval.cost_penalty},
                    best_raw_candidate=BOTTOM_CENTER_SAFE,
                    persistent_anchor=BOTTOM_CENTER_SAFE,
                    change_reason="baseline-bottom",
                    baseline_placement=BOTTOM_CENTER_SAFE,
                    display_start=display_start,
                    display_end=display_end,
                    candidate_anchors=(BOTTOM_CENTER_SAFE,),
                    fallback_reason=None,
                    degraded=False,
                    occupancy_evaluated_candidate_count=1,
                    occupancy_affected=bool(
                        default_eval.costly_by or default_eval.soft_cost_by
                    ),
                )
            )
            continue

        # Default bottom-center-safe is hard-excluded by a high-confidence FORBIDDEN region.
        # Restrained emergency escape: evaluate middle-center-safe.
        escape_cand = compute_placement_coordinates(
            MIDDLE_CENTER_SAFE, video_info, layout, caption_size
        )
        escape_rect_norm = (
            max(0.0, min(1.0, escape_cand.x / w)),
            max(0.0, min(1.0, escape_cand.y / h)),
            max(0.0, min(1.0, (escape_cand.x + escape_cand.width) / w)),
            max(0.0, min(1.0, (escape_cand.y + escape_cand.height) / h)),
        )
        escape_eval = evaluate_candidate(
            escape_rect_norm, display_start, display_end, occupancy_track
        )

        if escape_eval.is_legal:
            placement_plans.append(
                PlacementPlan(
                    caption_plan=plan,
                    placement=escape_cand,
                    scores={
                        BOTTOM_CENTER_SAFE: 0.0,
                        MIDDLE_CENTER_SAFE: 1.0 - escape_eval.cost_penalty,
                    },
                    best_raw_candidate=BOTTOM_CENTER_SAFE,
                    safety_override=True,
                    persistent_anchor=MIDDLE_CENTER_SAFE,
                    change_reason="normal_mode_forbidden_escape",
                    baseline_placement=BOTTOM_CENTER_SAFE,
                    display_start=display_start,
                    display_end=display_end,
                    candidate_anchors=(BOTTOM_CENTER_SAFE, MIDDLE_CENTER_SAFE),
                    fallback_reason="normal_mode_forbidden_escape",
                    degraded=False,
                    occupancy_evaluated_candidate_count=2,
                    occupancy_hard_excluded_candidates=(BOTTOM_CENTER_SAFE,),
                    occupancy_affected=True,
                )
            )
            continue

        # All safe candidates are hard-excluded (degenerate).
        # Deterministic least-bad candidate as an explicit degraded fallback.
        candidates_eval = [
            (default_cand, default_eval, default_rect_norm),
            (escape_cand, escape_eval, escape_rect_norm),
        ]

        def _severity(item: tuple[Placement, Any, tuple[float, float, float, float]]) -> tuple[float, float, str]:
            c, ev, r_norm = item
            return (*candidate_overlap_severity(r_norm, ev), c.name)

        least_bad_cand, least_bad_eval, _ = min(candidates_eval, key=_severity)
        placement_plans.append(
            PlacementPlan(
                caption_plan=plan,
                placement=least_bad_cand,
                scores={
                    BOTTOM_CENTER_SAFE: 0.0,
                    MIDDLE_CENTER_SAFE: 0.0,
                },
                best_raw_candidate=BOTTOM_CENTER_SAFE,
                safety_override=True,
                persistent_anchor=least_bad_cand.name,
                change_reason="all_candidates_forbidden_degraded",
                baseline_placement=BOTTOM_CENTER_SAFE,
                display_start=display_start,
                display_end=display_end,
                candidate_anchors=(BOTTOM_CENTER_SAFE, MIDDLE_CENTER_SAFE),
                fallback_reason="all_candidates_forbidden_degraded",
                degraded=True,
                occupancy_evaluated_candidate_count=2,
                occupancy_hard_excluded_candidates=(
                    BOTTOM_CENTER_SAFE,
                    MIDDLE_CENTER_SAFE,
                ),
                occupancy_affected=True,
            )
        )

    return placement_plans


def _without_background_planes(track):
    """Occupancy evidence without full-bleed card detections (reading line only).

    A transient-card region that spans the full frame width, touches the top or
    bottom edge and is at least READING_LINE_PLANE_MIN_HEIGHT tall is bounded by
    the frame on three sides; it is a flat background surface (desk, floor,
    sky), not a burned-in card. Other detectors and closed cards are kept.
    """
    if not track or not track.regions:
        return track
    from dataclasses import replace as _replace

    def plane(region):
        x0, y0, x1, y1 = region.rect
        return (region.detector_id.startswith("transient_card") and x0 <= .01 and x1 >= .99
                and (y0 <= .01 or y1 >= .99) and y1 - y0 >= READING_LINE_PLANE_MIN_HEIGHT)
    kept = tuple(r for r in track.regions if not plane(r))
    return track if len(kept) == len(track.regions) else _replace(track, regions=kept)
