"""Deterministic presentation beats and candidate choice, without geometry."""
from __future__ import annotations

from dataclasses import replace
import re
from typing import Sequence

from src.core.models import CaptionPlan, FrameAnalysis, Placement, VideoInfo
from ..placement.placement import region_score
from .contracts import (
    CompositionIntent as C, CreativePolicy, EditorialBeat, EvaluationRegion,
    VisualRole as R, WordPresentation,
)


# Deliberately grammatical, unlike semantic STOPWORDS (which also includes
# content nouns/verbs). Importance annotations always outrank de-emphasis.
FUNCTION_WORDS = frozenset("""
a an the our your my his her its their is am are was were be been being
i me we us you he she it they them for about of to at by from in on with
and or but as if that this these those who which than into over under
have has had do does did can could will would shall should may might must
i'm you're we're they're it's he's she's i've we've i'll we'll
""".split())


def is_function_word(text: str) -> bool:
    return re.sub(r"[^\w']", "", text.lower().replace('\u2019', "'")) in FUNCTION_WORDS


def resolve_roles(plan: CaptionPlan, indices: tuple[int, ...], policy: CreativePolicy) -> tuple[WordPresentation, ...]:
    grammar = policy.design_system
    primary = set(plan.primary_span)
    keywords = {i for span in plan.keyword_spans for i in span}
    # An isolated, semantically primary word may use MEGA; color remains a
    # separate keyword channel. Multiword primary spans stay at a common HERO.
    mega = (indices[0] if len(indices) == 1 and indices[0] in primary
            and grammar.max_mega_words else None)
    result = []
    for i in indices:
        role = (R.MEGA if i == mega else R.HERO if i in primary else R.KEY if i in keywords
                else R.SUPPORT if grammar.de_emphasize_function_words and is_function_word(plan.caption.words[i].text)
                else R.BODY)
        if not grammar.allow_scale_hero and role in (R.HERO, R.MEGA):
            role = R.BODY
        result.append(WordPresentation(i, role, i in keywords and grammar.allow_color_hero))
    return tuple(result)


def select_composition(presentation: tuple[WordPresentation, ...], *, narrow: bool = False) -> C:
    """Select semantic organization; Layer 4 resolves the actual line geometry."""
    count = len(presentation)
    heroes = [i for i, p in enumerate(presentation) if p.role in (R.HERO, R.MEGA)]
    if count == 1:
        return C.SINGLE_HERO
    if heroes and heroes[0] > 0 and heroes[-1] < count - 1:
        return C.HERO_SANDWICH
    if heroes and heroes[0] > 0 and all(p.role == R.SUPPORT for p in presentation[:heroes[0]]):
        return C.SUPPORT_HERO_STACK
    if narrow and count >= 3:
        return C.VERTICAL_BUILD
    if count >= 4 and heroes:
        return C.ASYMMETRIC_STACK
    if count >= 4 and any(p.role is R.SUPPORT for p in presentation):
        return C.VERTICAL_BUILD
    if any(p.accent for p in presentation):
        return C.INLINE_ACCENT
    return C.COMPACT_PHRASE


def resolve_beats(plans: Sequence[CaptionPlan], policy: CreativePolicy, *,
                  duration: float, narrow: bool = False,
                  scene_cuts: Sequence[float] = ()) -> tuple[EditorialBeat, ...]:
    """Build presentation windows; no ASR, chunking, or semantic field edits.

    Caption boundaries, punctuation and measured pauses are reset evidence.
    The five-word density limit is a display window, never an ASR rechunk.
    Close onsets coalesce by delaying reveal to the latest onset (never early).
    Cut timestamps annotate continuity; only silent tails are trimmed at cuts.
    """
    grammar = policy.design_system
    cadence = grammar.cadence
    result = []
    segment_id = 0
    for ci, plan in enumerate(plans):
        words = plan.caption.words
        if not words:
            continue
        if any(w.end < w.start or w.start < 0 for w in words) or any(
                b.start < a.start for a, b in zip(words, words[1:])):
            raise ValueError("DesignSystem requires ordered nonnegative source word timings")
        if any(i < 0 or i >= len(words) for i in (*plan.primary_span, *(i for s in plan.keyword_spans for i in s))):
            raise ValueError("Semantic span outside source caption")
        segments = []
        start, reason = 0, 'caption_boundary'
        for i in range(1, len(words)):
            reset = None
            if cadence.semantic_beat_reset:
                if words[i].start - words[i-1].end >= cadence.pause_reset_ms / 1000:
                    reset = 'pause'
                elif re.search(r'[.!?;:]\W*$', words[i-1].text):
                    reset = 'punctuation'
            if i-start >= grammar.typography.max_visible_words:
                # Avoid splitting a short authoritative semantic span where possible.
                span = next((s for s in (plan.primary_span, *plan.keyword_spans)
                             if i in s and s[0] > start), ())
                boundary = span[0] if span else i
                segments.append((tuple(range(start, boundary)), reason))
                start, reason = boundary, 'density_limit'
            if reset and i > start:
                segments.append((tuple(range(start, i)), reason))
                start, reason = i, reset
        segments.append((tuple(range(start, len(words))), reason))
        for si, (indices, reason) in enumerate(segments):
            if len(indices) > grammar.typography.max_visible_words:
                raise ValueError("Presentation window exceeds word budget")
            presentation = resolve_roles(plan, indices, policy)
            composition = select_composition(presentation, narrow=narrow)
            if composition not in grammar.compositions:
                composition = grammar.compositions[0]
            next_start = (words[segments[si+1][0][0]].start if si+1 < len(segments)
                          else plans[ci+1].caption.start if ci+1 < len(plans) else duration)
            speech_end = max(words[i].end for i in indices)
            end = min(duration, next_start, speech_end + cadence.completed_phrase_hold_ms[0]/1000)
            tail_cuts = [c for c in scene_cuts if speech_end <= c < end]
            if tail_cuts:
                end = min(tail_cuts)
            groups = []
            group = [indices[0]]
            for i in indices[1:]:
                if words[i].start - words[group[0]].start < cadence.min_state_ms/1000:
                    group.append(i)
                else:
                    groups.append(group)
                    group = [i]
            groups.append(group)
            # Merge close reveal boundaries without ever revealing future words.
            # A final state constrained by speech/cut timing may remain shorter.
            gi = 0
            while gi < len(groups)-1:
                if words[groups[gi+1][-1]].start - words[groups[gi][-1]].start < cadence.min_state_ms/1000:
                    groups[gi].extend(groups.pop(gi+1))
                    gi = max(0, gi-1)
                else:
                    gi += 1
            visible = []
            for gi, group in enumerate(groups):
                visible.extend(group)
                onset = words[group[-1]].start
                state_end = words[groups[gi+1][-1]].start if gi+1 < len(groups) else end
                if onset >= state_end:
                    raise ValueError("No positive presentation interval for source words")
                result.append(EditorialBeat(ci, segment_id, onset, state_end, indices,
                    tuple(visible), presentation, composition, reason if gi == 0 else None,
                    any(onset < c < state_end for c in scene_cuts)))
            segment_id += 1
    return tuple(result)


def select_placement(candidates: Sequence[Placement], frames: Sequence[FrameAnalysis],
                     video: VideoInfo, policy: CreativePolicy, *,
                     start: float, end: float, composition: C) -> tuple[Placement, dict[str, float]]:
    """Score measured candidates against real L1 evidence over the whole phrase."""
    if not candidates:
        raise ValueError("No contained DesignSystem candidates")
    relevant = [f for f in frames if start <= f.timestamp <= end]
    if not relevant and frames:
        relevant = [min(frames, key=lambda f: abs(f.timestamp-start))]
    scores = {}
    for candidate in candidates:
        region = EvaluationRegion(candidate.name)
        if region not in policy.allowed_placements:
            continue
        # Max occupancy across the phrase prevents a good first frame from
        # hiding a later collision. Center-over-subject is penalized, not favored.
        def occupancy(name):
            return max((region_score(getattr(f, name), candidate, video)
                        for f in relevant if getattr(f, name) is not None), default=0.)
        face, person = occupancy('face_map'), occupancy('person_map')
        if policy.design_system.face_overlap_hard_forbid and face > 0:
            continue
        penalty = 4*face + 1.5*person + occupancy('clutter_map') + .3*occupancy('motion_map')
        center = region in (EvaluationRegion.CENTER, EvaluationRegion.CENTER_OVER_SUBJECT)
        if composition in (C.SINGLE_HERO, C.COMPACT_PHRASE, C.HERO_SANDWICH):
            penalty += 0 if center else .08
        elif center:
            penalty += .08
        if region is EvaluationRegion.CENTER_OVER_SUBJECT:
            penalty += .20
        scores[candidate.name] = round(penalty, 8)
    eligible = [p for p in candidates if p.name in scores]
    if not eligible:
        raise ValueError("No DesignSystem candidate passes visual policy")
    return min(eligible, key=lambda p: (scores[p.name], list(policy.allowed_placements).index(EvaluationRegion(p.name)))), scores
