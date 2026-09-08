"""V2 evaluation-only planner: semantic-to-visual relation reasoning.

New capabilities vs V1:
  - visual_profile(): LITERAL/SITUATIONAL/METAPHORICAL/EMOTIONAL/ABSTRACT_NONVISUAL/UNCERTAIN
  - Contextual face_preservation_v2 (replaces blunt emotional_face_importance)
  - Emotional externalization: 'imagery can carry this meaning' distinct from 'face needed'
  - B-roll score V2 (relation-aware weighting)
  - Return-to-primary logic (prevents B-roll overstay based on context, not fixed timers)
  - Typography intent signal (metadata only; no rendering change)

Constraints:
  - No LLM / VLM / neural model calls
  - No production-package imports (magic_hour_subtitles.*)
  - Deterministic
  - Returns same CreativeDecision schema as V1; V2 fields in score_components
  - Does NOT overwrite V1 outputs
"""
import math
import re
from dataclasses import asdict, dataclass

from scripts.creative_planner import (
    BrollIntent, CreativeContext, CreativeDecision, validate_plan, unit,
)

# -- Linguistic feature sets: structural / discourse patterns -----------------
# Goal: detect HOW the text may be visualised, not WHAT topic it covers.

_FIRST_PERSON  = frozenset('i me my myself'.split())
_SECOND_PERSON = frozenset("you your youre".split())

# Physical-space prepositions that signal container metaphors
_CONTAINER_PREPS  = frozenset('inside within'.split())
_CONTAINER_PHRASE = re.compile(r'\bin (your|my|their|our|the|his|her)\b')
# Body-as-container nouns (the target of container metaphors)
_BODY_CONTAINERS  = frozenset('head mind heart soul chest gut brain skull'.split())

# Isolation/separation: spatial or social
_ISOLATION = frozenset('alone lonely isolation isolated separate apart solitary'.split())

# Emotional tokens: indicate internal-state content (both noun and verb forms)
_EMOTIONAL_TOKENS = frozenset(
    'feel feels felt fear fears love miss grief grieve disappear disappears '
    'vanish vanishes understand understood connect connects hope hopes wish '
    'sense senses afraid loneliness belonging closeness'.split()
)

# Markers of emotional state-change or release (high externalization potential)
_RELEASE = frozenset(
    'disappears disappear vanish vanishes lifts lifted gone free freed '
    'escape released fades fading'.split()
)

# Social actors (not the speaker themselves)
_SOCIAL_ACTORS = frozenset(
    'friend friends someone anyone everyone person people another partner '
    'stranger colleague neighbor others one'.split()
)

# Concrete physical objects with clear visual referents
_CONCRETE_OBJECTS = frozenset(
    'laptop computer phone camera car bike bicycle book table chair door '
    'window keyboard screen road bridge mountain river lake waterfall room '
    'building street office park'.split()
)

# Physical and social actions (broadened to include reaction/social verbs)
_CONCRETE_ACTIONS = frozenset(
    'typing walking running driving holding looking pointing sitting standing '
    'talking riding cycling writing reading gesturing react reacts reacted '
    'laughing laughs smiling smiles nodding going seeing watching working '
    'doing showing throwing catching'.split()
)

# Location / scene-setting words
_LOCATIONS = frozenset(
    'room house street office park school library cafe restaurant building '
    'city town neighborhood outside downtown hall auditorium classroom world'.split()
)

# Event verbs: signal scene existence without a named actor
_EVENT_VERBS = frozenset('happens happen occurs occur'.split())

# Logical/discourse connectives; high density -> abstract / non-visual
_DISCOURSE = frozenset(
    'basically essentially therefore however although because since thus hence '
    'moreover furthermore anyway regardless simply just it that which what '
    'means is are was were actually'.split()
)


# -- Feature extraction -------------------------------------------------------

def _features(text: str) -> dict:
    """Extract structural linguistic features. Token-level; no POS tagging."""
    toks = set(re.findall(r"[a-z']+", text.lower()))
    has_container_preps  = bool(toks & _CONTAINER_PREPS) or bool(_CONTAINER_PHRASE.search(text.lower()))
    has_body_containers  = bool(toks & _BODY_CONTAINERS)
    n = max(len(toks), 1)
    return dict(
        tokens=toks,
        first_person=bool(toks & _FIRST_PERSON),
        second_person=bool(toks & _SECOND_PERSON),
        social_actor=bool(toks & _SOCIAL_ACTORS),
        concrete_object=bool(toks & _CONCRETE_OBJECTS),
        concrete_action=bool(toks & _CONCRETE_ACTIONS),
        location=bool(toks & _LOCATIONS),
        event_verb=bool(toks & _EVENT_VERBS),
        emotional_token=bool(toks & _EMOTIONAL_TOKENS),
        isolation=bool(toks & _ISOLATION),
        release=bool(toks & _RELEASE),
        body_containers=has_body_containers,
        container_metaphor=has_container_preps and has_body_containers,
        discourse_density=len(toks & _DISCOURSE) / n,
        is_question='?' in text,
    )


# -- Relation classification --------------------------------------------------

RELATION_TYPES = frozenset(
    'LITERAL SITUATIONAL METAPHORICAL EMOTIONAL ABSTRACT_NONVISUAL UNCERTAIN'.split()
)


def _classify_relation(f: dict) -> tuple:
    """
    Priority-ordered structural relation type + evidence list.
    Returns (relation_type: str, evidence: list[str]).

    Priority:
      LITERAL > METAPHORICAL > SITUATIONAL > EMOTIONAL > ABSTRACT_NONVISUAL > UNCERTAIN
    """
    ev = []

    # LITERAL: direct physical action on concrete object
    if f['concrete_object'] and f['concrete_action']:
        ev.append('concrete object + concrete action -> direct visual representation exists')
        return 'LITERAL', ev

    # METAPHORICAL: physical-space words used to represent internal states
    if f['container_metaphor'] or (f['body_containers'] and f['isolation']):
        ev.append('container/spatial metaphor pattern -> internal state expressed spatially')
        if f['isolation']:
            ev.append('isolation marker present -> visual separation can externalize')
        if f['container_metaphor']:
            ev.append('container preposition + body-noun -> prototypical internal-state metaphor')
        return 'METAPHORICAL', ev

    # SITUATIONAL: social actor + any scene context,
    # OR event verb in a location (scene exists without a named actor)
    if f['social_actor'] and (
        f['location'] or f['concrete_object'] or f['concrete_action'] or f['event_verb']
    ):
        ev.append('social actor + scene context -> situational B-roll possible')
        return 'SITUATIONAL', ev
    if f['location'] and f['event_verb']:
        ev.append('location + event verb -> scene exists without named actor; SITUATIONAL')
        return 'SITUATIONAL', ev

    # EMOTIONAL (general): emotional token + NOT pure personal first-person confession
    if f['emotional_token'] and not (
        f['first_person'] and not f['second_person'] and not f['social_actor']
    ):
        if f['release']:
            ev.append('emotional-release token -> state-change can be shown visually')
        elif f['second_person']:
            ev.append('second-person emotional address -> viewer-directed; partially externalizable')
        else:
            ev.append('emotional token with general framing -> some externalization possible')
        return 'EMOTIONAL', ev

    # METAPHORICAL secondary: isolation marker alone
    if f['isolation']:
        ev.append('isolation marker without social context -> visual isolation / separation')
        return 'METAPHORICAL', ev

    # ABSTRACT_NONVISUAL: discourse-heavy, no concrete entities
    if f['discourse_density'] > 0.22 and not f['social_actor'] and not f['concrete_object']:
        ev.append(
            f"high discourse density ({f['discourse_density']:.2f}) + no concrete entities"
            ' -> explanatory; weak visual potential'
        )
        return 'ABSTRACT_NONVISUAL', ev

    # EMOTIONAL secondary: first-person + emotional (personal confession)
    if f['first_person'] and f['emotional_token']:
        ev.append('first-person + emotional token -> personal confession; face may be important')
        return 'EMOTIONAL', ev

    ev.append('no strong structural visual pattern -> uncertain')
    return 'UNCERTAIN', ev


# -- Continuous scoring functions ---------------------------------------------

def _visualizability(relation: str, f: dict) -> float:
    """Continuous visualizability score [0, 1]."""
    base = {'LITERAL': 0.90, 'SITUATIONAL': 0.72, 'METAPHORICAL': 0.68,
            'EMOTIONAL': 0.48, 'ABSTRACT_NONVISUAL': 0.10, 'UNCERTAIN': 0.18}[relation]
    boost = 0.05 * f['social_actor'] + 0.04 * f['concrete_object'] + 0.03 * f['location']
    discount = 0.18 * min(1.0, f['discourse_density'] * 4.0)
    return unit(base + boost - discount)


def _emotional_externalization(relation: str, f: dict) -> float:
    """
    Score [0, 1]: degree to which imagery can carry the semantic meaning
    instead of the speaker face.

    METAPHORICAL + isolation       -> very high (imagery IS the expression)
    EMOTIONAL + release marker     -> high (state-change has visual form)
    EMOTIONAL + second-person      -> moderate-high (viewer-directed)
    EMOTIONAL + third-person/actor -> low-moderate (general claim)
    EMOTIONAL + first-person only  -> low (personal confession)
    LITERAL / SITUATIONAL          -> low (illustrative, not externalizing)
    ABSTRACT / UNCERTAIN           -> very low
    """
    if relation == 'METAPHORICAL':
        base = 0.85
        if f['isolation']:
            base = 0.92
        if f['container_metaphor']:
            base = max(base, 0.88)
    elif relation == 'EMOTIONAL':
        if f['release']:
            base = 0.75
        elif f['second_person'] and not f['first_person']:
            base = 0.65
        elif f['social_actor'] and not f['first_person']:
            base = 0.40
        elif f['first_person'] and not f['social_actor']:
            base = 0.28
        else:
            base = 0.45
        if f['isolation']:
            base = min(1.0, base + 0.18)
    elif relation in ('LITERAL', 'SITUATIONAL'):
        base = 0.16
    else:
        base = 0.05
    return unit(base)


def _face_preservation_v2(relation: str, f: dict) -> float:
    """
    Contextual face-preservation value [0, 1].
    Evidence-based reasoning replacing V1 blunt: reflection -> 0.85.

    Formula:
      baseline                      + 0.30
      direct rhetorical question    + 0.25
      personal confession           + 0.28
      abstract explanation          + 0.20
      strong externalization (>0.75) - 0.30
      moderate externalization(>0.55)- 0.15
      metaphorical content          - 0.22
    """
    score = 0.30
    if f['is_question']:
        score += 0.25
    if f['first_person'] and not f['second_person'] and not f['social_actor']:
        score += 0.28
    if relation == 'ABSTRACT_NONVISUAL':
        score += 0.20
    ext = _emotional_externalization(relation, f)
    if ext >= 0.75:
        score -= 0.30
    elif ext >= 0.55:
        score -= 0.15
    if relation == 'METAPHORICAL':
        score -= 0.22
    return unit(score)


def _visual_concepts(relation: str, f: dict) -> list:
    """Short plausible visual concept descriptions (interpretability only)."""
    toks = f['tokens']
    if relation == 'LITERAL':
        objs = sorted(toks & _CONCRETE_OBJECTS)[:2]
        return [f'{o} in use' for o in objs] or ['physical activity close-up']
    if relation == 'SITUATIONAL':
        actors = sorted(toks & _SOCIAL_ACTORS)[:1]
        locs   = sorted(toks & _LOCATIONS)[:1]
        if actors and locs:
            return [f'{actors[0]} in {locs[0]}', 'social interaction scene']
        if actors:
            return [f'{actors[0]} interacting', 'social scene']
        return ['scene with people']
    if relation == 'METAPHORICAL':
        if f['isolation']:
            return ['solitary figure', 'enclosed or empty space', 'visual separation']
        if f['container_metaphor']:
            return ['enclosed environment', 'person separate from surroundings']
        return ['spatial metaphor imagery']
    if relation == 'EMOTIONAL':
        if f['release']:
            return ['emotional-release moment', 'intimate human connection']
        if f['second_person']:
            return ['human connection', 'shared recognition']
        return ['human emotional moment']
    return []


# -- Public API ---------------------------------------------------------------

def visual_profile(text: str, speech_confidence: float = 0.9) -> dict:
    """
    Compute a semantic-to-visual profile for a semantic beat.
    No LLM calls. No reference dependency. Deterministic.
    """
    if not text.strip() or speech_confidence < 0.40:
        return dict(
            relation_type='UNCERTAIN', visualizability=0.12,
            emotional_externalization=0.05, face_preservation_value=0.40,
            visual_concepts=[], confidence=speech_confidence,
            evidence=['insufficient speech confidence or empty text'],
        )
    f = _features(text)
    relation, ev = _classify_relation(f)
    return dict(
        relation_type=relation,
        visualizability=_visualizability(relation, f),
        emotional_externalization=_emotional_externalization(relation, f),
        face_preservation_value=_face_preservation_v2(relation, f),
        visual_concepts=_visual_concepts(relation, f),
        confidence=speech_confidence,
        evidence=ev,
    )


# -- Planner state ------------------------------------------------------------

@dataclass
class _PlannerState:
    current: str = 'unknown'
    consecutive_broll: int = 0
    last_change: float = 0.0
    prev_concepts: str = ''


# -- V2 scoring formulas ------------------------------------------------------

def _broll_score_v2(
    profile: dict, novelty: float, staleness: float,
    music: float, consecutive_broll: int, uncertainty: float,
) -> tuple:
    """
    V2 B-roll score formula (all weights documented):
      + 0.35 * visualizability            how imageable the content is
      + 0.12 * novelty                    new visual concept introduced
      + 0.15 * staleness                  long time since last cut
      + 0.10 * emotional_externalization  imagery can carry this emotionally
      + 0.05 * music_support              verified music event at boundary
      - 0.25 * face_preservation_value    contextual value of keeping face (V2: not blunt)
      - 0.15 * uncertainty                low speech confidence -> don't cut speculatively
    """
    viz  = profile['visualizability']
    ext  = profile['emotional_externalization']
    face = profile['face_preservation_value']
    comps = dict(visualizability=viz, novelty=novelty, staleness=staleness,
                 music=music, emotional_externalization=ext,
                 face_preservation=face, uncertainty=uncertainty)
    score = (0.35 * viz + 0.12 * novelty + 0.15 * staleness
             + 0.10 * ext + 0.05 * music
             - 0.25 * face - 0.15 * uncertainty)
    return score, comps


def _stay_score_v2(profile: dict, uncertainty: float, consecutive_broll: int) -> tuple:
    """
    V2 stay-on-primary score:
      0.30 baseline
      + 0.35 * face_preservation_value
      + 0.20 * uncertainty
      + speaker_absence_pull (grows with consecutive B-roll decisions; cap 0.25)
    """
    face    = profile['face_preservation_value']
    absence = min(0.25, consecutive_broll * 0.07)
    score   = 0.30 + 0.35 * face + 0.20 * uncertainty + absence
    return score, dict(face_preservation=face, uncertainty=uncertainty, speaker_absence=absence)


def _return_to_primary_score(profile: dict, consecutive_broll: int) -> float:
    """
    Explicit return-to-primary pull score [0, 1].

    Formula:
      explanatory_pull  = 0.40 * (1 - emotional_externalization)
      concept_type_pull = 0.20 if ABSTRACT_NONVISUAL/UNCERTAIN else 0.08
      overstay_pull     = 0.30 * clip((n - 1) / 3, 0, 1)
      face_pull         = 0.25 * face_preservation_value
    """
    if consecutive_broll < 1:
        return 0.0
    ext  = profile['emotional_externalization']
    face = profile['face_preservation_value']
    rel  = profile['relation_type']
    explanatory = 0.40 * (1.0 - ext)
    type_pull   = 0.20 if rel in ('ABSTRACT_NONVISUAL', 'UNCERTAIN') else 0.08
    overstay    = 0.30 * unit((consecutive_broll - 1) / 3.0)
    face_pull   = 0.25 * face
    return unit(explanatory + type_pull + overstay + face_pull)


# -- V2 Planner ---------------------------------------------------------------

class CreativePlannerV2:
    """
    Evaluation-only planner. Returns same CreativeDecision schema as V1.
    V2-specific fields stored in score_components for full traceability.
    Production subtitle/rendering behavior is completely unchanged.
    """

    def plan(self, context: CreativeContext) -> list:
        if not math.isfinite(context.duration) or context.duration <= 0:
            raise ValueError('Invalid duration')

        primary = any(s['kind'] == 'face'   for s in context.available_shots)
        scenic  = any(s['kind'] == 'scenic' for s in context.available_shots)

        # Boundary grid: same logic as V1
        boundaries = (
            [0.] +
            sorted(set(b['end'] for b in context.semantic_beats
                       if 0 < b['end'] < context.duration)) +
            [context.duration]
        )
        if not context.semantic_beats:
            boundaries = [0.]
            t = 3.0
            while t < context.duration - 0.75:
                eligible = [m for m in context.music_timeline
                            if m['confidence'] >= 0.7 and abs(m['time'] - t) < 0.3]
                candidate = (max(eligible, key=lambda m: m['strength'])['time']
                             if eligible else t)
                boundaries.append(candidate)
                t = candidate + 3.0
            boundaries.append(context.duration)

        state = _PlannerState(
            current='primary' if primary else 'scenic' if scenic else 'unknown',
        )
        decisions = []

        for seg_start, seg_end in zip(boundaries, boundaries[1:]):
            beats = [b for b in context.semantic_beats
                     if b['start'] < seg_end and b['end'] > seg_start]
            text        = ' '.join(b['text'] for b in beats)
            importance  = max((b['importance'] for b in beats), default=0.0)
            speech_conf = (sum(b['confidence'] for b in beats) / len(beats)
                           if beats else 0.0)
            vision_conf = max((s['confidence'] for s in context.available_shots), default=0.0)
            confidence  = min(vision_conf, speech_conf) if beats else vision_conf * 0.75
            uncertainty = 1.0 - confidence

            # Prosody (unchanged from V1)
            acoustic = [p for p in context.prosody_timeline
                        if p['start'] < seg_end and p['end'] > seg_start]
            def mean(k):
                return (sum(p[k] * p['confidence'] for p in acoustic) / len(acoustic)
                        if acoustic else 0.0)
            energy, rise, rate = mean('relative_energy'), mean('energy_rise'), mean('relative_rate')

            # Verified music event at this boundary
            music = max(
                (m['confidence'] * m['strength'] for m in context.music_timeline
                 if m['confidence'] >= 0.7 and abs(m['time'] - seg_start) < 0.25),
                default=0.0,
            )

            # V2 semantic-to-visual profile
            profile = visual_profile(text, speech_conf)

            # Novelty: new visual concept vs previous segment
            concept_str = ','.join(profile['visual_concepts'])
            novelty = float(bool(concept_str) and concept_str != state.prev_concepts)

            # Staleness: time since last visual change
            staleness = unit((seg_start - state.last_change) / 6.0)

            # Score computation
            broll_s, broll_comps = _broll_score_v2(
                profile, novelty, staleness, music,
                state.consecutive_broll, uncertainty,
            )
            stay_s, stay_comps = _stay_score_v2(
                profile, uncertainty, state.consecutive_broll,
            )
            rtp_s = _return_to_primary_score(profile, state.consecutive_broll)

            # -- Action selection ---------------------------------------------
            action = 'HOLD_SHOT'
            if confidence >= 0.5 and (beats or not context.semantic_beats):
                if primary:
                    if state.current == 'broll':
                        if rtp_s > 0.55 or stay_s > broll_s:
                            action = 'RETURN_TO_PRIMARY'
                        else:
                            action = 'HOLD_SHOT'   # sustain B-roll
                    else:
                        min_gap = seg_start - state.last_change >= 2.5
                        if broll_s > stay_s and min_gap:
                            action = 'CUT_TO_BROLL'
                        else:
                            action = 'STAY_ON_PRIMARY'
                elif scenic:
                    scenic_s = 0.5 * staleness + 0.2 * music - 0.2 * uncertainty
                    if seg_start > 0 and scenic_s > 0.25:
                        action = 'CUT_TO_SCENIC'
                    else:
                        action = 'SLOW_HOLD'

            # -- State update -------------------------------------------------
            if action == 'CUT_TO_BROLL':
                state.current          = 'broll'
                state.consecutive_broll += 1
                state.last_change      = seg_start
            elif action == 'RETURN_TO_PRIMARY':
                state.current          = 'primary'
                state.consecutive_broll = 0
                state.last_change      = seg_start
            elif action == 'STAY_ON_PRIMARY':
                state.current          = 'primary'
                state.consecutive_broll = 0
            elif action == 'HOLD_SHOT' and state.current == 'broll':
                state.consecutive_broll += 1
            elif action in ('CUT_TO_SCENIC', 'SLOW_HOLD'):
                state.current          = 'scenic'
                state.consecutive_broll = 0
                if action == 'CUT_TO_SCENIC':
                    state.last_change = seg_start
            state.prev_concepts = concept_str

            # -- Typography ---------------------------------------------------
            if not beats:
                role = 'NO_TEXT'
            elif confidence >= 0.5 and profile['relation_type'] == 'METAPHORICAL' and importance >= 0.75:
                role = 'EDITORIAL_SERIF'
            elif confidence >= 0.5 and profile['relation_type'] == 'EMOTIONAL' and importance >= 0.75:
                role = 'EMPHASIS_WORD'
            else:
                role = 'CLEAN_CAPTION' if beats else 'NO_TEXT'

            # -- Motion (same formula as V1) ----------------------------------
            emphasis = (unit(importance * confidence * (0.5 + 0.3 * max(0, energy) + 0.2 * max(0, rise)))
                        if confidence >= 0.5 else 0.0)
            motion = dict(
                entrance_strength=(unit(0.2 * confidence + 0.3 * max(0, rise))
                                   if confidence >= 0.5 else 0.0),
                emphasis_strength=emphasis,
                pacing=unit(0.5 + 0.2 * rate),
                settle_strength=unit(0.2 * confidence + 0.2 * max(0, -rise)),
            )

            # -- B-roll intent ------------------------------------------------
            broll_obj = BrollIntent(
                should_use=action == 'CUT_TO_BROLL',
                concept=concept_str or None,
                confidence=confidence,
                reason=(
                    f'V2 {profile["relation_type"]}: viz={profile["visualizability"]:.2f}, '
                    f'ext={profile["emotional_externalization"]:.2f}, '
                    f'face={profile["face_preservation_value"]:.2f}'
                ),
            )

            # -- Human-readable reasons --------------------------------------
            reasons = [
                (f'Relation: {profile["relation_type"]}  '
                 f'viz={profile["visualizability"]:.2f}  '
                 f'ext={profile["emotional_externalization"]:.2f}  '
                 f'face={profile["face_preservation_value"]:.2f}'),
                (f'B-roll {broll_s:.3f} vs stay {stay_s:.3f}; '
                 f'rtp={rtp_s:.3f}; consecutive_broll={state.consecutive_broll}.'),
                '; '.join(profile['evidence']),
                'Music timing used.' if music else 'No reliable music event at this boundary.',
            ]

            scores = dict(cut_to_broll=broll_s, stay=stay_s, return_to_primary=rtp_s)
            # broll_comps already contains visualizability, face_preservation, etc.
            # Avoid collisions by building score_components without duplicating broll_comps keys.
            score_components = {
                'relation_type': profile['relation_type'],
                'visualizability': profile['visualizability'],
                'emotional_externalization': profile['emotional_externalization'],
                'face_preservation_value': profile['face_preservation_value'],
                'visual_concepts': profile['visual_concepts'],
                'profile_evidence': profile['evidence'],
                'novelty': novelty,
                'staleness': round(staleness, 3),
                'consecutive_broll_at_decision': state.consecutive_broll,
            }
            # Merge broll_comps; skip keys already present to avoid TypeError
            for k, v in broll_comps.items():
                if k not in score_components:
                    score_components[k] = v

            placement = ('preserve scenic focal point; require saliency check'
                         if scenic and not primary else 'avoid face; require text-safe region')
            transition = ('candidate hard cut'
                          if action.startswith(('CUT', 'RETURN')) else 'none')
            pacing = 'relaxed' if motion['pacing'] <= 0.5 else 'brisk'

            decisions.append(CreativeDecision(
                seg_start, seg_end, text, action, role, motion,
                placement, asdict(broll_obj), transition,
                emphasis, pacing, confidence, reasons, scores, score_components,
            ))

        validate_plan(decisions, context.duration)
        return decisions
