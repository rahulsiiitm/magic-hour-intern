"""V3 evaluation-only planner: sequence-aware editorial reasoning with short-term memory.

New capabilities vs V2:
  - EditorialMemory: tracks exact timestamps, durations, cut history, and rhythm
  - Continuous visual staleness: time on family + semantic change + repeated context - face value - visual interest
  - Narrative phase classification: SETUP, BUILD, EXAMPLE, REFLECTION, PAYOFF, TRANSITION, CONCLUSION, UNKNOWN
  - Emotional payoff reasoning: payoff_strength [0, 1] captures culmination & shared recognition
  - Sequence-level B-roll decisions: answers 'is this the right moment in sequence?'
  - Return-to-primary V3: prevents premature returns during active payoffs (<2.2s), returns when illustration complete
  - Cut budget & rhythm control: soft recent_cut_density modulation
  - Repetition avoidance: suppresses repeated identical cuts and heavy typography bursts
  - Motion-intensity continuity: smoothed sequence-adjusted motion arc

Constraints:
  - No LLM / VLM / neural model calls
  - No production-package imports (magic_hour_subtitles.*)
  - Preserves V2 semantic-to-visual reasoning intact
  - Deterministic
  - Never overwrites V1 or V2 outputs
"""
import math
import re
from dataclasses import asdict, dataclass, field
from typing import List, Optional

from scripts.creative_planner import (
    BrollIntent, CreativeContext, CreativeDecision, validate_plan, unit,
)
from scripts.creative_planner_v2 import (
    RELATION_TYPES,
    _classify_relation,
    _emotional_externalization,
    _face_preservation_v2,
    _features,
    _visual_concepts,
    _visualizability,
    visual_profile,
)

# ---------------------------------------------------------------------------
# Structural linguistic markers for narrative phase & payoff
# ---------------------------------------------------------------------------

_SETUP_MARKERS = frozenset(
    'know you know let lets have you ever ever wonder start beginning first'.split()
)

_EXAMPLE_MARKERS = frozenset(
    'like imagine say example instance suppose when meet someone case'.split()
)

_EXAMPLE_PHRASES = [
    re.compile(r'\blike (you can|when|if|someone|you)\b', re.I),
    re.compile(r'\bfor (example|instance)\b', re.I),
    re.compile(r'\bwhen someone\b', re.I),
    re.compile(r'\bmeet someone\b', re.I),
]

_BUILD_MARKERS = frozenset(
    'split second eyes moment same time try find trying looking'.split()
)

_BUILD_PHRASES = [
    re.compile(r'\bin that split second\b', re.I),
    re.compile(r'\bat the same time\b', re.I),
    re.compile(r'\beyes try to find\b', re.I),
    re.compile(r'\bexperience a moment\b', re.I),
    re.compile(r'\bto find that\b', re.I),
]

_TRANSITION_MARKERS = frozenset(
    'look bonds called thing means is when'.split()
)

_TRANSITION_PHRASES = [
    re.compile(r'\bthat one look\b', re.I),
    re.compile(r'\bthere\'?s a thing called\b', re.I),
    re.compile(r'\bit\'?s when you\b', re.I),
]

_PAYOFF_MARKERS = frozenset(
    'understood disappears vanish vanished lifts gone freed released '
    'bonds click connection together get each other recognized'.split()
)

_PAYOFF_PHRASES = [
    re.compile(r'\bfeel understood\b', re.I),
    re.compile(r'\bfear disappears\b', re.I),
    re.compile(r'\bbonds you\b', re.I),
    re.compile(r'\bfeel the click\b', re.I),
    re.compile(r'\bget each other\b', re.I),
]

_CONCLUSION_MARKERS = frozenset(
    'why that\'s why that is why reason in the end logic behind finally '
    'closest friendships hard to explain'.split()
)

_CONCLUSION_PHRASES = [
    re.compile(r'\bthat\'?s why\b', re.I),
    re.compile(r'\bin the end\b', re.I),
    re.compile(r'\bwithout any logic\b', re.I),
    re.compile(r'\bhard to explain\b', re.I),
]

_EXPLANATORY_PHRASES = [
    re.compile(r'\bthis happens because\b', re.I),
    re.compile(r'\bbecause somewhere deep down\b', re.I),
    re.compile(r'\bthere\'?s a thing called\b', re.I),
    re.compile(r'\bhas almost nothing to do with\b', re.I),
    re.compile(r'\bthat no one really sees\b', re.I),
]

NARRATIVE_PHASES = (
    'SETUP', 'BUILD', 'EXAMPLE', 'REFLECTION',
    'PAYOFF', 'TRANSITION', 'CONCLUSION', 'UNKNOWN'
)


# ---------------------------------------------------------------------------
# Narrative phase & payoff strength inference
# ---------------------------------------------------------------------------

def infer_narrative_phase(
    text: str,
    seg_start: float,
    duration: float,
    relation_type: str,
    prev_phase: str = 'UNKNOWN',
) -> tuple:
    """
    Infer local narrative phase from text structure and position.
    Deterministic, rule-based.
    Returns (phase_name, evidence_list).
    """
    ev = []
    lower = text.lower()
    toks = set(re.findall(r"[a-z']+", lower))

    # 1. CONCLUSION: closing discourse or wrap-up markers
    if any(p.search(lower) for p in _CONCLUSION_PHRASES) or (
        seg_start > duration * 0.82 and bool(toks & _CONCLUSION_MARKERS)
    ):
        ev.append('conclusion markers present -> CONCLUSION')
        return 'CONCLUSION', ev

    # 2. PAYOFF: emotional resolution or shared recognition
    if any(p.search(lower) for p in _PAYOFF_PHRASES) or (
        bool(toks & _PAYOFF_MARKERS) and relation_type in ('EMOTIONAL', 'SITUATIONAL')
    ):
        ev.append('resolution / shared-recognition markers -> PAYOFF')
        return 'PAYOFF', ev

    # 3. EXAMPLE: illustrative scenario / concrete case
    if any(p.search(lower) for p in _EXAMPLE_PHRASES) or (
        relation_type in ('SITUATIONAL', 'LITERAL')
    ) or (
        'like' in toks and (bool(toks & _EXAMPLE_MARKERS) or 'someone' in toks)
    ):
        ev.append('illustrative scenario connectives -> EXAMPLE')
        return 'EXAMPLE', ev

    # 4. REFLECTION: introspective, universal internal-state claim
    if relation_type == 'METAPHORICAL' or (
        relation_type == 'EMOTIONAL' and ('alone' in toks or 'fear' in toks or 'deep down' in lower)
    ):
        ev.append('introspective / metaphorical internal state -> REFLECTION')
        return 'REFLECTION', ev

    # 5. BUILD: tension escalation, moment-by-moment progression
    if any(p.search(lower) for p in _BUILD_PHRASES) or (
        bool(toks & _BUILD_MARKERS) and ('split' in toks or 'eyes' in toks or 'find' in toks)
    ):
        ev.append('narrative tension / moment progression -> BUILD')
        return 'BUILD', ev

    # 6. TRANSITION: pivot phrases between ideas
    if any(p.search(lower) for p in _TRANSITION_PHRASES):
        ev.append('pivot between concepts -> TRANSITION')
        return 'TRANSITION', ev

    # 7. SETUP: early premise establishment
    if seg_start < 5.5 and (bool(toks & _SETUP_MARKERS) or (prev_phase in ('UNKNOWN', 'SETUP') and relation_type in ('UNCERTAIN', 'ABSTRACT_NONVISUAL'))):
        ev.append('early sequence premise -> SETUP')
        return 'SETUP', ev

    ev.append('no specific narrative phase markers -> UNKNOWN')
    return 'UNKNOWN', ev


def compute_payoff_strength(
    text: str,
    profile: dict,
    prev_phase: str,
    importance: float,
) -> tuple:
    """
    Score [0, 1]: degree of emotional resolution, culmination, or shared recognition.
    Captures culmination moments (e.g. 'you feel understood', 'the fear disappears').
    Returns (score, evidence_list).
    """
    lower = text.lower()
    toks = set(re.findall(r"[a-z']+", lower))
    score = 0.0
    ev = []

    # State-change / release language
    if any(t in toks for t in ('disappears', 'disappear', 'vanish', 'vanishes', 'lifts', 'gone', 'freed', 'fades')):
        score += 0.35
        ev.append('state-change release (+0.35)')

    # Resolution & shared recognition
    if any(t in toks for t in ('understood', 'bonds', 'click', 'together', 'connection', 'recognize', 'closeness')):
        score += 0.35
        ev.append('resolution / recognition token (+0.35)')

    # Exact phrase matches
    if any(p.search(lower) for p in _PAYOFF_PHRASES):
        score += 0.20
        ev.append('payoff phrase match (+0.20)')

    # Preceding build or reflection context
    if prev_phase in ('REFLECTION', 'BUILD'):
        score += 0.15
        ev.append(f'preceding phase {prev_phase} build (+0.15)')

    # Importance scaling
    if importance >= 0.7:
        score += 0.15 * importance
        ev.append(f'high semantic importance {importance:.2f} (+{0.15*importance:.2f})')

    return unit(score), ev


# ---------------------------------------------------------------------------
# Continuous Visual Staleness Formula
# ---------------------------------------------------------------------------

def compute_visual_staleness(
    time_on_same_visual_family: float,
    semantic_change: float,
    repeated_visual_context: float,
    face_preservation_value: float,
    active_visual_interest: float,
    is_explanation: bool = False,
) -> tuple:
    """
    Continuous visual staleness:
      visual_staleness = (
          time_on_same_visual_family
          + semantic_change
          + repeated_visual_context
          - emotional_face_value
          - active_visual_interest
      )
    Talking head holds comfortably for 12-15s, especially during explanations.
    """
    # Time component: saturates over ~14.0s for talking head
    saturation_window = 18.0 if is_explanation else 14.0
    time_comp = unit(time_on_same_visual_family / saturation_window)

    # Semantic change component [0, 0.25]
    sem_comp = unit(0.20 * semantic_change)

    # Repeated visual context [0, 0.20]
    rep_comp = unit(repeated_visual_context)

    # Emotional face value discount (if face is high-value confession, not stale)
    face_discount = 0.30 * face_preservation_value

    # Active visual interest discount (motion / prosody energy)
    interest_discount = 0.20 * active_visual_interest

    raw_staleness = time_comp + sem_comp + rep_comp - face_discount - interest_discount
    score = unit(raw_staleness)

    comps = dict(
        time_on_same_visual_family=round(time_on_same_visual_family, 2),
        time_component=round(time_comp, 3),
        semantic_change_component=round(sem_comp, 3),
        repeated_context_component=round(rep_comp, 3),
        face_discount=round(face_discount, 3),
        interest_discount=round(interest_discount, 3),
        raw_staleness=round(raw_staleness, 3),
        visual_staleness=round(score, 3),
    )
    return score, comps


# ---------------------------------------------------------------------------
# Editorial Memory
# ---------------------------------------------------------------------------

@dataclass
class EditorialMemory:
    """Evaluation-only short-term editorial memory with exact timestamps."""
    previous_action: str = 'HOLD_SHOT'
    previous_shot_family: str = 'primary'
    last_cut_time: float = 0.0
    last_primary_time: float = 0.0
    family_start_time: float = 0.0
    recent_broll_duration: float = 0.0
    recent_primary_duration: float = 0.0
    recent_typography_emphasis: float = 0.0
    recent_motion_intensity: float = 0.0
    narrative_phase: str = 'UNKNOWN'
    previous_semantic_function: str = 'NONE'
    current_semantic_function: str = 'NONE'
    recent_cuts: List[float] = field(default_factory=list)
    recent_broll_concepts: List[str] = field(default_factory=list)

    def time_since_last_cut(self, current_time: float) -> float:
        return max(0.0, current_time - self.last_cut_time)

    def time_since_primary_visible(self, current_time: float) -> float:
        if self.previous_shot_family == 'primary':
            return 0.0
        return max(0.0, current_time - self.last_primary_time)

    def time_on_family(self, current_time: float) -> float:
        return max(0.0, current_time - self.family_start_time)

    def recent_cut_density(self, current_time: float, window: float = 9.0) -> float:
        """Cut density [0, 1] over a rolling window (3 cuts in 9s = 1.0)."""
        cuts_in_window = [t for t in self.recent_cuts if current_time - t <= window]
        return unit(len(cuts_in_window) / 3.0)

    def update_at_segment(
        self,
        action: str,
        shot_family: str,
        seg_start: float,
        seg_end: float,
        concept_str: str,
        typography_role: str,
        motion_intensity: float,
        phase: str,
        semantic_fn: str,
    ):
        """Update memory after an editorial decision."""
        duration = seg_end - seg_start
        is_cut = (shot_family != self.previous_shot_family and seg_start > 0) or action in ('CUT_TO_BROLL', 'CUT_TO_SCENIC', 'RETURN_TO_PRIMARY')

        if is_cut:
            self.recent_cuts.append(seg_start)
            self.last_cut_time = seg_start

        if shot_family != self.previous_shot_family:
            self.family_start_time = seg_start

        if shot_family == 'primary':
            self.recent_primary_duration += duration
            self.recent_broll_duration = 0.0
            self.last_primary_time = seg_end
        elif shot_family == 'broll':
            self.recent_broll_duration += duration
            self.recent_primary_duration = 0.0
        else:
            self.recent_primary_duration = 0.0
            self.recent_broll_duration = 0.0

        self.previous_action = action
        self.previous_shot_family = shot_family
        self.previous_semantic_function = self.current_semantic_function
        self.current_semantic_function = semantic_fn
        self.narrative_phase = phase

        if concept_str and concept_str not in self.recent_broll_concepts:
            self.recent_broll_concepts.append(concept_str)
            if len(self.recent_broll_concepts) > 4:
                self.recent_broll_concepts.pop(0)

        # Decay typography emphasis
        if typography_role in ('EMPHASIS_WORD', 'EDITORIAL_SERIF'):
            self.recent_typography_emphasis = 1.0
        else:
            self.recent_typography_emphasis = max(0.0, self.recent_typography_emphasis * 0.4)

        # Smooth motion intensity
        self.recent_motion_intensity = 0.65 * motion_intensity + 0.35 * self.recent_motion_intensity

    def to_dict(self, current_time: float = 0.0) -> dict:
        return dict(
            previous_action=self.previous_action,
            previous_shot_family=self.previous_shot_family,
            time_since_last_cut=round(self.time_since_last_cut(current_time), 2),
            time_since_primary_visible=round(self.time_since_primary_visible(current_time), 2),
            time_on_family=round(self.time_on_family(current_time), 2),
            recent_broll_duration=round(self.recent_broll_duration, 2),
            recent_primary_duration=round(self.recent_primary_duration, 2),
            recent_typography_emphasis=round(self.recent_typography_emphasis, 2),
            recent_motion_intensity=round(self.recent_motion_intensity, 2),
            narrative_phase=self.narrative_phase,
            previous_semantic_function=self.previous_semantic_function,
            current_semantic_function=self.current_semantic_function,
            recent_cuts_count=len(self.recent_cuts),
            recent_broll_concepts=list(self.recent_broll_concepts),
        )


# ---------------------------------------------------------------------------
# V3 Scoring Formulas
# ---------------------------------------------------------------------------

def _broll_score_v3(
    profile: dict,
    novelty: float,
    visual_staleness: float,
    music: float,
    uncertainty: float,
    payoff_strength: float,
    narrative_phase: str,
    cut_density: float,
    concept_repeated: bool,
    is_explanation: bool,
    memory: EditorialMemory,
    current_time: float,
) -> tuple:
    """
    Sequence-aware B-roll score formula:
      Base:
        + 0.32 * visualizability
        + 0.10 * novelty
        + 0.12 * visual_staleness          (continuous formula)
        + 0.10 * emotional_externalization
        + 0.12 * payoff_strength           (culmination / resolution)
        + 0.05 * music
        - 0.22 * face_preservation_value
        - 0.15 * uncertainty
      Sequence modifiers:
        + 0.12 if narrative_phase == 'EXAMPLE' and viz >= 0.60
        - 0.15 if is_explanation            (speaker explanation stays on speaker)
        - 0.15 if cut_density >= 0.70       (rhythm control)
        - 0.20 if concept_repeated          (repetition avoidance)
        - 0.30 if previous_shot == 'broll' and memory.recent_broll_duration < 2.0
    """
    viz  = profile['visualizability']
    ext  = profile['emotional_externalization']
    face = profile['face_preservation_value']

    base = (
        0.32 * viz
        + 0.10 * novelty
        + 0.12 * visual_staleness
        + 0.10 * ext
        + 0.12 * payoff_strength
        + 0.05 * music
        - 0.22 * face
        - 0.15 * uncertainty
    )

    mods = 0.0
    if narrative_phase == 'EXAMPLE' and (viz >= 0.60 or payoff_strength >= 0.50):
        mods += 0.12
    if is_explanation:
        mods -= 0.15
    if cut_density >= 0.70:
        mods -= 0.15
    if concept_repeated:
        mods -= 0.20
    if memory.previous_shot_family == 'broll' and memory.recent_broll_duration < 2.0:
        mods -= 0.30

    score = base + mods
    comps = dict(
        visualizability=viz,
        novelty=novelty,
        visual_staleness=visual_staleness,
        emotional_externalization=ext,
        payoff_strength=payoff_strength,
        music=music,
        face_preservation=face,
        uncertainty=uncertainty,
        narrative_phase=narrative_phase,
        cut_density=cut_density,
        concept_repeated=concept_repeated,
        is_explanation=is_explanation,
        base_score=round(base, 3),
        sequence_modifiers=round(mods, 3),
        final_broll_score=round(score, 3),
    )
    return score, comps


def _stay_score_v3(
    profile: dict,
    uncertainty: float,
    visual_staleness: float,
    narrative_phase: str,
    cut_density: float,
    is_explanation: bool,
    memory: EditorialMemory,
) -> tuple:
    """
    Sequence-aware stay-on-primary score formula:
      0.30 baseline
      + 0.35 * face_preservation_value
      + 0.20 * uncertainty
      + 0.15 if narrative_phase == 'SETUP'       (speaker continuity at start)
      + 0.20 if narrative_phase == 'CONCLUSION'  (wrap-up on speaker)
      + 0.15 if is_explanation                  (preserve speaker during key explanation)
      + 0.10 if cut_density >= 0.70              (rhythm restraint)
      - 0.08 * visual_staleness                  (gentle staleness reduction)
    """
    face = profile['face_preservation_value']
    phase_bonus = 0.0
    if narrative_phase == 'SETUP':
        phase_bonus += 0.15
    elif narrative_phase == 'CONCLUSION':
        phase_bonus += 0.20

    explanation_bonus = 0.15 if is_explanation else 0.0
    density_bonus = 0.10 if cut_density >= 0.70 else 0.0
    staleness_penalty = 0.08 * visual_staleness

    score = 0.30 + 0.35 * face + 0.20 * uncertainty + phase_bonus + explanation_bonus + density_bonus - staleness_penalty
    comps = dict(
        face_preservation=face,
        uncertainty=uncertainty,
        phase_bonus=phase_bonus,
        explanation_bonus=explanation_bonus,
        density_bonus=density_bonus,
        staleness_penalty=round(staleness_penalty, 3),
        final_stay_score=round(score, 3),
    )
    return score, comps


def _return_to_primary_score_v3(
    profile: dict,
    payoff_strength: float,
    narrative_phase: str,
    is_explanation: bool,
    memory: EditorialMemory,
    text: str,
    current_time: float,
) -> tuple:
    """
    Sequence-aware return-to-primary score formula [0, 1].
    'Illustration complete -> return to narrative anchor'.

    Signals:
      - Premature return inhibition: if recent_broll_duration < 2.2s AND active payoff,
        strongly inhibit return (-0.45) to sustain payoff!
      - Sentence continuation hold: if recent_broll_duration < 4.0s and text is a grammatical
        continuation ("to find that...", "and in that...", "without saying..."), inhibit return.
      - Overstay pull: after 3.0s, steadily escalates.
      - Explanatory pull: discourse / abstract concept / conclusion.
      - Speaker absence pull: speaker absent too long (>7s).
    """
    if memory.previous_shot_family != 'broll':
        return 0.0, dict(reason='not_in_broll')

    broll_dur = memory.recent_broll_duration
    ext       = profile['emotional_externalization']
    face      = profile['face_preservation_value']
    rel       = profile['relation_type']

    # 1. Premature return inhibition: hold B-roll through ongoing emotional payoff
    if broll_dur < 2.2 and payoff_strength >= 0.40:
        inhibition = -0.45
        return unit(inhibition), dict(
            broll_duration=round(broll_dur, 2),
            inhibition=inhibition,
            reason='payoff_active_sustain_broll',
        )

    # 2. Sentence continuation: don't return mid-scenario if broll duration < 4.0s
    lower = text.lower().strip()
    is_continuation = bool(re.match(r'^(to\b|without\b|with\b|trying\b)', lower))
    if broll_dur < 4.0 and is_continuation and not is_explanation:
        return 0.15, dict(broll_duration=round(broll_dur, 2), reason='scenario_continuation_hold')

    # 3. Minimum hold discipline
    if broll_dur < 1.5:
        return 0.10, dict(broll_duration=round(broll_dur, 2), reason='broll_under_minimum_duration')

    # Explanatory pull
    explanatory = 0.35 * (1.0 - ext)
    if rel in ('ABSTRACT_NONVISUAL', 'UNCERTAIN') or is_explanation:
        explanatory += 0.20

    # Narrative phase pull
    phase_pull = 0.0
    if narrative_phase == 'CONCLUSION':
        phase_pull = 0.35
    elif narrative_phase == 'TRANSITION':
        phase_pull = 0.25

    # Overstay pull: after 3.0s, steadily escalates
    overstay = 0.35 * unit((broll_dur - 2.5) / 3.0)

    # Speaker absence pull
    time_since_prim = memory.time_since_primary_visible(current_time)
    absence = 0.25 * unit(time_since_prim / 8.0)

    # Face pull
    face_pull = 0.20 * face

    total = unit(explanatory + phase_pull + overstay + absence + face_pull)
    comps = dict(
        broll_duration=round(broll_dur, 2),
        explanatory_pull=round(explanatory, 3),
        phase_pull=round(phase_pull, 3),
        overstay_pull=round(overstay, 3),
        absence_pull=round(absence, 3),
        face_pull=round(face_pull, 3),
        final_rtp_score=round(total, 3),
    )
    return total, comps


# ---------------------------------------------------------------------------
# CreativePlannerV3
# ---------------------------------------------------------------------------

class CreativePlannerV3:
    """
    Evaluation-only planner with sequence-aware editorial memory.
    Builds on V2 semantic-to-visual reasoning without modifying production code.
    """

    def plan(self, context: CreativeContext) -> list:
        if not math.isfinite(context.duration) or context.duration <= 0:
            raise ValueError('Invalid duration')

        primary = any(s['kind'] == 'face'   for s in context.available_shots)
        scenic  = any(s['kind'] == 'scenic' for s in context.available_shots)

        # Boundary grid: identical to V1 & V2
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

        memory = EditorialMemory(
            previous_shot_family='primary' if primary else 'scenic' if scenic else 'unknown',
            previous_action='HOLD_SHOT',
            family_start_time=0.0,
            last_cut_time=0.0,
            last_primary_time=0.0,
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

            # Prosody (identical to V1 & V2)
            acoustic = [p for p in context.prosody_timeline
                        if p['start'] < seg_end and p['end'] > seg_start]
            def mean(k):
                return (sum(p[k] * p['confidence'] for p in acoustic) / len(acoustic)
                        if acoustic else 0.0)
            energy, rise, rate = mean('relative_energy'), mean('energy_rise'), mean('relative_rate')

            # Verified music event
            music = max(
                (m['confidence'] * m['strength'] for m in context.music_timeline
                 if m['confidence'] >= 0.7 and abs(m['time'] - seg_start) < 0.25),
                default=0.0,
            )

            # V2 semantic profile (unchanged base reasoning)
            profile = visual_profile(text, speech_conf)
            rel_type = profile['relation_type']

            # Narrative phase
            phase, phase_ev = infer_narrative_phase(
                text, seg_start, context.duration, rel_type, memory.narrative_phase,
            )

            # Payoff strength
            payoff_s, payoff_ev = compute_payoff_strength(
                text, profile, memory.narrative_phase, importance,
            )

            # Explanatory detection
            is_explanation = any(p.search(text) for p in _EXPLANATORY_PHRASES)

            # Novelty & repetition
            concept_str = ','.join(profile['visual_concepts'])
            novelty = float(bool(concept_str) and concept_str not in memory.recent_broll_concepts)
            concept_repeated = bool(concept_str) and concept_str in memory.recent_broll_concepts

            # Cut density over rolling window
            cut_density = memory.recent_cut_density(seg_start, window=9.0)

            # Continuous visual staleness
            time_on_fam = memory.time_on_family(seg_start)
            rep_ctx = 0.15 if (memory.previous_shot_family == 'primary' and time_on_fam > 10.0 and novelty > 0) else 0.0
            if concept_repeated and memory.previous_shot_family == 'broll':
                rep_ctx = 0.25

            raw_motion = (unit(importance * confidence * (0.5 + 0.3 * max(0, energy) + 0.2 * max(0, rise)))
                          if confidence >= 0.5 else 0.0)
            staleness_s, staleness_comps = compute_visual_staleness(
                time_on_same_visual_family=time_on_fam,
                semantic_change=novelty,
                repeated_visual_context=rep_ctx,
                face_preservation_value=profile['face_preservation_value'],
                active_visual_interest=0.5 * raw_motion + 0.5 * max(0.0, energy),
                is_explanation=is_explanation,
            )

            # Scores computation
            broll_s, broll_comps = _broll_score_v3(
                profile=profile,
                novelty=novelty,
                visual_staleness=staleness_s,
                music=music,
                uncertainty=uncertainty,
                payoff_strength=payoff_s,
                narrative_phase=phase,
                cut_density=cut_density,
                concept_repeated=concept_repeated,
                is_explanation=is_explanation,
                memory=memory,
                current_time=seg_start,
            )
            stay_s, stay_comps = _stay_score_v3(
                profile=profile,
                uncertainty=uncertainty,
                visual_staleness=staleness_s,
                narrative_phase=phase,
                cut_density=cut_density,
                is_explanation=is_explanation,
                memory=memory,
            )
            rtp_s, rtp_comps = _return_to_primary_score_v3(
                profile=profile,
                payoff_strength=payoff_s,
                narrative_phase=phase,
                is_explanation=is_explanation,
                memory=memory,
                text=text,
                current_time=seg_start,
            )

            # -- Action selection ---------------------------------------------
            action = 'HOLD_SHOT'
            shot_family = memory.previous_shot_family

            if confidence >= 0.5 and (beats or not context.semantic_beats):
                if primary:
                    if memory.previous_shot_family == 'broll':
                        if rtp_s > 0.50 or (stay_s > broll_s and rtp_s > 0.30):
                            action = 'RETURN_TO_PRIMARY'
                            shot_family = 'primary'
                        else:
                            action = 'HOLD_SHOT'   # sustain B-roll
                            shot_family = 'broll'
                    else:  # currently on primary
                        # Min gap between cuts: allow cut if >=2.0s passed since last cut
                        time_since_cut = memory.time_since_last_cut(seg_start)
                        min_gap = (time_since_cut >= 2.0 or seg_start == 0.0)
                        if broll_s > stay_s and min_gap:
                            action = 'CUT_TO_BROLL'
                            shot_family = 'broll'
                        else:
                            action = 'STAY_ON_PRIMARY'
                            shot_family = 'primary'
                elif scenic:
                    # Scenic videos (e.g. Travel): preserve conservative slow holds
                    scenic_staleness = unit((seg_start - memory.last_cut_time) / 6.0)
                    scenic_s = 0.5 * scenic_staleness + 0.2 * music - 0.2 * uncertainty
                    if seg_start > 0 and scenic_s > 0.25:
                        action = 'CUT_TO_SCENIC'
                        shot_family = 'scenic'
                    else:
                        action = 'SLOW_HOLD'
                        shot_family = 'scenic'

            # -- Typography role with memory ----------------------------------
            if not beats:
                role = 'NO_TEXT'
            elif memory.recent_typography_emphasis >= 0.7:
                # Repetition avoidance: suppress repeated heavy typography bursts
                role = 'CLEAN_CAPTION'
            elif confidence >= 0.5 and (payoff_s >= 0.55 or (rel_type == 'EMOTIONAL' and importance >= 0.75)):
                role = 'EMPHASIS_WORD'
            elif confidence >= 0.5 and rel_type == 'METAPHORICAL' and importance >= 0.75:
                role = 'EDITORIAL_SERIF'
            else:
                role = 'CLEAN_CAPTION' if beats else 'NO_TEXT'

            # -- Motion continuity --------------------------------------------
            seq_adjusted_motion = 0.65 * raw_motion + 0.35 * memory.recent_motion_intensity
            motion = dict(
                entrance_strength=(unit(0.2 * confidence + 0.3 * max(0, rise))
                                   if confidence >= 0.5 else 0.0),
                emphasis_strength=seq_adjusted_motion,
                pacing=unit(0.5 + 0.2 * rate),
                settle_strength=unit(0.2 * confidence + 0.2 * max(0, -rise)),
                raw_motion_intent=round(raw_motion, 3),
                sequence_adjusted_motion=round(seq_adjusted_motion, 3),
            )

            # -- B-roll intent ------------------------------------------------
            broll_obj = BrollIntent(
                should_use=(action == 'CUT_TO_BROLL' or (action == 'HOLD_SHOT' and shot_family == 'broll')),
                concept=concept_str or None,
                confidence=confidence,
                reason=(
                    f'V3 {rel_type} (phase={phase}): viz={profile["visualizability"]:.2f}, '
                    f'staleness={staleness_s:.2f}, payoff={payoff_s:.2f}, cut_density={cut_density:.2f}'
                ),
            )

            # -- Traceable score components -----------------------------------
            time_since_cut = memory.time_since_last_cut(seg_start)
            reasons = [
                f'V3 Sequence: phase={phase}  rel={rel_type}  payoff={payoff_s:.2f}  staleness={staleness_s:.2f}',
                f'Scores: broll={broll_s:.3f}  stay={stay_s:.3f}  rtp={rtp_s:.3f}  cut_density={cut_density:.2f}',
                f'Memory: family={memory.previous_shot_family}  time_since_cut={time_since_cut:.1f}s  broll_dur={memory.recent_broll_duration:.1f}s',
                '; '.join(phase_ev + payoff_ev),
            ]

            scores_dict = dict(
                cut_to_broll=round(broll_s, 3),
                stay=round(stay_s, 3),
                return_to_primary=round(rtp_s, 3),
            )

            score_components = dict(
                relation_type=rel_type,
                narrative_phase=phase,
                payoff_strength=round(payoff_s, 3),
                visual_staleness=round(staleness_s, 3),
                visual_staleness_components=staleness_comps,
                cut_density=round(cut_density, 3),
                visualizability=round(profile['visualizability'], 3),
                emotional_externalization=round(profile['emotional_externalization'], 3),
                face_preservation_value=round(profile['face_preservation_value'], 3),
                visual_concepts=profile['visual_concepts'],
                broll_score_components=broll_comps,
                stay_score_components=stay_comps,
                rtp_score_components=rtp_comps,
                memory_snapshot=memory.to_dict(seg_start),
            )

            # Update memory state for next segment
            memory.update_at_segment(
                action=action,
                shot_family=shot_family,
                seg_start=seg_start,
                seg_end=seg_end,
                concept_str=concept_str,
                typography_role=role,
                motion_intensity=seq_adjusted_motion,
                phase=phase,
                semantic_fn=rel_type,
            )

            placement = ('preserve scenic focal point; require saliency check'
                         if scenic and not primary else 'avoid face; require text-safe region')
            transition = ('candidate hard cut'
                          if action.startswith(('CUT', 'RETURN')) else 'none')
            pacing = 'relaxed' if motion['pacing'] <= 0.5 else 'brisk'

            decisions.append(CreativeDecision(
                seg_start, seg_end, text, action, role, motion,
                placement, asdict(broll_obj), transition,
                seq_adjusted_motion, pacing, confidence, reasons, scores_dict, score_components,
            ))

        validate_plan(decisions, context.duration)
        return decisions
