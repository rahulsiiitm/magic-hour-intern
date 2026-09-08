"""Evaluation-only creative timeline; observations never imply editor intent."""
from dataclasses import asdict, dataclass, field
import math


TEXT_ROLES = {'CLEAN_CAPTION','EDITORIAL_SERIF','HANDWRITTEN_ACCENT','DISPLAY_HERO',
              'LOCATION_TITLE','CINEMATIC_TITLE','MINIMAL_LABEL','EMPHASIS_WORD','UNKNOWN'}


@dataclass
class CreativeSegment:
    start: float
    end: float
    transcript: str = ''
    semantic_function: str = 'unclear'
    semantic_importance: float | None = None
    hero_phrase: str | None = None
    shot_type: str = 'unknown'
    visual_subject: str = 'unreviewed'
    visual_motion: float = 0.
    music_event: list = field(default_factory=list)
    prosody_event: list = field(default_factory=list)
    semantic_event: list = field(default_factory=list)
    text_present: bool | None = None
    typography_role: str = 'UNKNOWN'
    observed_text: str | None = None
    typography_details: dict = field(default_factory=dict)
    speech_status: str = 'ASR candidate, not human verified'
    voice_energy: float | None = None
    mixed_audio_energy: float | None = None
    framing: str = 'unknown'
    placement: str | None = None
    editorial_action: str = 'HOLD_SHOT'
    observation: str = ''
    creative_reason: str = 'Interpretation pending visual review.'
    confidence: float = .3
    evidence_source: str = 'automatic measurements'
    frame: str = ''

    def to_dict(self):
        if not math.isfinite(self.start+self.end) or self.start<0 or self.end<=self.start:
            raise ValueError('Invalid creative interval')
        if self.typography_role not in TEXT_ROLES:
            raise ValueError('Unknown typography role')
        return dict(asdict(self),duration=self.end-self.start)


def validate_timeline(segments, duration):
    previous=0.
    for segment in segments:
        segment.to_dict()
        if segment.start<previous-1e-6 or segment.end>duration+1e-6:
            raise ValueError('Overlapping, unordered or out-of-range segments')
        previous=segment.end


def associate(timestamp, events, tolerance=.18):
    return [dict(event,offset=round(event['time']-timestamp,4)) for event in events
            if abs(event['time']-timestamp)<=tolerance]


def shot_intervals(candidates, duration, minimum=.45):
    if duration<=0 or not math.isfinite(duration): raise ValueError('Invalid duration')
    starts=[0.]
    for t in sorted(set(candidates)):
        if not math.isfinite(t) or t<0 or t>duration: raise ValueError('Invalid boundary')
        if t-starts[-1]>=minimum and duration-t>=minimum: starts.append(t)
    return list(zip(starts,starts[1:]+[duration]))
