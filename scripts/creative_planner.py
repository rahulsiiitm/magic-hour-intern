"""Renderer-independent evaluation planner. No reference timeline dependency."""
from dataclasses import asdict, dataclass, field
import math
import re


def unit(value):
    return max(0.,min(1.,value))


@dataclass
class CreativeContext:
    duration: float
    category: str = 'unspecified'
    semantic_beats: list = field(default_factory=list)
    prosody_timeline: list = field(default_factory=list)
    music_timeline: list = field(default_factory=list)
    available_shots: list = field(default_factory=list)
    provenance: dict = field(default_factory=dict)

    def to_dict(self): return asdict(self)


@dataclass
class BrollIntent:
    should_use: bool
    concept: str | None
    confidence: float
    reason: str


@dataclass
class CreativeDecision:
    start: float
    end: float
    transcript: str
    visual_action: str
    typography_role: str
    motion_profile: dict
    placement_intent: str
    broll_intent: dict
    transition_intent: str
    emphasis_strength: float
    pacing_intent: str
    confidence: float
    reasons: list
    scores: dict
    score_components: dict

    def to_dict(self): return asdict(self)


def semantic_features(text):
    """Small general-purpose concept lexicon; not reference clip selection."""
    tokens=set(re.findall(r'[a-z]+',text.lower()))
    emotional=bool(tokens & {'fear','alone','lonely','love','understood','grief','miss','afraid'})
    question='?' in text
    concepts=[({'mountain','landscape','river','travel','road'},'traveler in a landscape'),
              ({'friends','friend','together','family'},'people sharing an activity'),
              ({'eyes','look','reaction','react','reacts'},'people exchanging a reaction'),
              ({'alone','lonely','isolation'},'person alone in a quiet environment'),
              ({'room','meeting','conversation'},'people in a shared indoor space'),
              ({'laptop','computer','typing'},'hands using a computer'),
              ({'celebrate','celebration','party'},'people celebrating together')]
    concept=next((description for cues,description in concepts if tokens & cues),None)
    return dict(function='reflection' if emotional else 'question' if question else 'explanation',
                importance=.8 if emotional or question else .5,
                visualizability=.8 if concept else .2,concept=concept,
                emotional_face_importance=.85 if emotional else .15)


def validate_plan(decisions,duration):
    if not math.isfinite(duration) or duration<=0: raise ValueError('Invalid duration')
    previous=0.
    for d in decisions:
        if not math.isfinite(d.start+d.end) or abs(d.start-previous)>1e-6 or d.end<=d.start or d.end>duration+1e-6:
            raise ValueError('Invalid or noncontiguous decision timeline')
        previous=d.end
    if abs(previous-duration)>1e-6: raise ValueError('Plan does not cover duration')


class CreativePlanner:
    def plan(self,context):
        if not math.isfinite(context.duration) or context.duration<=0: raise ValueError('Invalid duration')
        primary=any(s['kind']=='face' for s in context.available_shots)
        scenic=any(s['kind']=='scenic' for s in context.available_shots)
        # Independent proposal grid: semantic windows; or 3-second scenic holds.
        boundaries=[0.]+sorted(set(b['end'] for b in context.semantic_beats if 0<b['end']<context.duration))+[context.duration]
        if not context.semantic_beats:
            boundaries=[0.];t=3.
            while t<context.duration-.75:
                eligible=[m for m in context.music_timeline if m['confidence']>=.7 and abs(m['time']-t)<.3]
                candidate=max(eligible,key=lambda m:m['strength'])['time'] if eligible else t
                boundaries.append(candidate);t=candidate+3.
            boundaries.append(context.duration)
        decisions=[]; current='primary' if primary else 'scenic' if scenic else 'unknown'
        last_change=0.;previous_concept=None
        for start,end in zip(boundaries,boundaries[1:]):
            beats=[b for b in context.semantic_beats if b['start']<end and b['end']>start]
            text=' '.join(b['text'] for b in beats)
            sem=semantic_features(text)
            importance=max((b['importance'] for b in beats),default=0.)
            speech_conf=sum(b['confidence'] for b in beats)/len(beats) if beats else 0.
            vision_conf=max((s['confidence'] for s in context.available_shots),default=0.)
            confidence=min(vision_conf,speech_conf) if beats else vision_conf*.75
            acoustic=[p for p in context.prosody_timeline if p['start']<end and p['end']>start]
            def mean(key): return sum(p[key]*p['confidence'] for p in acoustic)/len(acoustic) if acoustic else 0.
            energy,rise,rate=mean('relative_energy'),mean('energy_rise'),mean('relative_rate')
            music=max((m['confidence']*m['strength'] for m in context.music_timeline
                       if m['confidence']>=.7 and abs(m['time']-start)<.25),default=0.)
            staleness=unit((start-last_change)/6)
            novelty=float(sem['concept'] is not None and sem['concept']!=previous_concept)
            face=sem['emotional_face_importance'] if primary else 0.
            c=dict(visualizability=sem['visualizability'] if text else 0.,novelty=novelty,
                   staleness=staleness,music_support=music,emotional_face=face,
                   uncertainty=1-confidence)
            scores=dict(cut_to_broll=.4*c['visualizability']+.2*novelty+.2*staleness+.1*music-.35*face-.25*c['uncertainty'],
                        stay=.3+.4*face+.2*c['uncertainty'],
                        scenic_change=.5*staleness+.2*music-.2*c['uncertainty'])
            action='HOLD_SHOT'
            if confidence>=.5:
                if primary and sem['concept'] and scores['cut_to_broll']>scores['stay'] and start-last_change>=3.:
                    action='CUT_TO_BROLL' if current!='broll' or novelty else 'HOLD_SHOT';current='broll'
                elif primary:
                    action='RETURN_TO_PRIMARY' if current=='broll' else 'STAY_ON_PRIMARY';current='primary'
                elif scenic and start>0 and scores['scenic_change']>.25:
                    action='CUT_TO_SCENIC';current='scenic'
                elif scenic: action='SLOW_HOLD'
            if action in {'CUT_TO_BROLL','CUT_TO_SCENIC','RETURN_TO_PRIMARY'}: last_change=start
            role='NO_TEXT' if not beats else 'CLEAN_CAPTION'
            if beats and confidence>=.5 and importance>=.75:
                role='EDITORIAL_SERIF' if sem['function']=='reflection' else 'DISPLAY_HERO'
            # Low-confidence evidence changes neither typography nor motion dramatically.
            emphasis=unit(importance*confidence*(.5+.3*max(0,energy)+.2*max(0,rise))) if confidence>=.5 else 0.
            motion=dict(entrance_strength=unit(.2*confidence+.3*max(0,rise)) if confidence>=.5 else 0.,
                        emphasis_strength=emphasis,pacing=unit(.5+.2*rate),
                        settle_strength=unit(.2*confidence+.2*max(0,-rise)))
            broll=BrollIntent(action=='CUT_TO_BROLL',sem['concept'],confidence,
                              'Concept may benefit from an illustrative visual; no asset is retrieved.')
            reasons=[f'Visual confidence={vision_conf:.2f}; semantic confidence={speech_conf:.2f}.',
                     f'B-roll score {scores["cut_to_broll"]:.3f} vs stay {scores["stay"]:.3f}; face relevance {face:.2f}.',
                     'No trusted dialogue: preserve visual space without invented text.' if not beats else f'{sem["function"]}; importance {importance:.2f}.',
                     'Music timing used.' if music else 'No reliable music event supports this boundary.']
            decisions.append(CreativeDecision(start,end,text,action,role,motion,
                'preserve scenic focal point; require saliency check' if scenic and not primary else 'avoid face; require text-safe region',
                asdict(broll),'candidate hard cut' if action.startswith(('CUT','RETURN')) else 'none',emphasis,
                'relaxed' if motion['pacing']<=.5 else 'brisk',confidence,reasons,scores,c))
            previous_concept=sem['concept']
        validate_plan(decisions,context.duration)
        return decisions
