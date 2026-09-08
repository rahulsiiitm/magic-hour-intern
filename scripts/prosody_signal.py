"""Continuous acoustic evaluation. No renderer/profile dependency or label control."""
from dataclasses import asdict, dataclass
import time
import numpy as np
from scripts.audio_tone import contextual_speaking_rates, pitch_hz, robust_baseline


def bounded(value):
    return float(np.clip(value, -1, 1))


def normalized(value, baseline):
    return bounded((value-baseline['median'])/(3*baseline['scale']))


@dataclass(frozen=True)
class ProsodyProfile:
    relative_energy: float = 0.
    relative_pitch: float | None = None
    energy_rise: float = 0.
    pitch_rise: float = 0.
    pitch_slope: float | None = None
    pitch_variation: float | None = None
    speaking_rate: float = 0.
    relative_rate: float = 0.
    rate_change: float = 0.
    onset_strength: float = 0.
    pause_strength: float = 0.
    confidence: float = 0.
    pitch_confidence: float = 0.


@dataclass(frozen=True)
class CaptionMotionPreview:
    base: dict
    factors: dict
    pitch_contribution: dict
    hypothetical: dict
    semantic_hero: str | None


def motion_preview(signal, semantic_hero=None, *, include_pitch=True):
    """Multipliers only: inherited typography, identity and timing stay external."""
    g = float(np.clip((signal.confidence-.35)/.5, 0, 1))
    e, r, rise = signal.relative_energy, signal.relative_rate, signal.energy_rise
    has_hero = semantic_hero is not None
    factors = {
        'hero_scale': 1+g*.05*e if has_hero else 1.,
        'glow': 1+g*.10*bounded(.75*e+.25*rise) if has_hero else 1.,
        'entrance_duration': 1-g*.09*bounded(.65*r+.35*rise),
        'reveal_duration': 1-g*.08*r,
        'settle_fraction': 1+g*.08*bounded(-.6*rise+.4*signal.pause_strength),
    }
    p = signal.pitch_rise*signal.pitch_confidence if include_pitch else 0.
    pitch_contribution = {
        'hero_scale': g*.015*p if has_hero else 0.,
        'glow': g*.02*p if has_hero else 0.,
        'entrance_duration': 0., 'reveal_duration': 0.,
        'settle_fraction': -g*.015*p,
    }
    factors = {key:float(np.clip(value+pitch_contribution[key],
               {'hero_scale':.94,'glow':.90,'entrance_duration':.90,
                'reveal_duration':.92,'settle_fraction':.90}[key],
               {'hero_scale':1.06,'glow':1.10,'entrance_duration':1.10,
                'reveal_duration':1.08,'settle_fraction':1.10}[key]))
               for key,value in factors.items()}
    # All units are fractions of an inherited behavior, not speech timestamps.
    base = {key: 1. for key in factors}
    return asdict(CaptionMotionPreview(base, factors, pitch_contribution,
                                       dict(factors), semantic_hero))


def contour(values, times):
    """Median endpoint thirds and median pair slopes on <=12 temporal bins."""
    valid = np.isfinite(values)
    v, t = np.asarray(values)[valid], np.asarray(times)[valid]
    if len(v) < 5:
        return None
    bins = np.array_split(np.arange(len(v)), min(12, len(v)))
    medians = np.array([np.median(v[b]) for b in bins])
    centers = np.array([np.median(t[b]) for b in bins])
    slopes = [(medians[j]-medians[i])/(centers[j]-centers[i])
              for i in range(len(bins)) for j in range(i+1,len(bins))
              if centers[j]-centers[i] >= .04]
    third = max(1,len(v)//3)
    first, last = float(np.median(v[:third])), float(np.median(v[-third:]))
    return dict(begin=first, end=last, median=float(np.median(v)),
                mean=float(np.mean(v)), peak=float(np.max(v)),
                peak_time=float(t[np.argmax(v)]), rise=last-first,
                slope=float(np.median(slopes)) if slopes else 0.,
                variation=float(1.4826*np.median(abs(v-np.median(v)))))


def smooth(rows, key):
    """75% own value; 25% nearby evidence. Never bridge >=.5 s gaps."""
    result = []
    for i,row in enumerate(rows):
        neighbors = []
        for j in (i-1,i+1):
            if 0 <= j < len(rows):
                other = rows[j]
                gap = max(row['start'],other['start'])-min(row['end'],other['end'])
                distance = abs((row['start']+row['end']-other['start']-other['end'])/2)
                if gap < .5 and distance < 2:
                    neighbors.append((other[key],other['confidence']*(1-distance/2)))
        total = sum(w for _,w in neighbors)
        result.append(.75*row[key]+.25*sum(v*w for v,w in neighbors)/total
                      if total else row[key])
    return result


def analyze_prosody(audio, captions, words=None, sample_rate=16000, audio_offset=0.):
    audio = np.asarray(audio,dtype=float)
    if audio.ndim != 1 or not np.isfinite(audio).all() or sample_rate < 8000:
        raise ValueError('Finite mono audio at >=8000 Hz required')
    if any(not np.isfinite([c['start'],c['end']]).all() or c['end']<c['start']
           for c in captions):
        raise ValueError('Invalid caption bounds')
    if any(a['start']>b['start'] for a,b in zip(captions,captions[1:])):
        raise ValueError('Chronological captions required')
    clock = time.perf_counter
    started = clock()
    window, hop = round(.04*sample_rate), round(.02*sample_rate)
    starts = list(range(0,max(0,len(audio)-window+1),hop))
    times = np.array([s/sample_rate+.02+audio_offset for s in starts])
    rms = np.array([np.sqrt(np.mean(audio[s:s+window]**2)) for s in starts])
    db = 20*np.log10(np.maximum(rms,1e-8))
    energy_time = clock()-started
    started = clock()
    pitch = np.array([pitch_hz(audio[s:s+window],sample_rate) or np.nan for s in starts])
    pitch_time = clock()-started
    mask = np.zeros(len(times),bool)
    for c in captions:
        mask |= (times>=c['start']) & (times<c['end'])
    eb = robust_baseline(db[mask & (rms>1e-4)],3.)
    quiet = max(1e-4,10**(eb['median']/20)*.25)
    voiced = np.isfinite(pitch) & (rms>quiet)
    semitones = 12*np.log2(pitch)
    pb = robust_baseline(semitones[mask & voiced],1.8)
    started = clock()
    bounds = (audio_offset,audio_offset+len(audio)/sample_rate)
    contexts = contextual_speaking_rates(captions,words,bounds)
    rb = robust_baseline([r['rate'] for r in contexts if r['word_count']>=2],.75)
    rate_time = clock()-started
    started = clock()
    rows = []
    for i,(c,ctx) in enumerate(zip(captions,contexts)):
        start,end = float(c['start']),float(c['end'])
        duration = end-start
        selected = (times>=start)&(times<end)
        t,e,p = times[selected],db[selected],semitones[selected].copy()
        good = voiced[selected]
        p[~good] = np.nan
        # Large pitch jumps are ambiguous; attenuate confidence, never octave-correct.
        finite = p[np.isfinite(p)]
        jumps = float(np.mean(abs(np.diff(finite))>6)) if len(finite)>1 else 1.
        pc = contour(p,t)
        coverage = float(np.mean(good)) if len(t) else 0.
        reliable = pc is not None and coverage>=.2
        q = min(1.,coverage/.6)*(1-jumps) if reliable else 0.
        ec = contour(e,t)
        signal_energy = float(np.median(rms[selected])) if len(t) else 0.
        audio_coverage = max(0.,min(end,bounds[1])-max(start,bounds[0]))/max(duration,1e-9)
        confidence = (.85*min(1.,duration/.8)*min(1.,c.get('word_count',0)/3)
                      *ctx['coverage']*min(1.,ctx['word_count']/5)
                      *min(1.,signal_energy/max(quiet*2,1e-4))*(.7+.3*q))
        if duration<.3 or audio_coverage<.9 or signal_energy<=1e-4 or ec is None:
            confidence = 0.
        before = max(0.,start-(captions[i-1]['end'] if i else start))
        after = max(0.,(captions[i+1]['start'] if i+1<len(captions) else end)-end)
        rate_delta = ctx['rate']-contexts[i-1]['rate'] if i else 0.
        center_delta = (start+end-captions[i-1]['start']-captions[i-1]['end'])/2 if i else 0.
        energy_rise = bounded(ec['rise']/(3*eb['scale'])) if ec else 0.
        pitch_rise = bounded(pc['rise']/(3*pb['scale'])) if reliable else 0.
        previous = db[(times>=start-.2)&(times<start)]
        onset = bounded(max(0.,ec['begin']-float(np.median(previous)))/(3*eb['scale'])) if ec and len(previous) else 0.
        profile = ProsodyProfile(
            relative_energy=normalized(ec['median'],eb) if ec else 0.,
            relative_pitch=normalized(pc['median'],pb) if reliable else None,
            energy_rise=energy_rise,pitch_rise=pitch_rise,
            pitch_slope=pc['slope'] if reliable else None,
            pitch_variation=pc['variation'] if reliable else None,
            speaking_rate=ctx['rate'],relative_rate=normalized(ctx['rate'],rb),
            rate_change=bounded(rate_delta/(3*rb['scale'])),onset_strength=onset,
            pause_strength=after/(after+CONTEXT_PAUSE_SCALE),
            confidence=confidence,pitch_confidence=q)
        contributions = dict(energy=.22*profile.relative_energy,
                             rate=.14*profile.relative_rate,
                             energy_rise=.08*energy_rise,
                             pitch_rise=.04*q*pitch_rise,
                             onset=.02*onset)
        raw = float(np.clip(.5+sum(contributions.values()),0,1)) if confidence else .5
        rows.append(dict(start=start,end=end,transcript=c.get('text',''),
                         semantic_hero=c.get('hero_word'),**asdict(profile),
                         local_rate=c.get('word_count',0)/max(duration,1e-9),
                         contextual_rate=ctx['rate'],rate_acceleration=rate_delta/center_delta if center_delta>0 else 0.,
                         pause_before=before,pause_after=after,
                         pause_before_strength=before/(before+CONTEXT_PAUSE_SCALE),
                         energy_slope=ec['slope'] if ec else None,
                         energy_contour_dbfs=ec,pitch_contour_semitones=pc if reliable else None,
                         pitch_begin_hz=float(2**(pc['begin']/12)) if reliable else None,
                         pitch_end_hz=float(2**(pc['end']/12)) if reliable else None,
                         pitch_coverage=coverage,pitch_jump_fraction=jumps,
                         raw_prosody_intensity=raw,contributions=contributions,
                         frame_contour=[dict(time=float(ti),energy_dbfs=float(ei),
                                             pitch_hz=float(2**(pi/12)) if np.isfinite(pi) else None)
                                        for ti,ei,pi in zip(t,e,p)]))
    contour_time = clock()-started
    started = clock()
    for key in ('raw_prosody_intensity','relative_energy','relative_rate','energy_rise','pitch_rise'):
        for row,value in zip(rows,smooth(rows,key)):
            row['smoothed_prosody_intensity' if key=='raw_prosody_intensity' else 'smoothed_'+key] = float(value)
    smoothing_time = clock()-started
    started = clock()
    for row in rows:
        fields = {key:row[key] for key in ProsodyProfile.__dataclass_fields__}
        for key in ('relative_energy','relative_rate','energy_rise','pitch_rise'):
            fields[key] = row['smoothed_'+key]
        row['motion_preview_no_pitch'] = motion_preview(
            ProsodyProfile(**fields),row['semantic_hero'],include_pitch=False)
        row['motion_preview_with_pitch'] = motion_preview(
            ProsodyProfile(**fields),row['semantic_hero'],include_pitch=True)
        row['motion_preview'] = row['motion_preview_with_pitch']
    preview_time = clock()-started
    return dict(schema_version=3,segments=rows,baselines=dict(energy_dbfs=eb,pitch_semitones=pb,context_rate=rb),
                analysis_runtime_seconds=dict(energy_analysis=energy_time,pitch_extraction=pitch_time,
                                              speaking_rate_analysis=rate_time,contour_resolution=contour_time,
                                              smoothing=smoothing_time,preview_generation=preview_time),
                word_event_source='word-midpoints' if words else 'uniform-caption-approximation',
                preview_base='unit multipliers of inherited style; no absolute style is resolved')


CONTEXT_PAUSE_SCALE = 1.25  # Half of the contextual speech window, seconds.
