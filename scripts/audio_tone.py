"""Evaluation-only relative prosody analysis; no production module imports it."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import time
import numpy as np

CONTEXT_SECONDS = 2.5


@dataclass(frozen=True)
class ToneProfile:
    arousal: float
    raw_arousal: float
    intensity: float
    local_speaking_rate: float
    contextual_speaking_rate: float
    pitch_mean: float | None
    pitch_variation: float | None
    energy: float
    label: str
    confidence: float  # Evidence support, not calibrated correctness.
    valence: None = None


@dataclass(frozen=True)
class BaseStylePreview:
    entrance_duration_ms: float = 200.0
    hero_scale: float = 1.0
    glow_strength: float = 1.0
    emphasis_strength: float = 1.0
    font_family: str = "preserve-base-style"
    placement_policy: str = "preserve-base-style"


@dataclass(frozen=True)
class ToneModulationPreview:
    base: dict
    proposed: dict
    result: dict
    applied: bool
    reason: str


def robust_baseline(values, floor):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return {"median": 0.0, "scale": float(floor), "count": 0}
    center = float(np.median(values))
    return {"median": center, "scale": max(float(floor), float(1.4826*np.median(abs(values-center)))), "count": int(len(values))}


def relative(value, baseline):
    return float(np.clip((value-baseline["median"])/baseline["scale"], -3, 3))


def pitch_hz(frame, sample_rate):
    """40 ms normalized autocorrelation; reject aperiodic/constant windows."""
    x = np.asarray(frame, dtype=float)
    x = x-x.mean()
    if np.sqrt(np.mean(x*x)) < 1e-4 or len(x) < sample_rate*.035:
        return None
    low, high = max(2, int(sample_rate/400)), min(len(x)//2, int(sample_rate/70))
    spectrum = np.fft.rfft(x, n=2**math.ceil(math.log2(2*len(x))))
    corr = np.fft.irfft(spectrum*spectrum.conj())[:high+1]
    power = np.concatenate(([0.0], np.cumsum(x*x)))
    lags = np.arange(low, high)
    scores = corr[lags]/np.maximum(np.sqrt(power[len(x)-lags]*(power[-1]-power[lags])), 1e-12)
    peaks = [i for i in range(1, len(scores)-1) if scores[i] > scores[i-1] and scores[i] >= scores[i+1]]
    if not peaks:
        return None
    best = max(scores[i] for i in peaks)
    if best < .70:
        return None
    chosen = next(i for i in peaks if scores[i] >= max(.70, best*.95))
    return float(sample_rate/lags[chosen])


def frame_features(audio, sample_rate):
    window, hop = round(.040*sample_rate), round(.020*sample_rate)
    rows = []
    for start in range(0, max(0, len(audio)-window+1), hop):
        x = audio[start:start+window].astype(float)
        rms = float(np.sqrt(np.mean(x*x)))
        rows.append((start/sample_rate+.020, rms, pitch_hz(x, sample_rate)))
    return rows


def _word_events(segments, words):
    if words:
        return np.array(sorted((float(w['start'])+float(w['end']))/2 for w in words if math.isfinite(w['start']) and math.isfinite(w['end'])))
    events = []
    for segment in segments:
        count = int(segment.get('word_count', 0))
        if count > 0 and segment['end'] > segment['start']:
            events.extend(np.linspace(segment['start'], segment['end'], count+2)[1:-1])
    return np.array(sorted(events), dtype=float)


def contextual_speaking_rates(segments, words=None, recording_bounds=None, window_seconds=CONTEXT_SECONDS):
    """Count word midpoints in a centered 2.5 s window, clipped at media edges."""
    events = _word_events(segments, words)
    if recording_bounds is None:
        start = min((float(s['start']) for s in segments), default=0.0)
        end = max((float(s['end']) for s in segments), default=start)
    else:
        start, end = map(float, recording_bounds)
    rows, half = [], window_seconds/2
    for segment in segments:
        center = (float(segment['start'])+float(segment['end']))/2
        left, right = max(start, center-half), min(end, center+half)
        span = max(0.0, right-left)
        count = int(np.count_nonzero((events >= left) & (events < right)))
        rows.append({'rate':count/span if span else 0.0, 'word_count':count, 'span':span, 'coverage':min(1.0, span/window_seconds)})
    return rows


def tone_label(arousal, intensity, supported=True):
    if not supported:
        return "NEUTRAL"
    if arousal >= .75 and intensity >= .75:
        return "INTENSE"
    if arousal >= .62:
        return "ENERGETIC"
    if arousal <= .38:
        return "CALM"
    return "NEUTRAL"


def smooth_arousal(rows, radius_seconds=2.0, neighbor_weight=.35):
    """Confidence-weighted neighbors, retaining 65% of each raw score."""
    output = []
    for index, row in enumerate(rows):
        center = (row['start']+row['end'])/2
        weighted = total = 0.0
        for other_index, other in enumerate(rows):
            if other_index == index:
                continue
            distance = abs((other['start']+other['end'])/2-center)
            if distance <= radius_seconds:
                weight = other['confidence']*(1-distance/radius_seconds)
                weighted += other['raw_arousal']*weight
                total += weight
        neighbor = weighted/total if total else row['raw_arousal']
        output.append(float(.65*row['raw_arousal']+.35*neighbor))
    return output


def stabilize_labels(rows, smoothed):
    """Small threshold hysteresis; uncertain rows reset to neutral."""
    labels, previous = [], 'NEUTRAL'
    for row, arousal in zip(rows, smoothed):
        supported = row['supported'] and row['confidence'] >= .35
        if not supported:
            label = 'NEUTRAL'
        elif previous in {'ENERGETIC','INTENSE'} and arousal >= .60:
            label = 'INTENSE' if arousal >= .75 and row['intensity'] >= .75 else 'ENERGETIC'
        elif previous == 'CALM' and arousal <= .40:
            label = 'CALM'
        elif arousal >= .64:
            label = 'INTENSE' if arousal >= .75 and row['intensity'] >= .75 else 'ENERGETIC'
        elif arousal <= .36:
            label = 'CALM'
        else:
            label = 'NEUTRAL'
        labels.append(label); previous = label
    return labels


def modulation_preview(label, confidence, base=None):
    """Bounded hypothetical style delta. It is never sent to a renderer."""
    base = base or BaseStylePreview()
    base_values = asdict(base)
    targets = {
        'CALM': {'entrance_duration_factor':1.12, 'hero_scale_factor':.97, 'glow_factor':.90, 'emphasis_factor':.95},
        'ENERGETIC': {'entrance_duration_factor':.92, 'hero_scale_factor':1.04, 'glow_factor':1.08, 'emphasis_factor':1.06},
        'INTENSE': {'entrance_duration_factor':.85, 'hero_scale_factor':1.07, 'glow_factor':1.15, 'emphasis_factor':1.12},
    }
    strength = float(np.clip((confidence-.35)/.45, 0, 1))
    if label not in targets or strength == 0:
        proposed = {'entrance_duration_factor':1.0, 'hero_scale_factor':1.0, 'glow_factor':1.0, 'emphasis_factor':1.0}
        return ToneModulationPreview(base_values, proposed, dict(base_values), False, 'neutral or confidence below 0.35')
    proposed = {key:1+(value-1)*strength for key, value in targets[label].items()}
    result = dict(base_values)
    result.update(
        entrance_duration_ms=float(np.clip(base.entrance_duration_ms*proposed['entrance_duration_factor'],170,230)),
        hero_scale=float(np.clip(base.hero_scale*proposed['hero_scale_factor'],.95,1.08)),
        glow_strength=float(np.clip(base.glow_strength*proposed['glow_factor'],.85,1.20)),
        emphasis_strength=float(np.clip(base.emphasis_strength*proposed['emphasis_factor'],.90,1.15)))
    return ToneModulationPreview(base_values, proposed, result, True, f'{label.lower()} bounded preview at {strength:.2f} evidence strength')


def _explanation(row):
    reasons = []
    if row['energy_z'] >= .5: reasons.append('louder than baseline')
    elif row['energy_z'] <= -.5: reasons.append('quieter than baseline')
    if row['contextual_rate_z'] >= .5: reasons.append('faster contextual delivery')
    elif row['contextual_rate_z'] <= -.5: reasons.append('slower contextual delivery')
    if row['pitch_z'] >= .5: reasons.append('higher pitch than baseline')
    if row['confidence'] < .35: reasons.append('uncertain; modulation gated')
    return '; '.join(reasons) or 'near recording baseline'


def analyze(audio, segments, sample_rate=16000, audio_offset=0.0, words=None, base_style=None):
    started = time.perf_counter()
    audio = np.asarray(audio, dtype=float)
    if audio.ndim != 1 or not np.isfinite(audio).all() or sample_rate < 8000:
        raise ValueError("Expected finite mono audio and sample rate >= 8000 Hz")
    for segment in segments:
        if not (math.isfinite(segment['start']) and math.isfinite(segment['end'])):
            raise ValueError("Nonfinite segment bounds")
        if segment['end'] < segment['start'] or segment.get('word_count', 0) < 0:
            raise ValueError("Invalid segment bounds or word count")
    frames = frame_features(audio, sample_rate)
    extracted = time.perf_counter()
    times = np.array([f[0]+audio_offset for f in frames])
    energies = np.array([f[1] for f in frames])
    pitch = np.array([f[2] if f[2] is not None else np.nan for f in frames])
    speech_mask = np.zeros(len(times), dtype=bool)
    for segment in segments:
        speech_mask |= (times >= segment['start']) & (times < segment['end'])
    active = energies[speech_mask & (energies > 1e-4)]
    baseline_db = robust_baseline(20*np.log10(active), 3.0)
    quiet_floor = max(1e-4, float(np.median(active))*.25) if len(active) else 1e-4
    contexts = contextual_speaking_rates(segments, words, (audio_offset,audio_offset+len(audio)/sample_rate))
    local_rates = [s.get('word_count',0)/max(s['end']-s['start'],1e-9) for s in segments]
    baseline_rate = robust_baseline([c['rate'] for c in contexts if c['word_count'] >= 2], .75)
    baseline_pitch = robust_baseline(np.log2(pitch[speech_mask & np.isfinite(pitch)]), .15)
    rows, previous_end = [], None
    for segment, local_rate, context in zip(segments, local_rates, contexts):
        start, end = float(segment['start']), float(segment['end']); duration = end-start
        left = max(0,min(len(audio),round((start-audio_offset)*sample_rate)))
        right = max(left,min(len(audio),round((end-audio_offset)*sample_rate)))
        x = audio[left:right]; mask = (times>=start)&(times<end); e,p = energies[mask],pitch[mask]
        valid_pitch = p[np.isfinite(p)&(e>quiet_floor)]
        waveform_coverage = len(x)/sample_rate/max(duration,1e-9)
        rms = float(np.sqrt(np.mean(x*x))) if len(x) else 0.0
        db = 20*math.log10(max(rms,1e-8)); pitch_coverage = len(valid_pitch)/max(len(e),1)
        pitch_ok = len(valid_pitch)>=5 and pitch_coverage>=.20
        pitch_mean = float(np.mean(valid_pitch)) if pitch_ok else None
        pitch_std = float(np.std(valid_pitch)) if pitch_ok else None
        pitch_variation = float(np.std(12*np.log2(valid_pitch))) if pitch_ok else None
        quiet=e<=quiet_floor; boundaries=np.diff(np.concatenate(([0],quiet.astype(int),[0])))
        lengths=np.flatnonzero(boundaries==-1)-np.flatnonzero(boundaries==1); pauses=lengths[lengths>=4]
        pause_seconds=float(pauses.sum()*.020)
        energy_z=relative(db,baseline_db); rate_z=relative(context['rate'],baseline_rate)
        pitch_z=relative(math.log2(pitch_mean),baseline_pitch) if pitch_ok else 0.0
        intensity=float(np.clip(.5+.18*energy_z,0,1))
        variants={'energy_only':float(np.clip(.5+.14*energy_z,0,1)), 'energy_context_rate':float(np.clip(.5+.14*energy_z+.10*rate_z,0,1)), 'energy_context_rate_pitch':float(np.clip(.5+.14*energy_z+.10*rate_z+.04*pitch_z,0,1))}
        raw_arousal=variants['energy_context_rate_pitch']
        supported=duration>=.30 and len(e)>=5 and rms>1e-4 and waveform_coverage>=.90 and segment.get('word_count',0)>0
        confidence=(.85*min(1.,duration/.8)*min(1.,segment.get('word_count',0)/3)*context['coverage']*min(1.,context['word_count']/5)*float(np.clip(rms/max(quiet_floor*2,1e-4),0,1))*(.70+.30*min(1.,pitch_coverage/.5))) if supported else 0.0
        warnings=[]
        if not supported:
            raw_arousal,intensity,confidence=.5,0.0 if rms<=1e-4 else intensity,0.0; warnings.append('insufficient speech support: label is abstention')
        if not pitch_ok: warnings.append('pitch unavailable or insufficient periodic frames')
        if context['coverage']<.75 or context['word_count']<3: warnings.append('limited contextual speaking-rate support')
        if waveform_coverage<.90: warnings.append('segment extends outside decoded audio')
        change=(20*math.log10(max(float(np.mean(e[-max(1,len(e)//3):])),1e-8))-20*math.log10(max(float(np.mean(e[:max(1,len(e)//3)])),1e-8))) if len(e) else 0.0
        rows.append({'start':start,'end':end,'duration':duration,'transcript':segment.get('text',''),'word_count':segment.get('word_count',0),'rms_energy':rms,'rms_dbfs':db,'peak_amplitude':float(np.max(abs(x))) if len(x) else 0.0,'peak_frame_rms':float(np.max(e)) if len(e) else 0.0,'normalized_energy':intensity,'energy_z':energy_z,'pitch_mean':pitch_mean,'pitch_std':pitch_std,'pitch_variation_semitones':pitch_variation,'pitch_coverage':pitch_coverage,'pitch_z':pitch_z,'local_speaking_rate':local_rate,'contextual_speaking_rate':context['rate'],'speaking_rate':context['rate'],'contextual_rate_z':rate_z,'context_word_count':context['word_count'],'context_span':context['span'],'context_coverage':context['coverage'],'word_density':local_rate,'pause_ratio':min(1.,pause_seconds/max(duration,1e-9)),'pause_seconds':pause_seconds,'pause_count':len(pauses),'pause_frequency':len(pauses)/max(duration,1e-9),'preceding_gap':max(0.,start-previous_end) if previous_end is not None else 0.,'intensity_change_db':change,'raw_arousal':raw_arousal,'intensity':intensity,'confidence':confidence,'supported':supported,'ablation_arousal':variants,'warnings':warnings})
        previous_end=end
    smoothed=smooth_arousal(rows); stable_labels=stabilize_labels(rows,smoothed)
    base=base_style or BaseStylePreview()
    for row,arousal,stable_label in zip(rows,smoothed,stable_labels):
        row['smoothed_arousal']=arousal; row['arousal']=arousal
        row['raw_label']=tone_label(row['raw_arousal'],row['intensity'],row['supported'])
        row['tone_label']=stable_label
        row['tone_profile']=asdict(ToneProfile(arousal,row['raw_arousal'],row['intensity'],row['local_speaking_rate'],row['contextual_speaking_rate'],row['pitch_mean'],row['pitch_variation_semitones'],row['rms_energy'],row['tone_label'],row['confidence']))
        row['heuristic_explanation']=_explanation(row)
        row['tone_modulation_preview']=asdict(modulation_preview(row['tone_label'],row['confidence'],base))
    finished=time.perf_counter()
    return {'baselines':{'energy_dbfs':baseline_db,'contextual_rate_wps':baseline_rate,'pitch_log2_hz':baseline_pitch,'quiet_floor_rms':quiet_floor},'analysis_runtime_seconds':{'feature_extraction':extracted-started,'normalization_and_tone_resolution':finished-extracted},'segments':rows}
