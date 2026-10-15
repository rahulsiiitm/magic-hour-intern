"""Measure the lime keyword card against a frame-aligned competitor export.

Evaluation-only; production never imports it. Both videos must be renders of
the same source on the same clock (VEED's export of the Smriti clip is). One
set of person masks, the ones sealed in our creative plan, is used for both.

    python -m scripts.benchmark.evaluate_keyword_card \
        --source assets/inputs/smriti_mandhana_emotions_interview_clip.mp4 \
        --competitor "<VEED export>.mp4" --ours <render>.mp4 --plan <render>.creative-plan.json \
        --labels <competitor card words>.json --output benchmarks/generated/<date>/<label>

Metrics, per sampled frame (``--fps``):
- occlusion: share of keyword glyph area hidden by the person. Hidden glyphs
  cannot be seen in an export, so it is estimated identically for both: the
  card's visible glyph density (dark / (dark + lime) outside the person) times
  the person area inside the card. For ours the exact per-word and worst-letter
  shares recorded at planning time are reported too.
- onset lag: each card appearance minus the spoken onset of its word. Our card
  words come from the plan; competitor words come from ``--labels`` (a JSON
  list of {"time": appearance seconds, "word": "..."} read off the export).
- subtitle contrast: WCAG ratio between the white subtitle glyphs and a 1-3 px
  ring around them, in the lower frame outside the card.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from magic_hour_subtitles._3_creative.creative_plan_io import creative_plan_from_dict
from magic_hour_subtitles._3_creative.placement.occlusion_policy import TemporalMaskProvider
from magic_hour_subtitles._3_creative.style.readability import _relative_luma
from scripts.benchmark.utils import write_json


def lime_mask(rgb):
    r, g, b = (rgb[..., i].astype(int) for i in range(3))
    return (g > 195) & (r > 110) & (r < 225) & (b < 120) & (g - r > 30)


def card_box(lime, min_area=.01):
    if lime.mean() < min_area:
        return None
    rows = np.flatnonzero(lime.sum(axis=1) > 3)
    cols = np.flatnonzero(lime.sum(axis=0) > 3)
    return int(cols[0]), int(rows[0]), int(cols[-1]) + 1, int(rows[-1]) + 1


def luma(rgb):
    return np.dot(_relative_luma(rgb), (.2126, .7152, .0722))


def estimated_occlusion(rgb, person):
    """(card box, estimated hidden share of keyword glyph area) or None."""
    lime = lime_mask(rgb)
    box = card_box(lime)
    if box is None:
        return None
    x0, y0, x1, y1 = box
    region, lime, behind = rgb[y0:y1, x0:x1], lime[y0:y1, x0:x1], person[y0:y1, x0:x1]
    dark = luma(region) < .03
    visible_dark = int((dark & ~behind).sum())
    visible_lime = int((lime & ~behind).sum())
    if visible_dark + visible_lime == 0:
        return box, 1.
    hidden = visible_dark / (visible_dark + visible_lime) * int(behind.sum())
    return box, hidden / max(1., hidden + visible_dark)


def subtitle_contrast(rgb, source_rgb, box, top_ratio=.45):
    """WCAG contrast of white subtitle glyphs against their immediate ring."""
    height = rgb.shape[0]
    glyph = ((rgb.min(axis=2) > 200)
             & (luma(rgb) - luma(source_rgb) > .25))
    glyph[: round(height * top_ratio)] = False
    if box is not None:
        x0, y0, x1, y1 = box
        glyph[y0:y1, x0:x1] = False
    if glyph.sum() < 150:
        return None
    g8 = glyph.astype(np.uint8)
    ring = (cv2.dilate(g8, np.ones((7, 7), np.uint8)) > 0) & ~(cv2.dilate(g8, np.ones((3, 3), np.uint8)) > 0)
    text = float(np.median(luma(rgb[glyph])))
    background = float(np.median(luma(rgb[ring])))
    return (max(text, background) + .05) / (min(text, background) + .05)


class Frames:
    """Sequential RGB frame reader with time-based access."""

    def __init__(self, path):
        self.capture = cv2.VideoCapture(str(path))
        self.fps = self.capture.get(cv2.CAP_PROP_FPS)
        self.index, self.frame = -1, None

    def at(self, time):
        target = round(time * self.fps)
        while self.index < target:
            ok, frame = self.capture.read()
            if not ok:
                return None
            self.index, self.frame = self.index + 1, frame
        return cv2.cvtColor(self.frame, cv2.COLOR_BGR2RGB)


def segments(times, boxes, min_seconds=.2):
    """Card appearances: a box appears or its width changes by over 8%."""
    result, current = [], None
    for time, box in zip(times, boxes):
        changed = box is not None and (current is None or abs((box[2] - box[0]) - (current[1][2] - current[1][0]))
                                       > .08 * (current[1][2] - current[1][0]) or abs(box[0] - current[1][0]) > 40)
        if box is None:
            if current is not None:
                result.append((current[0], time))
            current = None
        elif changed:
            if current is not None:
                result.append((current[0], time))
            current = (time, box)
    if current is not None:
        result.append((current[0], times[-1]))
    return [s for s in result if s[1] - s[0] >= min_seconds]


def summarise(values):
    values = [v for v in values if v is not None]
    if not values:
        return {}
    return dict(frames=len(values), mean=round(float(np.mean(values)), 4),
                median=round(float(np.median(values)), 4), p90=round(float(np.percentile(values, 90)), 4))


def word_onsets(plan, start):
    words = []
    for caption in plan.captions:
        words.extend((w.strip(".,!?").lower(), s - start) for w, s in zip(caption.words, caption.word_starts))
    return words


def lag(onset, word, words, window=2.5):
    matches = [onset - t for w, t in words if w == word and abs(onset - t) <= window]
    return min(matches, key=abs) if matches else None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--competitor", type=Path, required=True)
    parser.add_argument("--ours", type=Path, required=True)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--labels", type=Path, help="Competitor card words with appearance times")
    parser.add_argument("--start", type=float, default=0., help="Source/competitor time of our first frame")
    parser.add_argument("--fps", type=float, default=10.)
    parser.add_argument("--sheet-times", type=float, nargs="*", default=(), help="Our clock")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)

    plan = creative_plan_from_dict(json.loads(args.plan.read_text(encoding="utf-8")))
    compositor = plan.execution_compositor
    analyses = compositor.get("frame_analyses") or []
    ours_video, comp_video, source_video = Frames(args.ours), Frames(args.competitor), Frames(args.source)
    duration = plan.execution_data["execution_video_info"].duration
    provider = TemporalMaskProvider(analyses, output_width=plan.execution_data["execution_video_info"].width,
        output_height=plan.execution_data["execution_video_info"].height, dilate=2, blur=5,
        mask_kind="person", min_confidence=.75)
    times = list(np.arange(0., duration - .05, 1 / args.fps))
    rows = []
    for time in times:
        ours, competitor, source = ours_video.at(time), comp_video.at(time + args.start), source_video.at(time + args.start)
        if ours is None or competitor is None or source is None:
            break
        mask = provider.mask_at(time)
        if mask is not None and mask.shape != ours.shape[:2]:
            mask = cv2.resize(mask, (ours.shape[1], ours.shape[0]))
        if competitor.shape != ours.shape:
            competitor = cv2.resize(competitor, (ours.shape[1], ours.shape[0]))
            source = cv2.resize(source, (ours.shape[1], ours.shape[0]))
        person = mask > 127 if mask is not None else None
        row = dict(time=round(time, 3))
        for name, frame in (("ours", ours), ("competitor", competitor)):
            occlusion = estimated_occlusion(frame, person) if person is not None else None
            box = card_box(lime_mask(frame))
            row[f"{name}_card"] = box
            row[f"{name}_occlusion"] = None if occlusion is None else round(occlusion[1], 4)
            row[f"{name}_contrast"] = subtitle_contrast(frame, source, box)
        rows.append(row)

    report = dict(source=str(args.source), competitor=str(args.competitor), ours=str(args.ours),
                  plan=str(args.plan), start=args.start, sample_fps=args.fps)
    for name in ("ours", "competitor"):
        contrast = [r[f"{name}_contrast"] for r in rows if r[f"{name}_contrast"] is not None]
        report[name] = dict(
            card_frames=sum(r[f"{name}_card"] is not None for r in rows),
            estimated_occlusion=summarise([r[f"{name}_occlusion"] for r in rows]),
            frames_over_15pct_occluded=sum((r[f"{name}_occlusion"] or 0) > .15 for r in rows),
            subtitle_contrast=summarise(contrast),
            subtitle_frames_below_3_to_1=sum(c < 3 for c in contrast),
            subtitle_frames_below_4_5_to_1=sum(c < 4.5 for c in contrast))
        found = segments([r["time"] for r in rows], [r[f"{name}_card"] for r in rows])
        report[name]["card_appearances"] = [round(s, 3) for s, _ in found]

    words = word_onsets(plan, 0.)
    records = plan.execution_safety.get("keyword_cards", [])
    shown = [c for c in records if c["mode"] != "SKIPPED"]
    ours_lags = []
    for card in shown:
        appearance = min((s for s in report["ours"]["card_appearances"] if abs(s - card["start"]) <= .5),
                         key=lambda s: abs(s - card["start"]), default=None)
        if appearance is not None:
            ours_lags.append(dict(word=card["text"], word_onset=card["word_onset"], appearance=appearance,
                                  lag=round(appearance - card["word_onset"], 3)))
    report["ours"]["onset_lags"] = ours_lags
    report["ours"]["plan_cards"] = dict(shown=len(shown), skipped=len(records) - len(shown),
        word_occluded_p90=summarise([c["word_occluded_p90"] for c in shown]),
        letter_occluded_p90=summarise([c["letter_occluded_p90"] for c in shown]),
        centered_word_occluded_p90=summarise([c["centered_word_occluded_p90"] for c in records]),
        centered_letter_occluded_p90=summarise([c["centered_letter_occluded_p90"] for c in records]))
    if args.labels:
        labels = json.loads(args.labels.read_text(encoding="utf-8"))
        competitor_lags = []
        for item in labels:
            appearance = item["time"] - args.start
            value = lag(appearance, item["word"].split()[0], words)
            competitor_lags.append(dict(word=item["word"], appearance=round(appearance, 3),
                                        lag=None if value is None else round(value, 3)))
        report["competitor"]["onset_lags"] = competitor_lags
    for name in ("ours", "competitor"):
        values = [abs(x["lag"]) for x in report[name].get("onset_lags", []) if x["lag"] is not None]
        report[name]["onset_lag_abs"] = summarise(values)
    write_json(args.output / "keyword_card_metrics.json", report)
    write_json(args.output / "keyword_card_frames.json", rows)

    for time in args.sheet_times:
        ours_frame = Frames(args.ours).at(time)
        comp_frame = Frames(args.competitor).at(time + args.start)
        if ours_frame is None or comp_frame is None:
            continue
        comp_frame = cv2.resize(comp_frame, (ours_frame.shape[1], ours_frame.shape[0]))
        panels = []
        for label, frame in (("VEED", comp_frame), ("Magic Hour lime_card", ours_frame)):
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR).copy()
            cv2.rectangle(frame, (0, 0), (frame.shape[1], 44), (0, 0, 0), -1)
            cv2.putText(frame, f"{label}  t={time + args.start:.2f}s", (12, 32), cv2.FONT_HERSHEY_SIMPLEX,
                        1., (255, 255, 255), 2, cv2.LINE_AA)
            panels.append(frame)
        cv2.imwrite(str(args.output / f"compare_{time + args.start:06.2f}.png"), cv2.hconcat(panels))
    print(json.dumps({k: report[k] for k in ("ours", "competitor")}, indent=1, default=str)[:4000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
