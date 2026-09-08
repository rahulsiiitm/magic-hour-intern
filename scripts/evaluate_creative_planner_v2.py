"""V2 evaluator: runs V1 and V2 planners side-by-side; never overwrites V1 outputs.

Outputs (in --output-dir):
  planner_v1.json          V1 plan as JSON
  planner_v2.json          V2 plan as JSON
  planner_v1_vs_v2.csv     per-segment comparison: scores, relation type, changes
  planner_v2_vs_reference.md   V2 vs reference markdown
  planner_v2_vs_reference.html V2 vs reference HTML
  focus_report.md          detail on high-change regions and known disagreements
  planned_points_v2.jpg    contact sheet for V2 cut points
"""
import argparse
import csv
import html
import json
from dataclasses import asdict
from pathlib import Path
import time

from PIL import Image, ImageDraw, ImageOps

from scripts.creative_planner import CreativePlanner
from scripts.creative_planner_v2 import CreativePlannerV2, visual_profile
from scripts.evaluate_creative_planner import build_context, compare, family


# ---------------------------------------------------------------------------
# V2 variant of compare() that can accept decisions directly (no re-planning)
# ---------------------------------------------------------------------------

def compare_v2(decisions, report, context):
    """Same as evaluate_creative_planner.compare() but accepts pre-computed decisions."""
    return compare(decisions, report, context)


def _action_changes(d1, d2):
    """True when V1 and V2 chose different action families."""
    return family(d1.visual_action) != family(d2.visual_action)


def _format_md_row(c, v2_sc):
    """Format one comparison into markdown lines."""
    start   = c['start']
    end     = c['end']
    p_act   = c['planner']['visual_action']
    r_act   = c['reference']['editorial_action']
    ag      = c['agreement']
    fh      = c['failure_hypotheses']
    lines   = [
        f'\n## {start:.2f}\u2013{end:.2f}: {p_act} / reference {r_act}',
        c['transcript'],
        str(ag), str(fh),
        *c['planner']['reasons'],
    ]
    if v2_sc:
        lines.append(
            f'Relation: {v2_sc.get("relation_type","?")}  '
            f'viz={v2_sc.get("visualizability",0):.2f}  '
            f'ext={v2_sc.get("emotional_externalization",0):.2f}  '
            f'face={v2_sc.get("face_preservation_value",0):.2f}'
        )
    return lines


def evaluate_v2(source, out):
    t0      = time.perf_counter()
    source  = Path(source)
    out     = Path(out)
    out.mkdir(parents=True, exist_ok=True)

    report  = json.loads(source.read_text(encoding='utf-8'))
    context = build_context(report)

    # Run V1
    t_v1   = time.perf_counter()
    dec_v1 = CreativePlanner().plan(context)
    rt_v1  = time.perf_counter() - t_v1

    # Run V2
    t_v2   = time.perf_counter()
    dec_v2 = CreativePlannerV2().plan(context)
    rt_v2  = time.perf_counter() - t_v2

    # Compare both vs reference
    met_v1, cmp_v1 = compare(dec_v1, report, context)
    met_v2, cmp_v2 = compare(dec_v2, report, context)

    # ---- planner_v1.json --------------------------------------------------
    def plan_payload(decisions, planner_id, runtime):
        return dict(
            schema_version=1, planner=planner_id,
            context=context.to_dict(),
            decisions=[d.to_dict() for d in decisions],
            metrics={},
            runtime_seconds=dict(planner=runtime, total=time.perf_counter() - t0),
        )

    (out / 'planner_v1.json').write_text(
        json.dumps(plan_payload(dec_v1, 'CreativePlannerV1', rt_v1), indent=2, allow_nan=False),
        encoding='utf-8',
    )
    (out / 'planner_v2.json').write_text(
        json.dumps(plan_payload(dec_v2, 'CreativePlannerV2', rt_v2), indent=2, allow_nan=False),
        encoding='utf-8',
    )

    # ---- planner_v1_vs_v2.csv --------------------------------------------
    # Build a map: segment-start -> v2 decision (by start rounded)
    v2_by_start = {round(d.start, 4): d for d in dec_v2}
    v1_by_start = {round(d.start, 4): d for d in dec_v1}
    ref_by_range = report['segments']

    csv_rows = []
    for d2 in dec_v2:
        d1   = v1_by_start.get(round(d2.start, 4))
        sc2  = d2.score_components or {}
        sc1  = d1.score_components if d1 else {}
        # find reference action covering midpoint
        mid  = (d2.start + d2.end) / 2
        ref  = next((r for r in ref_by_range if r['start'] <= mid < r['end']), None)
        r_act = ref['editorial_action'] if ref else 'N/A'
        v1_act = d1.visual_action if d1 else 'N/A'
        v1_fam = family(v1_act)
        v2_fam = family(d2.visual_action)
        r_fam  = family(r_act)
        csv_rows.append(dict(
            seg_start=round(d2.start, 2),
            seg_end=round(d2.end, 2),
            transcript=d2.transcript[:80].replace('\n', ' '),
            v1_action=v1_act,
            v2_action=d2.visual_action,
            ref_action=r_act,
            v1_family_match=v1_fam == r_fam,
            v2_family_match=v2_fam == r_fam,
            changed=v1_act != d2.visual_action,
            v1_broll_score=round(sc1.get('cut_to_broll', sc1.get('visualizability', float('nan'))), 3) if sc1 else '',
            v2_broll_score=round(d2.scores.get('cut_to_broll', float('nan')), 3),
            v2_stay_score=round(d2.scores.get('stay', float('nan')), 3),
            v2_rtp_score=round(d2.scores.get('return_to_primary', float('nan')), 3),
            v2_relation_type=sc2.get('relation_type', ''),
            v2_visualizability=round(sc2.get('visualizability', 0), 3),
            v2_emotional_ext=round(sc2.get('emotional_externalization', 0), 3),
            v2_face_preservation=round(sc2.get('face_preservation_value', 0), 3),
            v2_visual_concepts=';'.join(sc2.get('visual_concepts', [])),
        ))

    fieldnames = list(csv_rows[0].keys()) if csv_rows else []
    with (out / 'planner_v1_vs_v2.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(csv_rows)

    # ---- planner_v2_vs_reference.md / .html ------------------------------
    md   = ['# V2 planner vs observed reference', json.dumps(met_v2, indent=2),
            'V2 comparison. V1 baseline and metric deltas are in the summary section below.',
            '\n## Metric delta (V2 - V1)',
            json.dumps({k: round(met_v2.get(k, 0) - met_v1.get(k, 0), 4)
                        for k in met_v1 if isinstance(met_v1[k], float)}, indent=2)]
    page = ['<!doctype html><meta charset="utf-8"><title>V2 Planner comparison</title>'
            '<style>body{font:16px system-ui;background:#191919;color:white}'
            'article{border-top:1px solid #888;padding:12px}'
            '.changed{background:#1a3a1a}.worse{background:#3a1a1a}'
            'img{max-width:300px}pre{white-space:pre-wrap}</style>']

    for c in cmp_v2:
        mid  = (c['start'] + c['end']) / 2
        d2   = min(dec_v2, key=lambda d: abs((d.start + d.end) / 2 - mid))
        sc2  = d2.score_components or {}
        summary = (f'{c["start"]:.2f}\u2013{c["end"]:.2f}: '
                   f'{c["planner"]["visual_action"]} / reference {c["reference"]["editorial_action"]}')
        md.extend(_format_md_row(c, sc2))
        frame = (source.parent / c['frame']).resolve().as_uri()
        page.append(
            f'<article><h3>{html.escape(summary)}</h3>'
            f'<img src="{frame}">'
            f'<pre>{html.escape(json.dumps(c, indent=2))}</pre></article>'
        )

    (out / 'planner_v2_vs_reference.md').write_text('\n\n'.join(md), encoding='utf-8')
    (out / 'planner_v2_vs_reference.html').write_text('\n'.join(page), encoding='utf-8')

    # ---- focus_report.md --------------------------------------------------
    focus_lines = [
        '# Focus report: V1 vs V2 decision changes',
        '',
        '## Changed decisions',
        '',
        '| start | end | V1 | V2 | ref | relation | viz | ext | face |',
        '|---|---|---|---|---|---|---|---|---|',
    ]
    for row in csv_rows:
        if row['changed']:
            focus_lines.append(
                f'| {row["seg_start"]} | {row["seg_end"]} | {row["v1_action"]} | '
                f'{row["v2_action"]} | {row["ref_action"]} | '
                f'{row["v2_relation_type"]} | {row["v2_visualizability"]} | '
                f'{row["v2_emotional_ext"]} | {row["v2_face_preservation"]} |'
            )

    # Diagnostic slice 41-52 s
    focus_lines += ['', '## Diagnostic slice 41.0 \u2013 52.0 s', '',
                    '| start | end | V1 | V2 | ref | relation | ext | face | v2_broll | v2_stay | rtp |',
                    '|---|---|---|---|---|---|---|---|---|---|---|']
    for row in csv_rows:
        if 41.0 <= row['seg_start'] < 52.0:
            focus_lines.append(
                f'| {row["seg_start"]} | {row["seg_end"]} | {row["v1_action"]} | '
                f'{row["v2_action"]} | {row["ref_action"]} | '
                f'{row["v2_relation_type"]} | {row["v2_emotional_ext"]} | '
                f'{row["v2_face_preservation"]} | {row["v2_broll_score"]} | '
                f'{row["v2_stay_score"]} | {row["v2_rtp_score"]} |'
            )

    # V1 vs V2 metric summary
    focus_lines += ['', '## Metric summary', '',
                    '| metric | V1 | V2 | delta |',
                    '|---|---|---|---|']
    for k in sorted(met_v1.keys()):
        if isinstance(met_v1.get(k), float):
            v1v = met_v1[k]
            v2v = met_v2.get(k, float('nan'))
            delta = v2v - v1v
            direction = '\u2191' if delta > 0.005 else '\u2193' if delta < -0.005 else '='
            focus_lines.append(
                f'| {k} | {v1v:.4f} | {v2v:.4f} | {direction}{abs(delta):.4f} |'
            )
    # Edit events
    ev1, ev2 = met_v1.get('edit_events', {}), met_v2.get('edit_events', {})
    for sub in ('precision', 'recall', 'matches'):
        v1v = ev1.get(sub)
        v2v = ev2.get(sub)
        if v1v is not None and v2v is not None:
            d = (v2v - v1v) if isinstance(v1v, (int, float)) else 0
            focus_lines.append(f'| edit_events.{sub} | {v1v} | {v2v} | {d:+.4f} |')

    (out / 'focus_report.md').write_text('\n'.join(focus_lines), encoding='utf-8')

    # ---- contact sheet for V2 cut points ---------------------------------
    selected = [d for d in dec_v2 if d.visual_action.startswith(('CUT', 'RETURN'))] or dec_v2[:6]
    cols  = 4
    rows_ = max(1, (len(selected) + cols - 1) // cols)
    sheet = Image.new('RGB', (cols * 280, rows_ * 280), '#202020')
    draw  = ImageDraw.Draw(sheet)
    for i, d in enumerate(selected):
        r = min(report['segments'], key=lambda r: abs((r['start'] + r['end']) / 2 - (d.start + d.end) / 2))
        with Image.open(source.parent / r['frame']) as img:
            tile = ImageOps.contain(img, (280, 230))
            sheet.paste(tile, (i % cols * 280, i // cols * 280))
        draw.text((i % cols * 280 + 4, i // cols * 280 + 235),
                  f'{d.start:.2f} {d.visual_action}', fill='white')
    sheet.save(out / 'planned_points_v2.jpg')

    runtime = time.perf_counter() - t0
    summary = dict(
        source=str(source), v1_metrics=met_v1, v2_metrics=met_v2,
        runtime=dict(v1=rt_v1, v2=rt_v2, total=runtime),
    )
    print(json.dumps(summary, indent=2, allow_nan=False))
    return summary


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('timeline', type=Path)
    p.add_argument('--output-dir', type=Path, required=True)
    a = p.parse_args()
    evaluate_v2(a.timeline, a.output_dir)
