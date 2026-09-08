"""V3 evaluator: runs V2 and V3 planners side-by-side; never overwrites V1 or V2 outputs.

Outputs (in --output-dir):
  planner_v2.json              V2 plan as JSON
  planner_v3.json              V3 plan as JSON
  planner_v2_vs_v3.csv         per-segment comparison with full sequence-memory features
  planner_v3_vs_reference.md   V3 vs reference markdown
  planner_v3_vs_reference.html V3 vs reference HTML
  sequence_memory_diagnostics.json  full memory timeline diagnostics
  focus_report.md              detail on high-change regions and known disagreements
  planned_points_v3.jpg        contact sheet for V3 cut points
"""
import argparse
import csv
import html
import json
from dataclasses import asdict
from pathlib import Path
import time

from PIL import Image, ImageDraw, ImageOps

from scripts.creative_planner_v2 import CreativePlannerV2
from scripts.creative_planner_v3 import CreativePlannerV3
from scripts.evaluate_creative_planner import build_context, compare, family


def _format_md_row(c, v3_sc):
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
    if v3_sc:
        lines.append(
            f'Phase: {v3_sc.get("narrative_phase","?")}  '
            f'Rel: {v3_sc.get("relation_type","?")}  '
            f'payoff={v3_sc.get("payoff_strength",0):.2f}  '
            f'staleness={v3_sc.get("visual_staleness",0):.2f}  '
            f'cut_density={v3_sc.get("cut_density",0):.2f}'
        )
    return lines


def evaluate_v3(source, out):
    t0      = time.perf_counter()
    source  = Path(source)
    out     = Path(out)
    out.mkdir(parents=True, exist_ok=True)

    report  = json.loads(source.read_text(encoding='utf-8'))
    context = build_context(report)

    # Run V2
    t_v2   = time.perf_counter()
    dec_v2 = CreativePlannerV2().plan(context)
    rt_v2  = time.perf_counter() - t_v2

    # Run V3
    t_v3   = time.perf_counter()
    dec_v3 = CreativePlannerV3().plan(context)
    rt_v3  = time.perf_counter() - t_v3

    # Compare both vs reference
    met_v2, cmp_v2 = compare(dec_v2, report, context)
    met_v3, cmp_v3 = compare(dec_v3, report, context)

    # ---- planner_v2.json & planner_v3.json --------------------------------
    def plan_payload(decisions, planner_id, runtime):
        return dict(
            schema_version=1, planner=planner_id,
            context=context.to_dict(),
            decisions=[d.to_dict() for d in decisions],
            metrics={},
            runtime_seconds=dict(planner=runtime, total=time.perf_counter() - t0),
        )

    (out / 'planner_v2.json').write_text(
        json.dumps(plan_payload(dec_v2, 'CreativePlannerV2', rt_v2), indent=2, allow_nan=False),
        encoding='utf-8',
    )
    (out / 'planner_v3.json').write_text(
        json.dumps(plan_payload(dec_v3, 'CreativePlannerV3', rt_v3), indent=2, allow_nan=False),
        encoding='utf-8',
    )

    # ---- planner_v2_vs_v3.csv & sequence_memory_diagnostics.json ----------
    v2_by_start = {round(d.start, 4): d for d in dec_v2}
    ref_by_range = report['segments']

    csv_rows = []
    diag_timeline = []

    for d3 in dec_v3:
        d2   = v2_by_start.get(round(d3.start, 4))
        sc3  = d3.score_components or {}
        sc2  = d2.score_components if d2 else {}
        mem  = sc3.get('memory_snapshot', {})

        mid  = (d3.start + d3.end) / 2
        ref  = next((r for r in ref_by_range if r['start'] <= mid < r['end']), None)
        r_act = ref['editorial_action'] if ref else 'N/A'
        v2_act = d2.visual_action if d2 else 'N/A'
        v2_fam = family(v2_act)
        v3_fam = family(d3.visual_action)
        r_fam  = family(r_act)

        # Reason for change if any
        v3_change_reason = ''
        if v2_act != d3.visual_action:
            v3_change_reason = (
                f"phase={sc3.get('narrative_phase')} "
                f"payoff={sc3.get('payoff_strength')} "
                f"staleness={sc3.get('visual_staleness')} "
                f"cut_density={sc3.get('cut_density')} "
                f"broll_s={d3.scores.get('cut_to_broll')} "
                f"stay_s={d3.scores.get('stay')} "
                f"rtp_s={d3.scores.get('return_to_primary')}"
            )

        csv_rows.append(dict(
            seg_start=round(d3.start, 2),
            seg_end=round(d3.end, 2),
            transcript=d3.transcript[:80].replace('\n', ' '),
            v2_action=v2_act,
            v3_action=d3.visual_action,
            ref_action=r_act,
            v2_family_match=v2_fam == r_fam,
            v3_family_match=v3_fam == r_fam,
            changed=v2_act != d3.visual_action,
            semantic_relation=sc3.get('relation_type', ''),
            visualizability=round(sc3.get('visualizability', 0), 3),
            emotional_externalization=round(sc3.get('emotional_externalization', 0), 3),
            face_preservation=round(sc3.get('face_preservation_value', 0), 3),
            visual_staleness=round(sc3.get('visual_staleness', 0), 3),
            recent_cut_density=round(sc3.get('cut_density', 0), 3),
            time_since_primary=round(mem.get('time_since_primary_visible', 0), 2),
            time_since_cut=round(mem.get('time_since_last_cut', 0), 2),
            narrative_phase=sc3.get('narrative_phase', ''),
            payoff_strength=round(sc3.get('payoff_strength', 0), 3),
            v2_broll_score=round(d2.scores.get('cut_to_broll', float('nan')), 3) if d2 else '',
            v3_broll_score=round(d3.scores.get('cut_to_broll', float('nan')), 3),
            v3_stay_score=round(d3.scores.get('stay', float('nan')), 3),
            v3_rtp_score=round(d3.scores.get('return_to_primary', float('nan')), 3),
            v3_reason_for_change=v3_change_reason,
        ))

        diag_timeline.append(dict(
            start=round(d3.start, 2),
            end=round(d3.end, 2),
            transcript=d3.transcript,
            v2_action=v2_act,
            v3_action=d3.visual_action,
            ref_action=r_act,
            scores=d3.scores,
            score_components=sc3,
            reasons=d3.reasons,
        ))

    fieldnames = list(csv_rows[0].keys()) if csv_rows else []
    with (out / 'planner_v2_vs_v3.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(csv_rows)

    (out / 'sequence_memory_diagnostics.json').write_text(
        json.dumps(dict(source=str(source), timeline=diag_timeline), indent=2),
        encoding='utf-8',
    )

    # ---- planner_v3_vs_reference.md / .html ------------------------------
    md = [
        '# V3 planner vs observed reference',
        json.dumps(met_v3, indent=2),
        'V3 sequence-aware evaluation. Baseline comparisons below.',
        '\n## Metric delta (V3 - V2)',
        json.dumps({k: round(met_v3.get(k, 0) - met_v2.get(k, 0), 4)
                    for k in met_v2 if isinstance(met_v2[k], float)}, indent=2),
    ]
    page = [
        '<!doctype html><meta charset="utf-8"><title>V3 Planner comparison</title>',
        '<style>body{font:16px system-ui;background:#191919;color:white}',
        'article{border-top:1px solid #888;padding:12px}',
        '.changed{background:#1a3a1a}.worse{background:#3a1a1a}',
        'img{max-width:300px}pre{white-space:pre-wrap}</style>',
    ]

    for c in cmp_v3:
        mid  = (c['start'] + c['end']) / 2
        d3   = min(dec_v3, key=lambda d: abs((d.start + d.end) / 2 - mid))
        sc3  = d3.score_components or {}
        summary = (f'{c["start"]:.2f}\u2013{c["end"]:.2f}: '
                   f'{c["planner"]["visual_action"]} / reference {c["reference"]["editorial_action"]}')
        md.extend(_format_md_row(c, sc3))
        frame = (source.parent / c['frame']).resolve().as_uri() if 'frame' in c else ''
        page.append(
            f'<article><h3>{html.escape(summary)}</h3>'
            f'<img src="{frame}">'
            f'<pre>{html.escape(json.dumps(c, indent=2))}</pre></article>'
        )

    (out / 'planner_v3_vs_reference.md').write_text('\n\n'.join(md), encoding='utf-8')
    (out / 'planner_v3_vs_reference.html').write_text('\n'.join(page), encoding='utf-8')

    # ---- focus_report.md --------------------------------------------------
    focus_lines = [
        '# Focus report: V2 vs V3 decision changes',
        '',
        '## Changed decisions',
        '',
        '| start | end | V2 | V3 | ref | relation | phase | payoff | staleness | reason |',
        '|---|---|---|---|---|---|---|---|---|---|',
    ]
    for row in csv_rows:
        if row['changed']:
            focus_lines.append(
                f'| {row["seg_start"]} | {row["seg_end"]} | {row["v2_action"]} | '
                f'{row["v3_action"]} | {row["ref_action"]} | '
                f'{row["semantic_relation"]} | {row["narrative_phase"]} | '
                f'{row["payoff_strength"]} | {row["visual_staleness"]} | {row["v3_reason_for_change"]} |'
            )

    # Diagnostic slices
    slices = [
        ("Diagnostic slice 5.0 – 15.0 s (B-roll entry & return)", 5.0, 15.0),
        ("Diagnostic slice 20.0 – 31.0 s (Concrete scenario B-roll)", 20.0, 31.0),
        ("Diagnostic slice 41.0 – 53.0 s (Metaphor, shared reaction & payoff)", 41.0, 53.0),
    ]
    for slice_name, s_start, s_end in slices:
        focus_lines.extend([
            '',
            f'## {slice_name}',
            '',
            '| start | end | V2 | V3 | ref | phase | payoff | staleness | v3_broll | v3_stay | rtp |',
            '|---|---|---|---|---|---|---|---|---|---|---|',
        ])
        for row in csv_rows:
            if s_start <= row['seg_start'] < s_end:
                focus_lines.append(
                    f'| {row["seg_start"]} | {row["seg_end"]} | {row["v2_action"]} | '
                    f'{row["v3_action"]} | {row["ref_action"]} | {row["narrative_phase"]} | '
                    f'{row["payoff_strength"]} | {row["visual_staleness"]} | '
                    f'{row["v3_broll_score"]} | {row["v3_stay_score"]} | {row["v3_rtp_score"]} |'
                )

    focus_lines.extend([
        '',
        '## Metric summary',
        '',
        '| metric | V2 | V3 | delta |',
        '|---|---|---|---|',
    ])
    for k in sorted(met_v2.keys()):
        if isinstance(met_v2[k], float):
            d = met_v3[k] - met_v2[k]
            focus_lines.append(f'| {k} | {met_v2[k]:.4f} | {met_v3[k]:.4f} | {d:+.4f} |')
        elif isinstance(met_v2[k], dict):
            for sub_k in sorted(met_v2[k].keys()):
                v_old = met_v2[k][sub_k]
                v_new = met_v3[k][sub_k]
                if isinstance(v_old, (int, float)):
                    focus_lines.append(f'| {k}.{sub_k} | {v_old} | {v_new} | {v_new - v_old:+.4f} |')

    (out / 'focus_report.md').write_text('\n'.join(focus_lines), encoding='utf-8')

    # Contact sheet for V3 cut points
    contact_sheet_path = out / 'planned_points_v3.jpg'
    _make_contact_sheet(cmp_v3, source.parent, contact_sheet_path)

    result = dict(
        source=str(source),
        v2_metrics=met_v2,
        v3_metrics=met_v3,
        runtime=dict(v2=rt_v2, v3=rt_v3, total=time.perf_counter() - t0),
    )
    return result


def _make_contact_sheet(cmp_list, base_dir, out_path):
    """Draw a contact sheet of key cut decisions."""
    try:
        frames = []
        for c in cmp_list:
            if 'frame' in c:
                fp = base_dir / c['frame']
                if fp.exists():
                    img = Image.open(fp).convert('RGB')
                    img = ImageOps.fit(img, (160, 90))
                    draw = ImageDraw.Draw(img)
                    act = c['planner']['visual_action']
                    col = '#2ecc71' if 'BROLL' in act else '#3498db' if 'PRIMARY' in act else '#e67e22'
                    draw.rectangle([0, 0, 160, 16], fill=col)
                    draw.text((3, 2), f"{c['start']:.1f}s {act[:10]}", fill='white')
                    frames.append(img)
        if frames:
            cols = min(6, len(frames))
            rows = (len(frames) + cols - 1) // cols
            sheet = Image.new('RGB', (cols * 160, rows * 90), '#111111')
            for i, f in enumerate(frames):
                sheet.paste(f, ((i % cols) * 160, (i // cols) * 90))
            sheet.save(out_path, quality=85)
    except Exception as e:
        pass


def main():
    parser = argparse.ArgumentParser(description='Evaluate CreativePlannerV3')
    parser.add_argument('source', help='Path to timeline.json or report.json')
    parser.add_argument('--output-dir', required=True, help='Directory for outputs')
    args = parser.parse_args()

    res = evaluate_v3(args.source, args.output_dir)
    print(json.dumps(res, indent=2))


if __name__ == '__main__':
    main()
