"""Validate every registered font and generate V3 previews plus a local HTML gallery."""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import html
import json
from pathlib import Path

from PIL import Image, ImageDraw
from magic_hour_subtitles._3_creative.planning.caption_analysis import analyze_captions
from magic_hour_subtitles._3_creative.planning.creative_planning.contracts import Treatment, VideoDirection
from magic_hour_subtitles._3_creative.planning.creative_planning.rendering import apply_treatments
from magic_hour_subtitles._3_creative.planning.creative_planning.runtime import fixed_placements
from magic_hour_subtitles._4_layout.layout import LayoutEngine, resolve_visual_config
from magic_hour_subtitles.core.models import Caption, Word, VideoInfo, StyleConfig, LayoutConfig
from magic_hour_subtitles._5_render.renderer import SubtitleRenderer
from magic_hour_subtitles._3_creative.typography.typography import FONT_REGISTRY, FONTS_DIR, load_font, measure_text
from magic_hour_subtitles.core.contracts import CaptionStyleMode


def validate_and_preview(key, output):
    from fontTools.ttLib import TTFont
    font = FONT_REGISTRY[key]
    row = dict(key=key, family=font.family, name=font.display_name,
               path=font.path.relative_to(FONTS_DIR).as_posix(),
               license=font.license, weight=font.weight, italic=font.italic,
               axes=font.variable_axes, tags=font.semantic_tags,
               recommended_roles=font.recommended_roles, cautions=font.cautions)
    try:
        row['sha256'] = hashlib.sha256(font.path.read_bytes()).hexdigest()
        license_text = (FONTS_DIR / font.license_file).read_text(encoding='utf-8').upper()
        expected = 'APACHE LICENSE' if font.license == 'Apache-2.0' else 'SIL OPEN FONT LICENSE'
        if expected not in license_text:
            raise ValueError('License text does not match registry')
        with TTFont(font.path) as parsed:
            cmap=parsed.getBestCmap() or {}
            row['glyph_count']=len(cmap)
            row['missing_ascii']=''.join(chr(c) for c in range(32,127) if c not in cmap)
            row['missing_extended_sample']=''.join(c for c in 'éñöç—“”日本語' if ord(c) not in cmap)
        video=VideoInfo(960,540,30,2)
        style, layout=resolve_visual_config(video,StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC),LayoutConfig(position='center'))
        plan=analyze_captions([Caption([Word(t,i*.3,(i+1)*.3) for i,t in enumerate('MAKE WORDS matter'.split())])])[0]
        places=fixed_placements([plan],video,style,layout)
        baseline=LayoutEngine(video,style,layout).build_dynamic_states([plan],places)
        direction=VideoDirection.parse(dict(fonts=[key],palette=['#FFFFFF','#F5CC6A'],mood='font validation'))
        line=dict(word_start=0,word_end=2,primary_font=key,keyword_font=key,
                  primary_scale=.75,keyword_scale=1.0,primary_color='#FFFFFF',keyword_color='#F5CC6A',alignment='center')
        treatment=Treatment.parse(dict(caption_id=0,emphasis=[2],lines=[line,dict(line,word_start=2,word_end=3)],
                  anchor='center',uppercase=False,animation='none',reason='font preview',evidence=[]),[plan],direction,set())
        states,_,validation=apply_treatments([plan],{0:treatment},baseline,places,video,style,layout)
        if validation['applied'] != [0]:
            raise ValueError(str(validation['rejected']))
        overlay=SubtitleRenderer(video,style).render(states[-1])
        bounds=overlay.getbbox()
        if bounds is None or not (0 < bounds[0] < bounds[2] < video.width and 0 < bounds[1] < bounds[3] < video.height):
            raise ValueError(f'Empty or clipped render: {bounds}')
        row['ink_bounds']=bounds
        canvas=Image.new('RGBA',(960,540),'#171D29');canvas.alpha_composite(overlay)
        draw=ImageDraw.Draw(canvas)
        label=load_font(str(FONT_REGISTRY['inter_medium'].path),18)
        draw.text((28,22),f'{font.family} / {font.display_name}',font=label,fill='#FFFFFF')
        draw.text((28,50),f'Weight {font.weight} | {font.category} | {font.license}',font=label,fill='#A9B6C9')
        specimen='Aa Bb Cc 0123456789 !? & % +'
        specimen=''.join(c for c in specimen if ord(c) in cmap)
        run=measure_text(str(font.path),28,specimen)
        run.draw(draw,((960-run.width)/2,425),fill='#BBC7DB')
        filename=key+'.png';canvas.convert('RGB').save(output/filename)
        row.update(status='passed',preview=filename)
    except (OSError,ValueError,KeyError,TypeError,RuntimeError) as exc:
        row.update(status='failed',error=str(exc))
    return row


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('outputs/font_library'))
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    rows=[validate_and_preview(key,args.output) for key in sorted(FONT_REGISTRY)]
    report=dict(font_count=len(rows),passed=sum(r['status']=='passed' for r in rows),
                failed=sum(r['status']=='failed' for r in rows),fonts=rows)
    (args.output/'validation.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    cards=[]
    for row in rows:
        label=html.escape(row['key'])
        picture=f'<img loading="lazy" src="{row["preview"]}" alt="{label}">' if 'preview' in row else html.escape(row['error'])
        cards.append(f'<article data-search="{html.escape((row["family"]+" "+row["key"]+" "+" ".join(row["tags"])).lower())}">{picture}<p>{label}</p><small>{html.escape(row["cautions"])}</small></article>')
    page='''<!doctype html><meta charset="utf-8"><title>Magic Hour font library</title>
<style>body{background:#10141d;color:#eaf0fa;font:16px system-ui;margin:32px}h1{margin-bottom:8px}input{padding:12px;width:360px;max-width:90%;margin:24px 0;background:#252d3b;color:white;border:1px solid #59667b;border-radius:6px}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(380px,1fr));gap:20px}article{background:#171d29;padding:12px;border-radius:8px;min-width:0}img{width:100%;height:auto}p{overflow-wrap:anywhere}small{color:#a9b6c9}a{color:#f5cc6a}</style>
<h1>Magic Hour font library</h1>'''+f'<p>{report["passed"]}/{len(rows)} faces validated and rendered through Creative Planning V2 and the existing V3 renderer. Variable faces use default axes.</p><a href="validation.json">Validation report</a><br><input aria-label="Filter fonts" placeholder="Filter family, key or personality" oninput="document.querySelectorAll(\'article\').forEach(a=>a.hidden=!a.dataset.search.includes(this.value.toLowerCase()))"><main>'+''.join(cards)+'</main>'
    (args.output/'index.html').write_text(page,encoding='utf-8')
    # Paginated contact sheets keep every face inspectable without a huge bitmap.
    passed=[r for r in rows if 'preview' in r]
    for start in range(0,len(passed),16):
        sheet=Image.new('RGB',(1280,720),'#10141D')
        for index,row in enumerate(passed[start:start+16]):
            with Image.open(args.output/row['preview']) as image:
                sheet.paste(image.resize((320,180)),((index%4)*320,(index//4)*180))
        sheet.save(args.output/f'contact-{start//16+1:02}.jpg',quality=92)
    print(json.dumps({k:v for k,v in report.items() if k!='fonts'}))
    if report['failed']:
        raise SystemExit(1)


if __name__=='__main__':
    main()
