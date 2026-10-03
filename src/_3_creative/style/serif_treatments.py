"""Deterministic transcript-derived headline/rail/support manual design grammar."""
from dataclasses import replace
from math import floor
from src.core.models import ResolvedCaptionLine, ResolvedWordStyle, ExpressionType, FontRole
from src._4_layout.layout import LayoutEngine
from src._4_layout.balanced_stack import balanced_rows
from ..typography.typography import FONT_REGISTRY, measure_word, shadow_padding
from ..typography.display_text import format_display_tokens
from ..semantics.phrase_prominence import resolve_phrase_prominence, clean_token, STOPWORDS
from ..planning.caption_analysis import V3_HERO_REJECT


def compile_serif_treatments(plans, template, style, layout, video, word_prominence=None):
    ranked = resolve_phrase_prominence(plans, category=None, word_prominence=word_prominence,
                                     primary_threshold=template.emphasis_threshold,
                                     keyword_threshold=float('inf'))
    selected = {}
    weak = STOPWORDS | V3_HERO_REJECT | {'new', 'brand', 'double', 'specific', 'same', 'both', 'everywhere', 'else'}
    eligible = sorted((i for i,p in enumerate(ranked) if p.primary_span and len(p.caption.words)>1
                       and any(clean_token(p.caption.words[k].text) not in weak for k in p.primary_span)),
                      key=lambda i: (-ranked[i].hero_score,i))
    for i in eligible:
        if len(selected)>=floor(len(plans)*template.emphasis_fraction):
            break
        if any(abs(i-j)<=1 or abs(ranked[i].caption.start-ranked[j].caption.start)
               <template.emphasis_gap_seconds for j in selected):
            continue
        # Keep real support. Copy is neither invented nor repeated; source indices
        # occupy separate visual roles and retain their original speech clocks.
        selected[i]=tuple(ranked[i].primary_span[:min(3,len(ranked[i].caption.words)-1)])
    support_path=str(FONT_REGISTRY[template.preset.primary_font].path)
    headline_path=str(FONT_REGISTRY[template.preset.hero_font].path)
    engine=LayoutEngine(video,style,layout,composition_policy=template.composition)
    result=[]
    for i,p in enumerate(ranked):
        headline=selected.get(i,())
        neutral=replace(p,primary_span=(),keyword_spans=(),keyword_indices=(),
                        v3_hero_index=None,hero_emphasis_index=None,confident_emphasis_index=None,
                        semantic_font_roles=(),expression_types=(ExpressionType.NONE,)*len(p.caption.words),
                        emphasis_intent=None,treatment_plan=None,resolved_lines=(),resolved_word_styles=())
        support_scale=max(.52,24/style.font_size)
        headline_scale=1.7
        tokens=format_display_tokens([w.text for w in p.caption.words],uppercase=True)
        headline_rows=()
        fit_fallback=False
        if headline:
            # Fit the sparse title first. A long name must not shrink quiet
            # support. Only measured one/two-row title wrapping is allowed.
            widths=[measure_word(style,tokens[k].text,FontRole.PRIMARY,
                                 headline_scale,headline_path).width for k in headline]
            spaces=[engine.space_width if j and tokens[k].space_before else 0. for j,k in enumerate(headline)]
            available=min(engine.area_width*.85,engine.constraints.safe_area.width-2*shadow_padding(style))
            rows=(tuple(range(len(headline))),) if sum(widths)+sum(spaces)<=available else balanced_rows(widths,spaces,max_rows=2)
            widest=max(sum(widths[j] for j in row)+sum(spaces[j] for j in row[1:]) for row in rows)
            headline_scale*=min(1.,available/max(1.,widest))
            if headline_scale<2.2*support_scale:
                headline=()
                fit_fallback=True
            else:
                headline_rows=tuple(tuple(headline[j] for j in row) for row in rows)
        support=tuple(k for k in range(len(p.caption.words)) if k not in headline)
        # Support uses the same registered measured runs as production Layout.
        widths=[measure_word(style,tokens[k].text,FontRole.PRIMARY,support_scale,support_path).width for k in support]
        spaces=[engine.space_width if j and tokens[k].space_before else 0. for j,k in enumerate(support)]
        support_width=min(engine.area_width*.7,video.width*.66)
        rows=(tuple(range(len(support))),) if sum(widths)+sum(spaces)<=support_width else balanced_rows(widths,spaces,max_rows=2)
        support_rows=tuple(tuple(support[j] for j in row) for row in rows)
        roles=tuple(ResolvedWordStyle(headline_path if k in headline else support_path,
                    headline_scale if k in headline else support_scale,style.font_color,True)
                    for k in range(len(p.caption.words)))
        lines=[]
        for j,row in enumerate(headline_rows):
            last=j==len(headline_rows)-1
            lines.append(ResolvedCaptionLine(row[0],row[-1]+1,headline_path,headline_path,
                         headline_scale,headline_scale,style.font_color,style.font_color,'center',
                         word_indices=row,gap_after_em=min(12.,video.height*.20/style.font_size) if last else 0.,
                         divider_after=last,divider_width_ratio=.94,reveal_at_block_start=True))
        lines.extend(ResolvedCaptionLine(row[0],row[-1]+1,support_path,support_path,
                     support_scale,support_scale,style.font_color,style.font_color,'center',word_indices=row)
                     for row in support_rows)
        resolved=replace(neutral,resolved_lines=tuple(lines),resolved_word_styles=roles)
        engine.measure_dynamic_caption(resolved)
        result.append(replace(resolved,design_intensity='HEADLINE' if headline else 'BASE',
                      design_composition='headline_rail_support' if headline else 'support_only',
                      prominence_reasons=(*p.prominence_reasons,'rail:resolved',
                                          *(('rail:fallback-headline-fit',) if fit_fallback else ()))))
    return result
