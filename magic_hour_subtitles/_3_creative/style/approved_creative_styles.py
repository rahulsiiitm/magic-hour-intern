"""Approved production font/effect/motion combinations. No renderer access in profiling."""
from dataclasses import dataclass, replace
from types import MappingProxyType

from ..._4_layout.caption_composition import CaptionComposition, CaptionCompositionPolicy
from ..semantics.creative_profile import (CreativeProfile, Mood, EffectIntent, MotionIntent, VisualDensity,
                               TypographyIntent, EmphasisDensity)
from magic_hour_subtitles.core.models import SemanticFontRole, StyleConfig
from magic_hour_subtitles.core.contracts import ContentCategory
from .renderer_style_defaults import resolve_style_fonts
from ..typography.typography import FontPair, resolve_font_pair


@dataclass(frozen=True)
class EffectProfile:
    id: EffectIntent
    hero_alpha: int
    blur: float
    shadow_alpha: int
    shadow_blur: float

    def __post_init__(self):
        if not isinstance(self.id,EffectIntent) or not 0<=self.hero_alpha<=85 or not .02<=self.blur<=.08:
            raise ValueError("Unapproved effect envelope")
        if not 0<=self.shadow_alpha<=110 or not 0<=self.shadow_blur<=2:
            raise ValueError("Unapproved shadow envelope")


EFFECTS=MappingProxyType({e.id:e for e in (
    EffectProfile(EffectIntent.NONE,0,.04,0,0),
    EffectProfile(EffectIntent.SOFT_WHITE,55,.055,25,.8),
    EffectProfile(EffectIntent.WARM_WHITE,48,.06,30,1),
    EffectProfile(EffectIntent.CRISP_WHITE,65,.03,85,1),
    EffectProfile(EffectIntent.SOFT_SHADOW,0,.04,100,1.2),
    EffectProfile(EffectIntent.SUBTLE_BLOOM,75,.07,50,1),
)})


@dataclass(frozen=True)
class FontPairingProfile:
    id: str
    pair: FontPair


def pairing(key,base,hero,scale=1.08):
    return FontPairingProfile(key,FontPair(key,key,base,hero,highlight_scale=scale))


FONT_PAIRINGS=MappingProxyType({p.id:p for p in (
    pairing("podcast_editorial","montserrat_bold","instrument_serif_italic",1.20),
    pairing("podcast_emotional","montserrat_bold","allura_regular",1.35),
    pairing("clean_information","inter_medium","inter_bold"),
    pairing("tech_geometric","space_grotesk_medium","poppins_extra_bold",1.25),
    pairing("tech_specification","inter_medium","rajdhani_bold",1.25),
    pairing("tech_promo","manrope_medium","manrope_extra_bold"),
    pairing("education_editorial","manrope_medium","instrument_serif_italic",1.20),
    pairing("social_playful","poppins_semibold","caveat_bold",1.25),
    pairing("impact","barlow_condensed_semibold","anton_regular",1.25),
    pairing("cinematic_serif","cormorant_garamond_semibold","cormorant_garamond_bold"),
    pairing("cinematic_editorial","inter_medium","playfair_display_bold",1.25),
)})


@dataclass(frozen=True)
class CreativeStyleProfile:
    id: str
    category: ContentCategory
    moods: frozenset[Mood]
    font_pairing: str
    effect: EffectIntent
    motion: MotionIntent
    typography: TypographyIntent
    composition: CaptionComposition
    accent_roles: tuple[SemanticFontRole,...]
    emphasis_density: EmphasisDensity = EmphasisDensity.LOW


_ALL_ACCENTS=tuple(r for r in SemanticFontRole if r is not SemanticFontRole.BASE)
_GROUPS={
    ContentCategory.PODCAST_INTERVIEW:("clean_information","podcast_editorial","podcast_emotional"),
    ContentCategory.TALKING_HEAD:("clean_information","podcast_editorial","podcast_emotional"),
    ContentCategory.EDUCATIONAL_TUTORIAL:("clean_information","education_editorial","tech_specification"),
    ContentCategory.PRODUCT_TECH:("tech_promo","tech_geometric","tech_specification"),
    ContentCategory.SOCIAL_ENTERTAINMENT:("clean_information","social_playful","impact"),
    ContentCategory.GAMING_STREAM:("tech_specification","impact","tech_geometric"),
    ContentCategory.SPORTS:("impact","tech_geometric","clean_information"),
    ContentCategory.CINEMATIC_STORY:("cinematic_serif","cinematic_editorial","podcast_editorial"),
    ContentCategory.OTHER:("clean_information","education_editorial","tech_promo"),
}


def _approved_styles():
    styles={}; defaults={}
    for category,pairs in _GROUPS.items():
        for index,pair in enumerate(pairs):
            moodsets=[{Mood.CALM},{Mood.SERIOUS,Mood.CONFIDENT},{Mood.PLAYFUL}]
            effect=EffectIntent.SOFT_SHADOW; motion=MotionIntent.MINIMAL; intent=TypographyIntent.CLEAN
            roles=_ALL_ACCENTS; composition=CaptionComposition.INLINE
            if pair=="podcast_emotional":
                moods={Mood.REFLECTIVE,Mood.VULNERABLE}; effect=EffectIntent.SOFT_WHITE
                motion=MotionIntent.CALM_EDITORIAL; intent=TypographyIntent.HUMAN
                roles=(SemanticFontRole.EMOTIONAL,)
                composition=CaptionComposition.TWO_LINE_BALANCED
            elif category is ContentCategory.PRODUCT_TECH:
                # Existing hero selection is unchanged. Generic/promotional
                # words need not receive a technical display-face treatment.
                roles=(SemanticFontRole.TECHNICAL, SemanticFontRole.NUMERIC, SemanticFontRole.IMPACT)
                moods=({Mood.CALM,Mood.CONFIDENT} if index==0 else {Mood.TECHNICAL} if index==1 else {Mood.SERIOUS})
                effect=EffectIntent.CRISP_WHITE; motion=MotionIntent.CONTROLLED_ENERGETIC; intent=TypographyIntent.TECHNICAL
            elif category is ContentCategory.CINEMATIC_STORY:
                moods=({Mood.DRAMATIC} if index==0 else {Mood.REFLECTIVE,Mood.VULNERABLE} if index==1 else {Mood.SERIOUS})
                effect=EffectIntent.WARM_WHITE; motion=MotionIntent.CALM_EDITORIAL; intent=TypographyIntent.EDITORIAL
            elif pair in {"social_playful","impact"}:
                moods={Mood.PLAYFUL} if pair=="social_playful" else {Mood.CONFIDENT,Mood.DRAMATIC}
                effect=EffectIntent.SUBTLE_BLOOM; motion=MotionIntent.CONTROLLED_ENERGETIC; intent=TypographyIntent.IMPACT
            else:
                moods=moodsets[index]
                if "editorial" in pair:
                    moods={Mood.REFLECTIVE,Mood.SERIOUS}; effect=EffectIntent.WARM_WHITE; intent=TypographyIntent.EDITORIAL
            key=f"{category.value}_{pair}"
            styles[key]=CreativeStyleProfile(key,category,frozenset(moods),pair,effect,motion,intent,composition,roles)
            if index==0: defaults[category]=key
    return MappingProxyType(styles),MappingProxyType(defaults)


STYLE_LIBRARY,CATEGORY_DEFAULTS=_approved_styles()


def select_creative_style(profile) -> CreativeStyleProfile | None:
    """Unknown/invalid intent returns the untouched V3 default; low confidence uses category default."""
    if not isinstance(profile,CreativeProfile): return None
    if profile.category is ContentCategory.OTHER and profile.confidence<.60: return None
    default=STYLE_LIBRARY[CATEGORY_DEFAULTS[profile.category]]
    if profile.confidence<.60: return default
    def score(style):
        return (4*(profile.mood in style.moods)+2*(profile.typography_intent is style.typography)
                +(profile.effect_intent is style.effect)+(profile.motion_intent is style.motion)
                +(profile.visual_density is VisualDensity.HIGH and style.motion is MotionIntent.MINIMAL)
                +.1*(style.id==default.id))
    candidates=[s for s in STYLE_LIBRARY.values() if s.category is profile.category]
    return max(sorted(candidates,key=lambda s:s.id),key=score)


def resolve_creative_style(base: StyleConfig, selected: CreativeStyleProfile | None):
    if selected is None: return base,None
    if not isinstance(selected,CreativeStyleProfile) or STYLE_LIBRARY.get(selected.id)!=selected:
        return base,None
    pair=FONT_PAIRINGS[selected.font_pairing].pair
    resolve_font_pair(pair)  # Registered, bundled assets only. Fail before rendering if installation is broken.
    style=resolve_style_fonts(replace(base,font_pair=pair))
    effect=EFFECTS[selected.effect]
    calm=selected.motion is MotionIntent.CALM_EDITORIAL
    energetic=selected.motion is MotionIntent.CONTROLLED_ENERGETIC
    style=replace(style,creative_accent_roles=selected.accent_roles,
                  editorial_scale=min(style.editorial_scale,1.55),editorial_word_limit=1,
                  white_glow_enabled=effect.hero_alpha>0,white_glow_alpha=0,
                  white_glow_highlight_alpha=effect.hero_alpha,white_glow_blur_ratio=effect.blur,
                  white_glow_color=(255,247,235) if selected.effect is EffectIntent.WARM_WHITE else (255,255,255),
                  shadow_alpha=effect.shadow_alpha,shadow_blur=effect.shadow_blur,shadow_offset=1,
                  highlight_color="#FFF7EB" if selected.effect is EffectIntent.WARM_WHITE else "#FFFFFF",
                  caption_enter_y_offset_ratio=0.0,caption_enter_scale_start=1.0,
                  caption_enter_duration_ms=240 if calm else 140 if energetic else 180,
                  highlight_reveal_scale_start=.97 if calm else .92 if energetic else 1.0)
    # Keep speech/word reveal timing unchanged. Only the existing local hero scale and glow vary.
    return style,CaptionCompositionPolicy(selected.composition)


class PlacementGeometryEnvelope:
    """Shared by flag-on/off runs: font/effect selection cannot steer anchor choice."""
    def __init__(self,*engines): self.engines=engines
    def measure_dynamic_caption(self,plan):
        sizes=[e.measure_dynamic_caption(plan) for e in self.engines]
        return max(s[0] for s in sizes),max(s[1] for s in sizes)
