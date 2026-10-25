"""Explicit manual template identities composed from production primitives."""

from __future__ import annotations

from dataclasses import dataclass, replace

from .caption_style_presets import (CaptionStylePresetName, CaptionStylePreset, CAPTION_STYLE_PRESETS)
from magic_hour_subtitles._4_layout.caption_composition import CaptionCompositionPolicy
from ..palette.palette_registry import PaletteId
from ..motion.motion_style_plan import MotionStylePlan, MotionProvenance
from .style_profiles import PlacementPolicyType
from ..._1_understanding.content_profile import ContentStyleProfile
from magic_hour_subtitles.core.contracts import PodcastFormat


TEMPLATE_REGISTRY_VERSION = 1


@dataclass(frozen=True)
class CaptionTemplateSpec:
    """Manual styling authority composed from existing renderer primitives.

    Frame containment, platform margins and aspect fitting remain LayoutConfig /
    LayoutEngine responsibilities. Local contrast support remains a safety pass.
    """
    template_id: str
    preset: CaptionStylePreset
    # Product name shown in Studio (and anywhere a template is offered).
    label: str = ""
    composition: CaptionCompositionPolicy = CaptionCompositionPolicy()
    version: int = TEMPLATE_REGISTRY_VERSION
    listed: bool = False
    palette_id: PaletteId | None = None
    motion: MotionStylePlan | None = None
    max_lines: int | None = None
    default_placement: PlacementPolicyType | None = None
    emphasis_threshold: float | None = None
    emphasis_fraction: float = 1.0
    emphasis_gap_seconds: float = 0.0
    preferred_regions: tuple[str, ...] = ()
    kinetic_grammar: bool = False
    # One horizontally centered reading line inside platform safe areas;
    # blocks move only for verified face/occupancy conflicts.
    reading_line_placement: bool = False
    # Readability support (backing/edge) is resolved once per caption block.
    block_readability: bool = False
    # Extra function words that must not end a caption block (speech timing
    # is unchanged; only the boundary between adjacent blocks moves).
    weak_boundary_words: tuple[str, ...] = ()
    # After line fitting, move a dangling phrase-opening word ("because",
    # "for") into the next block when it still fits. Timing is unchanged.
    release_hanging_words: bool = False
    # Upper bound on words per caption block (None keeps the chunker's limits).
    max_block_words: int | None = None
    text_blend_mode: str = "normal"
    hero_threshold: float = 15.0
    hero_fraction: float = .10
    hero_gap_seconds: float = 6.0
    # Reference-recreation grammar shared by single-face templates. None/False
    # leaves every existing template on its established path.
    # Base font size as a fraction of frame height (CSS ``cqh``); fixed scale.
    font_height_ratio: float | None = None
    # Landscape override for ``font_height_ratio``; None keeps one ratio.
    landscape_font_height_ratio: float | None = None
    # Blocks end at sentence/clause punctuation, then hold (min, max)
    # characters including spaces (greedy, no semantic boundary scores).
    clause_char_limits: tuple[int, int] | None = None
    # Only sentence punctuation ends a block (tscaps boundary mode "sentence",
    # the default of a bare {"type": "boundary"}); False also ends at clauses.
    sentence_boundaries_only: bool = False
    # Shortest display a clause block keeps before joining a neighbour in the
    # same sentence (clause_char_limits with max_block_words). None keeps the
    # shared flash guard.
    min_block_seconds: float | None = None
    # One face per block; rows balanced by measured width within this fraction
    # of frame width (up to ``max_lines`` rows).
    balanced_row_width_ratio: float | None = None
    # Primary reading-line anchor: which block edge sits at what fraction of
    # frame height ("top"/"center"/"bottom"). None keeps the planner default.
    reading_line_anchor: tuple[str, float] | None = None
    # Hold each block until the next one when the gap is at most this long,
    # otherwise this long past its last word (tscaps gap_free).
    hold_gap_seconds: float | None = None
    # Export on the exact source frame clock (compositor frame_exact_output).
    frame_exact_export: bool = False
    # Keyframe motion preset (magic_hour_subtitles._3_creative.motion.keyframe_motion) that
    # re-animates the layout's reveal states before readability approval.
    # None keeps every existing template on its layout reveal.
    keyframe_motion: str | None = None
    # Small supporting words over one giant last word in the hero face
    # (magic_hour_subtitles._3_creative.style.anchor_word_treatments); the whole block shows at
    # its start. False leaves every existing template unchanged.
    anchor_word_grammar: bool = False
    # Landscape only: place each shot epoch's whole composition beside the
    # single confident face when it fits (reusing the fixed-composition
    # face-side planner), else keep the reading line. Portrait is unchanged.
    landscape_face_side: bool = False
    # Small left-aligned lines around one isolated big word chosen by time on
    # screen (magic_hour_subtitles._3_creative.style.isolated_word_treatments). False leaves
    # every existing template unchanged.
    isolated_word_grammar: bool = False
    # Reading line pinned at this fraction of frame width for the block's left
    # text edge (tscaps horizontalAlign left). None keeps it centered.
    reading_line_left: float | None = None
    # Share of a face box a reading-line block may cover before it must move.
    # None keeps the planner default (only substantial coverage counts).
    reading_line_face_overlap: float | None = None
    # One or two huge display words chosen by Redline's acoustic phrase stress
    # over small quiet support rows (magic_hour_subtitles._3_creative.style.
    # stressed_headline_treatments). False leaves every existing template unchanged.
    stressed_headline_grammar: bool = False
    # Keyframe motion reveals the caption's primary span on the block's first
    # onset instead of each word's own (support keeps spoken timing).
    primary_at_block_start: bool = False
    # One centred row with an occasional same-baseline script word
    # (magic_hour_subtitles._3_creative.style.script_word_treatments). False leaves every
    # existing template unchanged.
    script_word_grammar: bool = False
    # Reading line centred on the single verified face's column (not the
    # frame) and allowed to overlay that face. False keeps it frame-centred.
    reading_line_face_column: bool = False
    # Each block's opening word(s) on a lime card behind the speaker, the
    # rest on the subtitle line (magic_hour_subtitles._3_creative.style.keyword_card_treatments).
    # False leaves every existing template unchanged.
    keyword_card_grammar: bool = False


LAUNCH_TEMPLATE_IDS = ("redline_kinetic", "sara")
TEMPLATE_CATALOG = {
    name.value: CaptionTemplateSpec(name.value, preset, listed=name.value in LAUNCH_TEMPLATE_IDS)
    for name, preset in CAPTION_STYLE_PRESETS.items()
    if name.value in (*LAUNCH_TEMPLATE_IDS, "normal-subtitle")
}
TEMPLATE_CATALOG["redline_kinetic"] = CaptionTemplateSpec(
    "redline_kinetic", CAPTION_STYLE_PRESETS[CaptionStylePresetName.REDLINE_KINETIC], "Redline",
    version=8, listed=True, palette_id=PaletteId.MOTORSPORT_RED, max_lines=3,
    composition=CaptionCompositionPolicy(caption_width_ratio=.38),
    default_placement=PlacementPolicyType.BOTTOM_CENTER_SAFE,
    preferred_regions=("middle-left", "middle-right", "middle-center", "bottom-center"),
    kinetic_grammar=True, block_readability=True,
    frame_exact_export=True,
    release_hanging_words=True, max_block_words=4,
    weak_boundary_words=("will", "would", "can", "could", "should", "must", "might",
                         "may", "shall", "i", "you", "we", "they", "he", "she", "it's", "i'm"),
    emphasis_threshold=7., emphasis_fraction=.5,
    emphasis_gap_seconds=1.0,
    motion=MotionStylePlan(caption_enter_enabled=False,
        caption_enter_scale_start=1., caption_enter_y_offset_ratio=0.,
        word_reveal_duration_ms=40., highlight_reveal_duration_ms=90.,
        normal_reveal_scale=1., highlight_reveal_scale=.96,
        highlight_reveal_kind="pop", word_reveal_delay_ms=0, perceptual_word_offset_ms=0,
        provenance=MotionProvenance(source="preset", reasons=("template:redline_kinetic",))),
)
# Recreates tscaps templates/sara (MIT): template.json and style.scss at
# commit 9a34f7e. Only the reading line moves, and only for verified conflicts.
TEMPLATE_CATALOG["sara"] = CaptionTemplateSpec(
    "sara", CAPTION_STYLE_PRESETS[CaptionStylePresetName.SARA], "Sara",
    version=3, listed=True, max_lines=3,
    # line-height: 1 over IM Fell's hhea metrics (ascent 1854, descent 744 of
    # 2048 units) gives a .771/.229 em line box. Words are inline blocks
    # .22em apart less the -.048em tracking after their last letter: .172em,
    # i.e. .875 of the .9 x .218em measured space.
    composition=CaptionCompositionPolicy(word_spacing_multiplier=.875, line_box_em=(.771, .229)),
    default_placement=PlacementPolicyType.MIDDLE_CENTER_SAFE,
    preferred_regions=("middle-center", "bottom-center"),
    # 4.92cqh is the portrait reference. Landscape keeps the V3 profile's
    # landscape/portrait height proportion (.060/.043), not the raw cqh.
    font_height_ratio=.0492, landscape_font_height_ratio=.0686, clause_char_limits=(9, 34), balanced_row_width_ratio=.60,
    reading_line_placement=True, reading_line_anchor=("top", .62), hold_gap_seconds=1.,
    frame_exact_export=True,
    block_readability=True,
    emphasis_threshold=11., emphasis_fraction=.25, emphasis_gap_seconds=2.,
    motion=MotionStylePlan(caption_enter_enabled=False,
        caption_enter_scale_start=1., caption_enter_y_offset_ratio=0.,
        word_reveal_duration_ms=160., highlight_reveal_duration_ms=160.,
        normal_reveal_scale=1., highlight_reveal_scale=1.,
        highlight_reveal_kind="fade", reveal_opacity_start=.65, reveal_easing="css-ease",
        word_reveal_delay_ms=0, perceptual_word_offset_ms=0,
        provenance=MotionProvenance(source="preset", reasons=("template:sara",))),
)

# Experiments: offered in Studio and the CLI, marked as experiments, until
# promoted into LAUNCH_TEMPLATE_IDS.
EXPERIMENTAL_TEMPLATE_IDS = ("milo", "ezra", "glow_script", "pastor")

# Experiment (tscaps reference recreation). Owner: Milo template thread.
# Recreates tscaps templates/milo (MIT): template.json and style.scss at commit
# 9a34f7e. Status: experiment (Studio and CLI).
# Exit: PROMOTE into LAUNCH_TEMPLATE_IDS after the template-window benchmark
# against the reference preview plus human review pass, otherwise DELETE.
TEMPLATE_CATALOG["milo"] = CaptionTemplateSpec(
    "milo", CAPTION_STYLE_PRESETS[CaptionStylePresetName.MILO], "Milo",
    version=3, listed=True, max_lines=4, landscape_face_side=True,
    # Plain rows: .2em flex column gap over Lobster's .217em space x .9.
    composition=CaptionCompositionPolicy(word_spacing_multiplier=1.024),
    default_placement=PlacementPolicyType.MIDDLE_CENTER_SAFE,
    preferred_regions=("middle-center", "bottom-center"),
    # 3.5cqh is the portrait reference. Landscape keeps the V3 profile's
    # landscape/portrait height proportion (.060/.043), as Sara and Ezra do.
    font_height_ratio=.035, landscape_font_height_ratio=.0488,
    clause_char_limits=(0, 35), anchor_word_grammar=True,
    # The segment box (with its .1em top padding) starts at 60% of the height;
    # the planner anchors the first row's line box, .1 x 3.5% lower.
    reading_line_placement=True, reading_line_anchor=("top", .6035), hold_gap_seconds=1.,
    frame_exact_export=True, keyframe_motion="milo_entrance",
    motion=MotionStylePlan(caption_enter_enabled=False,
        caption_enter_scale_start=1., caption_enter_y_offset_ratio=0.,
        word_reveal_duration_ms=40., highlight_reveal_duration_ms=40.,
        normal_reveal_scale=1., highlight_reveal_scale=1.,
        highlight_reveal_kind="fade", word_reveal_delay_ms=0, perceptual_word_offset_ms=0,
        provenance=MotionProvenance(source="preset", reasons=("template:milo",))),
)

# Experiment (tscaps reference recreation). Owner: Ezra template thread.
# Recreates tscaps templates/ezra (MIT): template.json and style.scss at commit
# 9a34f7e. Status: experiment (Studio and CLI). Revision 2 changes
# landscape only: larger type and Milo's face-side composition policy.
# Exit: PROMOTE into LAUNCH_TEMPLATE_IDS after the template-window benchmark
# against the reference preview plus human review pass, otherwise DELETE.
TEMPLATE_CATALOG["ezra"] = CaptionTemplateSpec(
    "ezra", CAPTION_STYLE_PRESETS[CaptionStylePresetName.EZRA], "Ezra",
    version=2, listed=True, max_lines=6, landscape_face_side=True,
    # Words are inline blocks .08em margins apart (.16em): .692 of the
    # .9 x .257em measured Inter space.
    composition=CaptionCompositionPolicy(word_spacing_multiplier=.692),
    default_placement=PlacementPolicyType.MIDDLE_CENTER_SAFE,
    preferred_regions=("middle-center", "bottom-center"),
    # template.json: bare boundary splitter (sentence mode), then 6-35 chars.
    # 3.6cqh is the portrait reference. Landscape keeps the V3 profile's
    # landscape/portrait height proportion (.060/.043), not the raw cqh.
    font_height_ratio=.036, landscape_font_height_ratio=.0502,
    clause_char_limits=(6, 35), sentence_boundaries_only=True,
    isolated_word_grammar=True,
    # Segment box top-left at 6% of the width and 55% of the height.
    reading_line_placement=True, reading_line_anchor=("top", .55), reading_line_left=.06,
    hold_gap_seconds=1., frame_exact_export=True, keyframe_motion="ezra_entrance",
    motion=MotionStylePlan(caption_enter_enabled=False,
        caption_enter_scale_start=1., caption_enter_y_offset_ratio=0.,
        word_reveal_duration_ms=40., highlight_reveal_duration_ms=40.,
        normal_reveal_scale=1., highlight_reveal_scale=1.,
        highlight_reveal_kind="fade", word_reveal_delay_ms=0, perceptual_word_offset_ms=0,
        provenance=MotionProvenance(source="preset", reasons=("template:ezra",))),
)

# Experiment. Owner: Pastor template thread. Redline revision 8 speech
# grammar (segmentation, acoustic phrase stress, punch splits, per-word onset
# reveal) with its own look: every block's stressed (else strongest) content
# word, plus one adjacent content word, as a huge upper-case Anton headline in
# yellow; the rest as short lower-case support beneath it (filler blocks join
# a neighbour), held on a top reading line that moves only for verified
# face/occupancy conflicts. Headline words pop in from below. Revision 2:
# headline on every block, fitted to the frame width; larger support.
# Revision 3: larger landscape type and close-up face-side fit.
# Status: experiment (Studio and CLI).
# Exit: PROMOTE into LAUNCH_TEMPLATE_IDS after the template-window benchmark
# plus human review pass, otherwise DELETE the entry, preset, palette, motion
# preset and treatment.
TEMPLATE_CATALOG["pastor"] = replace(
    TEMPLATE_CATALOG["redline_kinetic"], template_id="pastor", label="Pastor",
    preset=CAPTION_STYLE_PRESETS[CaptionStylePresetName.PASTOR],
    version=3, palette_id=PaletteId.PASTOR_YELLOW, max_lines=3,
    # Anton's narrow space nearly closes when two headline words pop; 1.3x
    # keeps them apart through pastor_pop's 1.04x overshoot.
    composition=CaptionCompositionPolicy(word_spacing_multiplier=1.3),
    default_placement=PlacementPolicyType.MIDDLE_CENTER_SAFE,
    preferred_regions=("middle-center",),
    kinetic_grammar=False, stressed_headline_grammar=True, block_readability=True,
    reading_line_placement=True, reading_line_anchor=("top", .07),
    # The top band is where faces are: any real overlap moves the block.
    reading_line_face_overlap=.01,
    # Landscape: beside the speaker when a face blocks the top line.
    landscape_face_side=True,
    keyframe_motion="pastor_pop",
    # The headline pops in when its block starts, even before it is spoken.
    primary_at_block_start=True,
    motion=MotionStylePlan(caption_enter_enabled=False,
        caption_enter_scale_start=1., caption_enter_y_offset_ratio=0.,
        word_reveal_duration_ms=40., highlight_reveal_duration_ms=40.,
        normal_reveal_scale=1., highlight_reveal_scale=1.,
        highlight_reveal_kind="fade", word_reveal_delay_ms=0, perceptual_word_offset_ms=0,
        provenance=MotionProvenance(source="preset", reasons=("template:pastor",))),
)


# Experiment (VEED reference recreation). Owner: glow script template thread.
# Recreates VEED's automatic "glow + script word" captions from the export
# benchmarks/veed_outputs/tom_holland_social_anxiety_01.mp4 (preset name not
# identified). Status: experiment (Studio and CLI).
# Exit: PROMOTE into LAUNCH_TEMPLATE_IDS after human review against the VEED
# export, otherwise DELETE.
TEMPLATE_CATALOG["glow_script"] = CaptionTemplateSpec(
    "glow_script", CAPTION_STYLE_PRESETS[CaptionStylePresetName.GLOW_SCRIPT], "Glow Script",
    version=1, listed=True, max_lines=1,
    # Tight word gaps, as the reference's tracked-in lines.
    composition=CaptionCompositionPolicy(word_spacing_multiplier=.8),
    default_placement=PlacementPolicyType.MIDDLE_CENTER_SAFE,
    preferred_regions=("middle-center", "bottom-center"),
    # Reference line widths at 720p match Inter at 6.1% of the height.
    # Portrait: 4.5% reads at phone size; long lines wrap into two rows.
    font_height_ratio=.045, landscape_font_height_ratio=.061,
    # Phrase/punctuation blocks of at most 5 words on one line.
    clause_char_limits=(0, 26), max_block_words=5, script_word_grammar=True,
    # Landscape: beside the speaker's face (Sara/Redline face-side policy),
    # else the frame-centred line at mid height. Portrait: the line over the
    # speaker's face column at mid height, as the reference; frame-centred
    # without one verified face. Only occupancy conflicts move it.
    reading_line_placement=True, reading_line_anchor=("center", .5), reading_line_face_column=True,
    landscape_face_side=True, hold_gap_seconds=1.,
    frame_exact_export=True,
    # Body words pop in on their onset; the script word fades in over 70 ms.
    motion=MotionStylePlan(caption_enter_enabled=False,
        caption_enter_scale_start=1., caption_enter_y_offset_ratio=0.,
        word_reveal_duration_ms=0., highlight_reveal_duration_ms=70.,
        normal_reveal_scale=1., highlight_reveal_scale=1.,
        highlight_reveal_kind="fade", word_reveal_delay_ms=0, perceptual_word_offset_ms=0,
        provenance=MotionProvenance(source="preset", reasons=("template:glow_script",))),
)

# Experiment (VEED reference recreation). Owner: lime card experiment branch
# (codex/veed-lime-card-experiment). Recreates VEED's "lime card" export of
# assets/inputs/smriti_mandhana_emotions_interview_clip.mp4: each block's
# opening word(s) on a huge lime card behind the speaker, the rest on a plain
# white bottom subtitle line. Status: CLI only
# (--caption-style-preset lime_card, CLI_ONLY_TEMPLATE_IDS); deliberately
# outside EXPERIMENTAL_TEMPLATE_IDS, so Studio does not offer it.
# Exit: PROMOTE after founder review of the VEED comparison, otherwise DELETE
# the entry, preset and keyword_card_treatments.
TEMPLATE_CATALOG["lime_card"] = CaptionTemplateSpec(
    "lime_card", CAPTION_STYLE_PRESETS[CaptionStylePresetName.LIME_CARD], "Lime Card",
    version=2, listed=False, max_lines=1,
    default_placement=PlacementPolicyType.BOTTOM_CENTER_SAFE,
    preferred_regions=("bottom-center",),
    # VEED's subtitle line is Inter at 9.1% of the frame height (x-height 4.7%
    # and line widths on the 720p export); portrait keeps the earlier ratio.
    font_height_ratio=.058, landscape_font_height_ratio=.091,
    # A few words at a time on one line. VEED's line reaches 75% of the width;
    # layout still counts the card's opening words, so allow 85%.
    # VEED's phrases cross commas and break at sentence ends.
    clause_char_limits=(0, 30), sentence_boundaries_only=True, max_block_words=5,
    # VEED holds each card about 1.2 s; very short phrases join a neighbour.
    min_block_seconds=.8,
    composition=CaptionCompositionPolicy(caption_width_ratio=.85),
    reading_line_placement=True, reading_line_anchor=("bottom", .95), hold_gap_seconds=.6,
    keyword_card_grammar=True,
    emphasis_threshold=float("inf"), emphasis_fraction=0.,
    motion=MotionStylePlan(caption_enter_enabled=False,
        caption_enter_scale_start=1., caption_enter_y_offset_ratio=0.,
        word_reveal_duration_ms=0., highlight_reveal_duration_ms=0.,
        normal_reveal_scale=1., highlight_reveal_scale=1.,
        highlight_reveal_kind="fade", word_reveal_delay_ms=0, perceptual_word_offset_ms=0,
        provenance=MotionProvenance(source="preset", reasons=("template:lime_card",))),
)

TEMPLATE_CATALOG["normal-subtitle"] = replace(TEMPLATE_CATALOG["normal-subtitle"], label="Normal")

# Experiments reachable only through the CLI's --caption-style-preset; never
# offered in Studio or the HQ integration.
CLI_ONLY_TEMPLATE_IDS = ("lime_card",)

# Every manual template Studio and the CLI offer: launch templates first, then
# experiments (Studio marks those as experiments).
MANUAL_TEMPLATE_IDS = (*LAUNCH_TEMPLATE_IDS, *EXPERIMENTAL_TEMPLATE_IDS)

FALLBACK_TEMPLATE_ID = "normal-subtitle"


@dataclass(frozen=True)
class TemplateSelection:
    template_id: str
    preset: CaptionStylePresetName
    version: int
    reason_codes: tuple[str, ...]
    fallback: bool = False
    source: str = "automatic"

    @property
    def template(self) -> CaptionTemplateSpec:
        return TEMPLATE_CATALOG[self.template_id]


def resolve_production_template(
    profile: ContentStyleProfile | None = None,
    *,
    podcast_format: PodcastFormat | None = None,
    explicit_template: str | CaptionStylePresetName | None = None,
    auto_template: str | CaptionStylePresetName | None = None,
) -> TemplateSelection:
    """Resolve a current manual design or the deterministic safe fallback.

    An invalid explicit request falls back; it never silently becomes Auto.
    Profile arguments are accepted for compatibility, but cannot select designs.
    auto_template is a legacy explicit-selection argument, not the Auto product.
    """
    requested = explicit_template if explicit_template is not None else auto_template
    if requested is not None:
        key = requested.value if isinstance(requested, CaptionStylePresetName) else requested
        spec = TEMPLATE_CATALOG.get(key)
        if spec is not None:
            return TemplateSelection(spec.template_id, spec.preset.name, spec.version,
                                     ("selection:explicit" if explicit_template is not None else "selection:auto",),
                                     source="manual" if explicit_template is not None else "automatic")
        return TemplateSelection(FALLBACK_TEMPLATE_ID, CaptionStylePresetName.NORMAL_SUBTITLE,
                                 TEMPLATE_REGISTRY_VERSION, ("fallback:unknown-template",), True, "fallback")
    return TemplateSelection(FALLBACK_TEMPLATE_ID, CaptionStylePresetName.NORMAL_SUBTITLE,
                             TEMPLATE_REGISTRY_VERSION, ("fallback:no-selection",), True, "fallback")
