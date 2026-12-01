"""Background text captions: big type behind the speaker.

Templates recreated from VEED renders:

- ``billboard`` (``BILLBOARD``), from VEED's lime renders of
  ``assets/inputs/smriti_mandhana_emotions_interview_clip.mp4`` (landscape) and
  ``assets/inputs/solo_podcast_short.mp4`` (portrait): each caption block is a
  sequence of one-word cards, lower case with their punctuation, in type on a
  coloured rectangle behind the speaker, each shown at once at its word's onset.
  ``BILLBOARD_CLASSIC`` (Billboard's ``classic`` look) keeps VEED's cards of one or two words (two when the
  first is a short lead such as "and", "i'm", "of"), shown at once like Billboard.
- ``skyline`` (``SKYLINE``), from VEED's second solo podcast render: no
  card; each block's last one or two words in huge lime condensed capitals
  behind the speaker, each rising into place at its own onset, under small
  white handwritten lead-in words that build up in front of the speaker.
- ``horizon`` (``HORIZON``), from VEED's portrait export of
  ``assets/inputs/extreme_sports_adrenaline_montage.mp4`` (the landscape
  montage letterboxed in 720x1280): each group's first word or two in big
  pale-yellow Gloock hanging from the picture's top edge into the bar above
  it, behind the people in the shot; the rest in small Gloock centred under
  the picture's bottom edge (on full-frame portrait, just under the big words).

Billboard's and Skyline's captions appear in one place, with no subtitle line;
Horizon's small words sit in their own line under the picture, or under the
big words on full-frame portrait.

A style is configuration, not code. ``BackgroundCardStyle`` combines
independent parts that a template selects (``CaptionTemplateSpec.background_card``):

- ``font_key``, ``tracking_em``, ``text_case`` and colours: the big type's
  typeface (a ``FONT_REGISTRY`` key), letter spacing and case; ``card_color``
  None draws no card;
- ``CardLayout``: the card geometry, as ratios of the frame. The text spans the
  card up to a width share; the card is ``ink_fill`` times the text's ink
  height (VEED's card hugs the letters), capped at a share of the frame height, and scaled about a point ``anchor_share`` down the card that
  stays at ``anchor_ratio`` of the height. Portrait and landscape take their
  own cap and anchor (VEED's two renders); ``align`` centres the card or puts
  it at the left edge of that width;
- ``CardMotion``: entry ("cut": card and text together; "settle": each big word appears at its own
  onset, settling into place as it fades in). Every card cuts out at its end;
- ``LeadInText`` (optional): a group's opening words before the big type,
  small, in their own font above it and in front of the speaker, each from
  its onset;
- ``matte_backend``: the compositor's person cutout (``_1_understanding.person_matte``).

Execution reuses the compositor's headline blocks: ``states`` lists the big
words clipped behind the person, ``card_states`` draws every card word flat
(no shadow, outline or backplate); words still entering carry their opacity
and y offset on the rendered word itself. The compositor mattes the
speaker on every output frame at full resolution.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import ceil

from magic_hour_subtitles._2_speech.chunking_rules import AVOID_END_WORDS
from magic_hour_subtitles.core.models import FontRole, RenderedWord, ResolvedDecorationLine, SubtitleState

# Opening words too weak to stand alone take the next word with them, as VEED's
# "i'm sure", "of course", "a lot", "the video": short words and function words.
LEAD_MAX_LETTERS = 3
LEAD_WORDS = AVOID_END_WORDS | frozenset({
    "have", "has", "had", "were", "was", "are", "will", "would", "could", "should",
    "because", "when", "what", "just", "then", "there", "some"})
_PUNCT = ".,!?;:\"“”‘’…"


@dataclass(frozen=True)
class CardLayout:
    """Card geometry as ratios of the frame; ``portrait_*`` apply to tall frames."""

    max_width_ratio: float
    max_height_ratio: float
    anchor_ratio: float
    portrait_max_height_ratio: float
    portrait_anchor_ratio: float
    anchor_share: float = .2
    ink_fill: float = .97
    pad_x_em: float = .02
    max_words: int = 2
    align: str = "center"
    word_space_em: float | None = None  # gap between words; None: the font's space
    # Head-anchored placement (founder review: text mostly above the person,
    # only partly behind). With person evidence the card's bottom sits this
    # share of its height below the top of the person's head, held for the
    # whole shot, so only that bottom part can be hidden. None: fixed anchor.
    head_tuck_share: float | None = None
    # The card's top stays at least this share of the height below the frame
    # top (platform UI, and any lead-in line above the type).
    top_margin_ratio: float = .08
    # Up to this many balanced lines. Above one, ``max_height_ratio`` (and its
    # portrait twin) caps each line's ink height and lines sit ``line_gap_em``
    # apart, centred.
    max_lines: int = 1
    line_gap_em: float = .12
    # Behind the head: with person evidence the block's centre sits this share
    # of the height below the top of the person's head (held per shot), so the
    # head crosses the type. Takes precedence over ``head_tuck_share``.
    head_offset_ratio: float | None = None
    portrait_head_offset_ratio: float | None = None  # None: ``head_offset_ratio``
    # A line narrower than ``max_width_ratio`` is stretched horizontally to it.
    stretch_to_width: bool = False
    # Landscape column for left-aligned type: its left edge at this share of
    # the width and at most ``landscape_max_width_ratio`` wide, at the fixed
    # anchor (no head anchoring). None: centred ``max_width_ratio``.
    landscape_left_ratio: float | None = None
    landscape_max_width_ratio: float | None = None
    # Hang the type from the picture's top edge (``picture_band``: the frame
    # without letterbox bars): its ascender line sits this share of the frame
    # width above that edge, but at least ``top_margin_ratio`` below the frame
    # top, so with no bars it starts inside the frame. The type spans the
    # column; ``max_height_ratio`` caps its ascender height as a share of the
    # picture height. None: ``anchor_ratio`` or the head line places it.
    picture_rise_ratio: float | None = None
    # Big type needing a font smaller than this share of the frame width is
    # too small: hanging type's words go on the trailing small line instead,
    # and with a lead-in above only the last word stays big.
    min_font_ratio: float | None = None

    def column(self, video) -> tuple[float, float]:
        """(left edge, width) of the type as shares of the frame width."""
        if self.landscape_left_ratio is not None and video.width >= video.height:
            return self.landscape_left_ratio, self.landscape_max_width_ratio or self.max_width_ratio
        return (1 - self.max_width_ratio) / 2, self.max_width_ratio


@dataclass(frozen=True)
class CardMotion:
    """Card entry: "cut" (card and words at once), "settle" (each word at its onset, offset ``settle_em`` from its place,
    positive below and negative above, moving into place with a cubic
    ease-out over ``settle_seconds``; fully opaque after ``fade_share`` of it)
    or "dim" (every word from the card's start at ``dim_opacity``, full once
    spoken)."""

    kind: str = "cut"
    settle_seconds: float = .25
    settle_em: float = .6
    fade_share: float = .45
    dim_opacity: float = .45
    fade_out_seconds: float = 0.  # "cut": linear fade over the card's last moments


@dataclass(frozen=True)
class HeadlinePick:
    """Only some blocks become cards ("punch lines"); the rest keep the
    template's ordinary caption line.

    A block is picked when it is short (``min_words`` to ``max_words`` words)
    with no cut during it (unless not ``avoid_cuts``), a face on most of its samples when ``needs_face``
    (a person to put it behind, not a hand), one of ``words`` when given, and
    no other pick lies within ``min_gap_seconds`` of it. Picks containing an
    ``accent_words`` word use ``accent_color`` and win a conflict (the most
    intense beat stands out); otherwise the earlier block wins."""

    min_words: int = 2
    max_words: int = 6
    min_gap_seconds: float = 1.
    needs_face: bool = True
    avoid_cuts: bool = True  # False: a pick may span a cut (edits often cut on the beat)
    words: frozenset[str] | None = None
    accent_words: frozenset[str] = frozenset()
    accent_color: str | None = None
    strip_punctuation: bool = False
    # Rank candidates by ``beat_score`` (timing evidence of a stressed beat)
    # instead of accent first, then time.
    beat_scoring: bool = False


@dataclass(frozen=True)
class LeadInText:
    """Small words in front of the speaker: a group's opening words above the
    big type or, when ``trailing``, its closing words centred under the picture."""

    font_key: str
    color: str
    height_ratio: float  # font size as a share of the frame height (portrait)
    gap_ratio: float  # baseline above the big type's ink top, share of the height (portrait)
    landscape_height_ratio: float | None = None  # None: ``height_ratio``
    landscape_gap_ratio: float | None = None  # None: ``gap_ratio``
    # Soft drop shadow so white words read on bright sky or spray; 0 draws them flat.
    shadow_alpha: int = 0
    shadow_offset_em: float = 0.
    shadow_blur_em: float = 0.
    # Trailing: the group's big words come first and these words close it.
    # ``height_ratio`` and ``gap_ratio`` are then shares of the frame width
    # (the picture's own scale in a letterbox) and the baseline sits ``gap_ratio``
    # below the picture's bottom edge, at most ``bottom_margin_ratio`` of the
    # height from the frame bottom.
    trailing: bool = False
    bottom_margin_ratio: float = .08
    word_space_em: float | None = None  # gap between words; None: the font's space, tracked

    def ratios(self, video) -> tuple[float, float]:
        """(font size, gap) as shares of this frame's height (width when ``trailing``)."""
        if self.trailing or video.height > video.width:
            return self.height_ratio, self.gap_ratio
        return (self.landscape_height_ratio or self.height_ratio, self.landscape_gap_ratio or self.gap_ratio)

    def unscaled_px(self, video) -> float:
        return (video.width if self.trailing else video.height) * self.ratios(video)[0]

    def font_px(self, video) -> int:
        return max(8, round(self.unscaled_px(video)))


@dataclass(frozen=True)
class AdaptiveCards:
    """Readable, steady cards: placement that answers the people in the shot.

    In landscape every card sits on one top line at one size and one lane per
    shot, opposite a single person (centred for none or several) and reaching
    about one letter into them, so the person cuts the card without hiding its
    words.
    In portrait a card takes up to two lines above the head, its bottom just
    behind the hair."""

    portrait_tuck_share: float = .12  # share of the card behind the head
    # Portrait with too little room above the head: None keeps the layout's
    # fixed anchor; a ratio puts the card's top that high instead, so the head
    # covers only the card's lower part (Skyline, founder 2026-11-28).
    crowded_top_ratio: float | None = None
    # False: landscape keeps the layout's fixed full-width line (Skyline:
    # Rahul 2026-11-30 kept its big landscape words over lanes beside people).
    landscape: bool = True
    top_line_ratio: float = .11  # landscape card top, share of the height
    max_card_height_ratio: float = .2
    min_font_height_ratio: float = .15
    occupied_share: float = .15  # a column belongs to a person above this cover of the card's band
    min_person_width_ratio: float = .04
    edge_margin_ratio: float = .02
    min_side_room_ratio: float = .25  # less space than this beside the person: centre instead
    cut_letters: float = .75  # how far the card reaches into the person, in average letter widths


@dataclass(frozen=True)
class BackgroundCardStyle:
    font_key: str
    tracking_em: float
    text_color: str
    card_color: str | None
    layout: CardLayout
    motion: CardMotion
    matte_backend: str = "sam2"
    text_case: str = "lower"  # "lower", "upper" or "as_spoken"
    lead_in: LeadInText | None = None
    # Outline ghost: a stroke-only copy of each behind word in front of the
    # person, this share of the font size wide, so hidden letters stay traced
    # (solid fill behind, outline in front). None: no front copy.
    front_outline_em: float | None = None
    weight_boost_em: float = 0.  # same-colour stroke, share of the font size
    behind: bool = True  # False: cards always in front, no person matte
    text_opacity: float = 1.
    fit_caption_width: bool = False  # shrink caption words wider than ``max_width_ratio``
    # None: every block is on cards. Otherwise only the picked blocks are,
    # one card each with the whole block, and the rest keep their captions.
    headlines: HeadlinePick | None = None
    # With a trailing small line: big words the person would hide more than
    # this share of (a word's ink box, median of the samples while it shows)
    # cannot be shown fully on top, so the group goes on the small line.
    # Words that stay on top always stay behind the person.
    max_word_cover: float | None = None
    # Longer holds and person-aware placement; None keeps ``layout`` as is.
    adaptive: AdaptiveCards | None = None


# VEED's lime card, measured frame by frame on its two exports. Landscape
# (1282x720): the largest card spans 11.1%-63.5% of the height; portrait
# (720x1280): 16.5% at most, its point 20% down at 19.4% of the height. Both
# span at most 77.5% of the width, centred.
BILLBOARD = BackgroundCardStyle(
    font_key="library_inter_static_inter_28pt_mediumitalic", tracking_em=-.07, text_color="#161616", card_color="#95FE1A",
    layout=CardLayout(max_width_ratio=.775, max_height_ratio=.524, anchor_ratio=.111 + .2 * .524,
                      portrait_max_height_ratio=.165, portrait_anchor_ratio=.194, head_tuck_share=.2,
                      max_words=1),
    # Founder review 2026-11-11: one word at a time, shown at once with no
    # wipe, so each word is readable for its whole time on screen.
    motion=CardMotion(kind="cut"),
    # Founder 2026-11-28: unreadable on vertical video, put it above the person.
    # With no room above a high head the card starts 4% down instead of the
    # fixed anchor, so the head only cuts its lower part.
    adaptive=AdaptiveCards(crowded_top_ratio=.04))

# The original look, before the readability revisions: one- or two-word cards,
# head-anchored. Shown at once like Billboard (founder 2026-11-11: no wipe); VEED's
# delayed wipe showed the dark words on the video before their card arrived.
BILLBOARD_CLASSIC = replace(BILLBOARD, layout=replace(BILLBOARD.layout, max_words=2), adaptive=None)

# VEED's lime words (solo podcast, 720x1280): Anton-like capitals left-aligned
# at x 10.5-87%, ink top at 18.9% of the height, the tallest ("ME,") 20.4% of
# it, words 0.3 em apart; white felt-tip lead-in words (Gaegu, 4.1% of the
# height, the closest OFL match to VEED's hand), baseline 1.7% above. Landscape has no
# VEED reference: the same column, a larger height cap, higher on the frame.
SKYLINE = BackgroundCardStyle(
    font_key="library_anton_anton_regular", tracking_em=0., text_color="#95FE1A", card_color=None,
    # Landscape: VEED's lime words on extreme_sports_adrenaline_montage
    # (960x720), measured on 58 frames: one fixed column, ink left at 26.8% of
    # the width and top at 23.1% of the height, single lines 13.8-14.7% tall.
    # VEED runs long lines off the right edge; here they shrink to fit.
    # Founder 2026-11-11: words behind people were hard to read, so the big
    # type is "really, really big": a 90% column, up to 34% of the height in
    # landscape and 30% in portrait, so a person never hides the whole word.
    layout=CardLayout(max_width_ratio=.9, max_height_ratio=.34, anchor_ratio=.231,
                      landscape_left_ratio=.05, landscape_max_width_ratio=.9,
                      portrait_max_height_ratio=.30, portrait_anchor_ratio=.189,
                      # Two big words under 14% of the width ("NEGATIVE
                      # CONNOTATION?", 10%): only the last word stays big.
                      min_font_ratio=.14,
                      anchor_share=0., ink_fill=1., pad_x_em=0., align="left", word_space_em=.3,
                      # The lead-in line (4.1% + 1.7% gap) sits above the big type.
                      head_tuck_share=.25, top_margin_ratio=.14),
    # VEED's big words drop about 2% of the frame height into place in
    # 0.15-0.2 s. Its faint blur-in is left out: the founder found it flashing.
    motion=CardMotion(kind="settle", settle_seconds=.2, settle_em=-.1, fade_share=.5),
    text_case="upper",
    # Founder 2026-11-28: the lead-in words bigger, pure white with only a
    # slight black glow (VEED's thin Gaegu with its offset shade read weak), so
    # Kalam Bold (OFL; registry key ``caveat_bold``), about 1.3x the size, with
    # a light centred glow instead of a drop shadow.
    lead_in=LeadInText(font_key="caveat_bold", color="#FFFFFF",
                       height_ratio=.07, gap_ratio=.017,
                       landscape_height_ratio=.11, landscape_gap_ratio=.043,
                       shadow_alpha=110, shadow_offset_em=0., shadow_blur_em=.1),
    # Founder 2026-11-28: use the room above the head, as Billboard does, in
    # portrait: up to two lines above the head, or, when the head leaves no
    # room, a card top 11% down (the lead-in's 7% tall Kalam letters, glow and
    # 1.7% gap fit above). Landscape keeps the full-width line (Rahul
    # 2026-11-30: lanes beside the person halved the words).
    adaptive=AdaptiveCards(crowded_top_ratio=.11, landscape=False))

# VEED's pale-yellow serif words (extreme_sports_adrenaline_montage letterboxed
# in 720x1280, picture rows 370-909), measured frame by frame: Gloock tracked
# -0.06 em (the predicted ink heights match within 3%), #FDF594. The big group
# spans x 64-655 (82% of the width, left-aligned) with its ascender line at
# y 313, 57 px (7.9% of the width) above the picture; its words cut in at their
# onsets. Its largest group ("and a") is about 248 px: an ascender 36% of the
# picture height, the cap that keeps one short word from filling the picture.
# Its smallest top group is 128 px; "running like" and "towards our" (114-115 px
# to fit) go on the small line instead, hence the 120 px floor.
# The small words (Gloock 87 px: 12.1% of the width, tracked as the big ones,
# words 0.26 em apart) are centred with their baseline 50 px (6.9%) under the
# picture, so only ascenders reach in.
HORIZON = BackgroundCardStyle(
    font_key="library_gloock_gloock_regular", tracking_em=-.06, text_color="#FDF594", card_color=None,
    layout=CardLayout(max_width_ratio=.82, max_height_ratio=.36, anchor_ratio=0.,
                      portrait_max_height_ratio=.36, portrait_anchor_ratio=0.,
                      anchor_share=0., ink_fill=1., pad_x_em=0., align="left", picture_rise_ratio=.079,
                      min_font_ratio=120 / 720),
    motion=CardMotion(kind="settle", settle_seconds=1 / 30, settle_em=0., fade_share=0.),
    text_case="as_spoken",
    # Hair crossing a word stays at or under a third (Tom Holland interview,
    # solo podcast); words lost behind a body reach .7-.9 (Real Steel).
    max_word_cover=.35,
    lead_in=LeadInText(font_key="library_gloock_gloock_regular", color="#FDF594",
                       height_ratio=.121, gap_ratio=.069, trailing=True, word_space_em=.26))

# Behind headline: a Spider-Man fan edit, measured frame by frame.
ECLIPSE = BackgroundCardStyle(
    font_key="library_anton_anton_regular", tracking_em=0., text_color="#F2F2F2", card_color=None,
    layout=CardLayout(max_width_ratio=.88, max_height_ratio=.15, anchor_ratio=.2,
                      portrait_max_height_ratio=.085, portrait_anchor_ratio=.2,
                      anchor_share=0., ink_fill=1., pad_x_em=0., max_lines=2,
                      head_offset_ratio=.10, portrait_head_offset_ratio=-.02, top_margin_ratio=.05),
    motion=CardMotion(kind="dim"), text_case="upper",
    # The strongest spoken beats win (sentence ends, pauses, drawn-out words,
    # cuts) rather than the earliest eligible lines; 3 s apart keeps them rare.
    headlines=HeadlinePick(min_gap_seconds=3., beat_scoring=True))


# Overdrive: a motorbike POV edit, measured frame by frame. Ordinary words are
# the caption line, one at a time, in Druk Wide Medium (the reference's face).
# An intense word fills the frame in front of the footage: Anton capitals
# thickened 0.02 em and letter-spaced, stretched to 88% of the width (ink up
# to 40% of the height), translucent white, red for the heaviest.
# Heavy words (red, +3 beat score): violence, death, rage, faith. Strong
# words (white): vulnerability, drive and absolutes. Only these become giant;
# beat_score decides which of them land.
OVERDRIVE_HEAVY_WORDS = frozenset({
    "hate", "hated", "kill", "killed", "dead", "death", "die", "died", "war", "blood", "fire", "revenge",
    "rage", "god", "hell", "destroy", "destroyed", "burn", "scream", "pain"})
OVERDRIVE_WORDS = OVERDRIVE_HEAVY_WORDS | frozenset({
    "angry", "anger", "sorry", "alone", "lonely", "afraid", "scared", "fear", "hurt", "broken", "lost",
    "cry", "cried", "tears", "sad", "empty", "weak", "tired", "free", "alive", "fight", "never",
    "forever", "love", "loved", "dream", "believe", "everything", "nothing", "enough", "crazy",
    "insane", "air", "breathe", "soul", "heaven", "pray", "faith", "enemy", "win", "lose"})
# Rahul 2026-11-28: every giant word red (revision 1: red for heavy words
# only, white for the rest); heavy words still win a conflict.
OVERDRIVE = BackgroundCardStyle(
    font_key="library_anton_anton_regular", tracking_em=.04, text_color="#E0182D", card_color=None,
    layout=CardLayout(max_width_ratio=.88, max_height_ratio=.40, anchor_ratio=.47,
                      portrait_max_height_ratio=.22, portrait_anchor_ratio=.47,
                      anchor_share=.5, ink_fill=1., pad_x_em=0., max_words=1, stretch_to_width=True),
    motion=CardMotion(kind="cut", fade_out_seconds=.17), text_case="upper", behind=False, text_opacity=.6,
    fit_caption_width=True, weight_boost_em=.02,
    headlines=HeadlinePick(min_words=1, max_words=1, min_gap_seconds=4., needs_face=False, avoid_cuts=False,
                           words=OVERDRIVE_WORDS,
                           accent_words=OVERDRIVE_HEAVY_WORDS,  # the accent colour gives them priority
                           accent_color="#E0182D", strip_punctuation=True, beat_scoring=True))

@dataclass(frozen=True)
class CardChoice:
    caption_index: int
    text: str
    start: float
    end: float
    onsets: tuple[float, ...] = ()  # per big word, for the "settle" entry
    lead: tuple[tuple[str, float], ...] = ()  # lead-in (word, onset)
    color: str | None = None  # None: the style's ``text_color``
    score: float = 0.  # ``beat_score`` when the pick ranks by it


def card_font_path(card: BackgroundCardStyle) -> str:
    from magic_hour_subtitles._3_creative.typography.typography import FONT_REGISTRY
    return str(FONT_REGISTRY[card.font_key].path)


def card_head(texts: list[str], max_words: int = 2) -> int:
    """How many opening words go on the next card: one, or two after a short lead word."""
    if not texts or not any(c.isalnum() for c in texts[0]):
        return 1 if texts else 0
    first = texts[0].strip()
    bare = first.strip(_PUNCT).lower()
    if (max_words > 1 and len(texts) > 1 and (len(bare) <= LEAD_MAX_LETTERS or bare in LEAD_WORDS)
            and not first.endswith(tuple(_PUNCT))):
        return 2
    return 1


def _cased(text: str, card: BackgroundCardStyle) -> str:
    return text.lower() if card.text_case == "lower" else text.upper() if card.text_case == "upper" else text


def choose_cards(plans, states, card: BackgroundCardStyle, fits_on_top=None) -> list[CardChoice]:
    """Every word of every block on a card: consecutive cards from each word's onset.

    A block's first card starts when the block is shown, its last ends with it;
    each other card holds until the next card's first word is spoken. With a
    lead-in, a block is split the same way into VEED's groups
    (``lead_in_split``): a short small phrase, then its last word or two big.
    ``fits_on_top(words, end)``: with trailing small lines, big words that
    fail it become a group of their own on the small line, and the next group
    starts after them; with a lead-in above, two big words that fail it leave
    only the last word big and the other joins the lead-in. A group's last
    word that would be replaced within MIN_WORD_SHOW_SECONDS of being spoken
    opens the next group instead.
    """
    starts = [plan.caption.start for plan in plans] + [float("inf")]
    choices = []
    for ci, plan in enumerate(plans):
        shown = [s for s in states if starts[ci] - 1e-6 <= s.start < starts[ci + 1] and s.rendered_words]
        words = [w for w in plan.caption.words if w.text.strip()]
        if not shown or not words:
            continue
        block_start, block_end = min(s.start for s in shown), max(s.end for s in shown)
        groups, down, last_big, index = [], set(), set(), 0
        while index < len(words):
            if card.lead_in is not None:
                split = trailing_split if card.lead_in.trailing else lead_in_split
                available = len(words) - index
                while True:
                    texts = [w.text for w in words[index:index + available]]
                    count = sum(split(texts))
                    following = words[index + count] if index + count < len(words) else None
                    # A group is replaced when the next one starts, so a last word spoken
                    # just before that would flash for a frame: it opens the next group.
                    if (count > 1 and following is not None
                            and following.start - words[index + count - 1].start < MIN_WORD_SHOW_SECONDS):
                        available = count - 1
                        continue
                    break
                if fits_on_top is not None and card.lead_in.trailing:
                    big = split(texts)[0]
                    if not fits_on_top(words[index:index + big], words[index + count - 1].end):
                        count = big
                        down.add(len(groups))
                elif fits_on_top is not None:
                    lead, big = split(texts)
                    if big > 1 and not fits_on_top(words[index + lead:index + count], words[index + count - 1].end):
                        last_big.add(len(groups))
            else:
                count = card_head([w.text for w in words[index:]], card.layout.max_words)
            groups.append(words[index:index + count])
            index += count
        onsets = [max(block_start, g[0].start) for g in groups]
        onsets[0] = block_start
        ends = onsets[1:] + [block_end]
        for number, (group, start, end) in enumerate(zip(groups, onsets, ends)):
            if end - start <= 1e-6:
                continue
            if card.lead_in is not None:
                choices.append(_lead_in_card(ci, group, start, end, card, number in down, number in last_big))
                continue
            text = " ".join(w.text.strip() for w in group)
            choices.append(CardChoice(ci, _cased(text, card), start, end))
    return choices


def pick_headlines(plans, states, card: BackgroundCardStyle, analyses, beats=()) -> list[CardChoice]:
    """One card per picked block (``HeadlinePick``), its words' onsets for the "dim" entry."""
    from bisect import bisect_right
    pick = card.headlines
    samples = sorted(analyses, key=lambda a: a.timestamp)
    tops = shot_head_tops(samples)
    cuts = [a.timestamp for a in samples if a.scene_cut]
    starts = [plan.caption.start for plan in plans] + [float("inf")]
    spoken = sorted((w for plan in plans for w in plan.caption.words if w.text.strip()), key=lambda w: w.start)
    median = sorted(w.end - w.start for w in spoken)[len(spoken) // 2] if spoken else 0.
    candidates = []
    for ci, plan in enumerate(plans):
        shown = [s for s in states if starts[ci] - 1e-6 <= s.start < starts[ci + 1] and s.rendered_words]
        words = [w for w in plan.caption.words if w.text.strip()]
        if not shown or not pick.min_words <= len(words) <= pick.max_words:
            continue
        start, end = min(s.start for s in shown), max(s.end for s in shown)
        during = [a for a in samples if start <= a.timestamp < end]
        faced = sum(bool(a.face_boxes) for a in during) * 2 > len(during)
        crosses_cut = bisect_right(cuts, start + 1e-6) != bisect_right(cuts, end - 1e-6)
        bare = {w.text.strip().strip(_PUNCT).lower() for w in words}
        if ((pick.avoid_cuts and crosses_cut)
                or (pick.needs_face and (_head_top_at(start, tops) is None or not faced))
                or (pick.words is not None and not bare & pick.words)):
            continue
        onsets = tuple(min(end, max(start, w.start)) for w in words)
        color = pick.accent_color if bare & pick.accent_words else None
        texts = [w.text.strip().strip(_PUNCT) if pick.strip_punctuation else w.text.strip() for w in words]
        choice = CardChoice(ci, _cased(" ".join(texts), card), start, end, onsets, color=color)
        if pick.beat_scoring:
            later = [w.start for w in spoken if w.start >= words[-1].end - 1e-6]
            choice = replace(choice, score=beat_score(words, BeatEvidence(
                heavy=color is not None, median_duration=median,
                pause_after=(later[0] if later else float("inf")) - words[-1].end,
                cut_distance=min((abs(c - words[0].start) for c in cuts), default=float("inf")),
                music_distance=min((abs(b - words[0].start) for b in beats), default=float("inf")),
                repeated=any(c.text == choice.text and choice.start - c.start < REPEAT_WINDOW_SECONDS
                             for c in candidates))))
        candidates.append(choice)
    choices = []
    rank = ((lambda c: (-c.score, c.start)) if pick.beat_scoring else (lambda c: (c.color is None, c.start)))
    for choice in sorted(candidates, key=rank):
        if all(choice.start - other.end >= pick.min_gap_seconds or other.start - choice.end >= pick.min_gap_seconds
               for other in choices):
            choices.append(choice)
    return sorted(choices, key=lambda c: c.start)


REPEAT_WINDOW_SECONDS = 15.
BEAT_SYNC_SECONDS = 2 / 30  # a cut or music beat this close to the onset lands on it


@dataclass(frozen=True)
class BeatEvidence:
    """Timing evidence around one candidate (seconds; distances are inf when absent)."""

    heavy: bool = False  # contains an accent word
    median_duration: float = 0.  # the speaker's median word length
    pause_after: float = 0.
    cut_distance: float = float("inf")  # nearest scene cut to the onset
    music_distance: float = float("inf")  # nearest music beat (prosody.music_beats) to the onset
    repeated: bool = False  # the same word was a candidate in the last REPEAT_WINDOW_SECONDS


def beat_score(words, evidence: BeatEvidence) -> float:
    """How strongly the timing marks ``words`` as a spoken beat (higher is stronger).

    +3 for a heavy (accent) word; +0..2 as it is drawn out beyond the median
    word length; +1 for a pause of 0.25 s or more after it; +1 when it ends a
    sentence (+0.5 more for "!"); +1 when the edit cuts, and +1 when a music
    beat hits, within ``BEAT_SYNC_SECONDS`` of its onset; -2 when repeated.
    """
    duration = words[-1].end - words[0].start
    median = evidence.median_duration
    stretch = min(2., max(0., duration / median - 1.)) if median > 0 else 0.
    last = words[-1].text.strip().rstrip("\"'”’")
    return round((3. if evidence.heavy else 0.) + stretch + (1. if evidence.pause_after >= .25 else 0.)
                 + (1. if last.endswith((".", "?", "!", "…")) else 0.) + (.5 if last.endswith("!") else 0.)
                 + (1. if evidence.cut_distance <= BEAT_SYNC_SECONDS else 0.)
                 + (1. if evidence.music_distance <= BEAT_SYNC_SECONDS else 0.)
                 - (2. if evidence.repeated else 0.), 3)


_SENTENCE_END = (".", "?", "!", "…")
LEAD_IN_GROUP_WORDS = 4
# Shortest time a group's last word is on screen before the next group replaces
# it; a later word joins the next group instead ("to" timed 10 ms before "me,").
# Two frames: across the sealed Skyline and Horizon plans of 2026-11-12, flashes
# lasted 0.01-0.06 s and ordinary fast speech 0.10 s or more.
MIN_WORD_SHOW_SECONDS = .08


def _group_size(texts: list[str]) -> int:
    """Words in the next group: up to ``LEAD_IN_GROUP_WORDS``, ending after a sentence end."""
    count = 0
    for count, text in enumerate(texts[:LEAD_IN_GROUP_WORDS], 1):
        if text.strip().endswith(_SENTENCE_END):
            break
    return count


def lead_in_split(texts: list[str]) -> tuple[int, int]:
    """(lead-in, big) word counts of the next group, as in VEED's lime words
    (montage and podcast): up to four words, ending after a sentence end;
    the last two big when there are three or more, else the last one ("We got"
    + "ONE SHOT", "has" + "A NEGATIVE", "You" + "KNOW", "CONNOTATION.")."""
    count = _group_size(texts)
    big = 2 if count >= 3 else min(count, 1)
    return count - big, big


def trailing_split(texts: list[str]) -> tuple[int, int]:
    """(big, small) word counts of the next group, as in VEED's yellow serif
    words (montage): up to four words, ending after a sentence end; the first
    two big when there are three or more, else the first one ("We got" +
    "one shot", "the crazy" + "one?", "wildest" + "dreams?", "Good.")."""
    count = _group_size(texts)
    big = 2 if count >= 3 else min(count, 1)
    return big, count - big


def _lead_in_card(ci, words, start, end, card: BackgroundCardStyle, down: bool = False,
                  last_word_big: bool = False) -> CardChoice:
    if down:
        head, lead = [], words
    elif card.lead_in.trailing:
        big_count, _ = trailing_split([w.text for w in words])
        head, lead = words[:big_count], words[big_count:]
    else:
        lead_count, _ = lead_in_split([w.text for w in words])
        if last_word_big:
            lead_count = len(words) - 1
        lead, head = words[:lead_count], words[lead_count:]
    onsets = [min(end, max(start, w.start)) for w in head]
    lead_onsets = [min(end, max(start, w.start)) for w in lead]
    if lead_onsets and (down or not card.lead_in.trailing):
        lead_onsets[0] = start
    else:
        onsets[0] = start
    return CardChoice(ci, _cased(" ".join(w.text.strip() for w in head), card), start, end, tuple(onsets),
                      tuple((w.text.strip(), t) for w, t in zip(lead, lead_onsets)))


@dataclass(frozen=True)
class CardGeometry:
    font_px: int
    words: tuple[tuple[str, int], ...]  # (word, text slot centre, renderer convention)
    baseline: int
    card: tuple[int, int, int, int]  # x0, y0, x1, y1
    baselines: tuple[int, ...] = ()  # per word on multi-line cards; empty: all on ``baseline``
    scale_x: float = 1.  # horizontal stretch of every word (``CardLayout.stretch_to_width``)
    picture: tuple[int, int] | None = None  # (top, bottom) rows the type hangs from; None: the frame


def head_line(head_top: float | None, video, card: BackgroundCardStyle) -> tuple[float, float] | None:
    """(height cap, card top) as shares of the frame height for a head-anchored
    card, or None to keep the fixed anchor.

    The tallest card ends ``head_tuck_share`` of its height below the head top,
    so at most that bottom share can go behind the person; shorter cards start
    at the same top and end higher. Too little headroom above the person (under
    half the usual cap) keeps the fixed anchor.
    """
    layout = card.layout
    if head_top is None or layout.head_tuck_share is None:
        return None
    if layout.landscape_left_ratio is not None and video.width >= video.height:
        return None
    portrait = video.height > video.width
    cap = layout.portrait_max_height_ratio if portrait else layout.max_height_ratio
    tuck = layout.head_tuck_share
    cap = min(cap, (head_top - layout.top_margin_ratio) / (1 - tuck))
    if cap < .5 * (layout.portrait_max_height_ratio if portrait else layout.max_height_ratio):
        return None
    return cap, head_top - (1 - tuck) * cap


def shot_head_tops(analyses) -> list[tuple[float, float | None]]:
    """(shot start, median top of the person as a share of the height, or None)
    per shot, so every card in a shot shares one line."""
    import numpy as np
    shots: list[list] = []
    for analysis in sorted(analyses, key=lambda a: a.timestamp):
        if analysis.scene_cut or not shots:
            shots.append([])
        shots[-1].append(analysis)
    result = []
    for shot in shots:
        tops = []
        for analysis in shot:
            person = None if analysis.person_map is None else np.asarray(analysis.person_map)
            if person is None or not person.size:
                continue
            maximum = 255. if np.issubdtype(person.dtype, np.integer) else 1.
            rows = np.flatnonzero((person >= maximum * .5).any(axis=1))
            if rows.size:
                tops.append(rows[0] / analysis.map_height)
        # A person in at most half the shot's samples is no line to hold.
        top = float(np.median(tops)) if tops and len(tops) * 2 > len(shot) else None
        result.append((shot[0].timestamp, top))
    return result


def picture_band(analyses, video) -> tuple[int, int]:
    """(top, bottom) rows of the picture in the frame, without letterbox bars.

    A bar row is dark (``LETTERBOX_MAX``) in every analysed frame; only bars
    touching the top or bottom edge count. Without analyses, or with no bars,
    the picture is the whole frame."""
    import numpy as np
    from magic_hour_subtitles._3_creative.palette.scene_accent import LETTERBOX_MAX
    maps = [np.asarray(m) for a in analyses
            if (m := a.text_gray_map if a.text_gray_map is not None else a.gray_map) is not None]
    maps = [m for m in maps if m.ndim == 2 and m.size]
    if not maps or len({m.shape for m in maps}) != 1:
        return 0, video.height
    lit = np.flatnonzero(np.max([m.max(axis=1) for m in maps], axis=0) > LETTERBOX_MAX)
    if not lit.size:
        return 0, video.height
    rows = maps[0].shape[0]
    return round(lit[0] * video.height / rows), round((lit[-1] + 1) * video.height / rows)


def _word_cover(text, slot, start, end, geometry, video, analyses, card) -> float:
    """Median share of a big word's ink box the person hides while it shows."""
    import numpy as np
    from magic_hour_subtitles._3_creative.typography.typography import measure_text
    run = measure_text(card_font_path(card), geometry.font_px, text, card.tracking_em)
    left = slot - (min(0, run.bbox[0]) + max(run.advance, run.bbox[2])) / 2 + run.bbox[0]
    right = left + run.bbox[2] - run.bbox[0]
    top, bottom = geometry.baseline + run.bbox[1], geometry.baseline + run.bbox[3]
    samples = ([a for a in analyses if start <= a.timestamp < end]
               or [min(analyses, key=lambda a: abs(a.timestamp - start))])
    shares = []
    for analysis in samples:
        person = None if analysis.person_map is None else np.asarray(analysis.person_map)
        if person is None or not person.size:
            continue
        x_scale, y_scale = analysis.map_width / video.width, analysis.map_height / video.height
        patch = person[max(0, int(top * y_scale)):ceil(bottom * y_scale),
                       max(0, int(left * x_scale)):ceil(right * x_scale)]
        maximum = 255. if np.issubdtype(person.dtype, np.integer) else 1.
        if patch.size:
            shares.append(float((patch >= maximum * .5).mean()))
    return float(np.median(shares)) if shares else 0.


def _fits_on_top(words, end, video, analyses, card: BackgroundCardStyle, picture) -> bool:
    """Whether big ``words`` can show fully on top: large enough, and not lost behind the person."""
    text = _cased(" ".join(w.text.strip() for w in words), card)
    geometry = fit_card(text, video, card, None, picture)
    if card.layout.min_font_ratio is not None and geometry.font_px < video.width * card.layout.min_font_ratio:
        return False
    if not analyses or not card.behind or card.max_word_cover is None:
        return True
    return all(_word_cover(placed, slot, word.start, end, geometry, video, analyses, card) <= card.max_word_cover
               for (placed, slot), word in zip(geometry.words, words))


def _head_top_at(time: float, tops: list[tuple[float, float | None]]) -> float | None:
    current = tops[0][1] if tops else None
    for start, top in tops:
        if start <= time + 1e-6:
            current = top
    return current


def fit_card(text, video, card: BackgroundCardStyle, head_top: float | None = None,
             picture: tuple[int, int] | None = None) -> CardGeometry:
    """Text spans the card width; the card height follows the type, capped.

    ``head_top`` (share of the height) places the card from the person's head
    (``head_line``) instead of the fixed anchor; ``picture`` (``picture_band``)
    is the edge ``CardLayout.picture_rise_ratio`` type hangs from."""
    layout = card.layout
    if layout.picture_rise_ratio is not None:
        if not text:  # every word of the group is on the small line
            return CardGeometry(0, (), 0, (0, 0, 0, 0), picture=picture or (0, video.height))
        return _fit_hanging(text, video, card, picture or (0, video.height))
    if layout.max_lines > 1:
        return _fit_lines(text, video, card, head_top)
    portrait = video.height > video.width
    max_height = layout.portrait_max_height_ratio if portrait else layout.max_height_ratio
    anchor = layout.portrait_anchor_ratio if portrait else layout.anchor_ratio
    headed = head_line(head_top, video, card)
    if headed is not None:
        max_height = headed[0]
    path = card_font_path(card)
    _, bbox = _card_line(path, 1000, text, card.tracking_em, layout.word_space_em)
    ink_w, ink_h = (bbox[2] - bbox[0]) / 1000, (bbox[3] - bbox[1]) / 1000
    left, room = layout.column(video)
    size = min(video.width * room / (ink_w + 2 * layout.pad_x_em),
               video.height * max_height / (ink_h * layout.ink_fill))
    size = max(8, int(size))
    runs, bbox = _card_line(path, size, text, card.tracking_em, layout.word_space_em)
    pad = ceil(size * layout.pad_x_em)
    width = round(bbox[2] - bbox[0]) + 2 * pad
    height = round((bbox[3] - bbox[1]) * layout.ink_fill)
    if layout.align == "left":
        x0 = round(video.width * left)
    else:
        x0 = round((video.width - width) / 2)
    y0 = (round(video.height * headed[1]) if headed is not None
          else round(video.height * anchor - layout.anchor_share * height))
    # Ink centred vertically in the card.
    baseline = round(y0 + height / 2 - (bbox[1] + bbox[3]) / 2)
    origin = x0 + pad - bbox[0]
    words = tuple((word, _word_slot(origin, x, run)) for word, run, x in runs)
    stretch = max(1., video.width * layout.max_width_ratio / width) if layout.stretch_to_width else 1.
    if stretch > 1.:
        centre = x0 + width / 2
        words = tuple((word, round(centre + (slot - centre) * stretch)) for word, slot in words)
        x0, width = round(centre - width * stretch / 2), round(width * stretch)
    return CardGeometry(size, words, baseline, (x0, y0, x0 + width, y0 + height), scale_x=stretch)


# Hanging type's descenders end at least this share of the height, plus this
# share of the font size (the approval check's effect padding), above the
# frame's bottom.
HANGING_BOTTOM_MARGIN_RATIO = .02
HANGING_BOTTOM_PAD_EM = .15


def _fit_hanging(text, video, card: BackgroundCardStyle, picture: tuple[int, int]) -> CardGeometry:
    """One line spanning the column, its ascender line ``picture_rise_ratio``
    of the width above the picture (``CardLayout.picture_rise_ratio``).

    The ascender line is the top of an "l", so a group's line and size depend
    only on its full text: words revealed one by one never move."""
    from magic_hour_subtitles._3_creative.typography.typography import measure_text
    layout = card.layout
    path = card_font_path(card)
    ascender = -measure_text(path, 1000, "l", card.tracking_em).bbox[1] / 1000
    descender = measure_text(path, 1000, "p", card.tracking_em).bbox[3] / 1000
    _, bbox = _card_line(path, 1000, text, card.tracking_em, layout.word_space_em)
    left, room = layout.column(video)
    line = max(video.height * layout.top_margin_ratio, picture[0] - video.width * layout.picture_rise_ratio)
    # A very wide, short frame (1280x534): a full-width word's descenders must
    # still end inside the frame, so the room below the line caps the size too.
    below = video.height * (1 - HANGING_BOTTOM_MARGIN_RATIO) - line
    size = max(8, int(min(video.width * room / ((bbox[2] - bbox[0]) / 1000),
                          (picture[1] - picture[0]) * layout.max_height_ratio / ascender,
                          below / (ascender + descender + HANGING_BOTTOM_PAD_EM))))
    baseline = round(line + ascender * size)
    runs, bbox = _card_line(path, size, text, card.tracking_em, layout.word_space_em)
    x0 = round(video.width * left)
    origin = x0 - bbox[0]
    words = tuple((word, _word_slot(origin, x, run)) for word, run, x in runs)
    card_box = (x0, round(baseline + bbox[1]), x0 + round(bbox[2] - bbox[0]), round(baseline + bbox[3]))
    return CardGeometry(size, words, baseline, card_box, picture=picture)


def _word_slot(origin, x, run) -> int:
    """Renderer convention: draw origin = slot - (min(0, bbox0) + max(advance, bbox2)) / 2."""
    return round(origin + x + (min(0, run.bbox[0]) + max(run.advance, run.bbox[2])) / 2)


def _line_splits(count: int, lines: int):
    """Every split of ``count`` words into ``lines`` non-empty runs, as (start, end) pairs."""
    from itertools import combinations
    for cuts in combinations(range(1, count), lines - 1):
        edges = (0, *cuts, count)
        yield list(zip(edges, edges[1:]))


def _fit_lines(text, video, card: BackgroundCardStyle, head_top: float | None) -> CardGeometry:
    """The largest type over one to ``max_lines`` lines; fewer lines win a tie.

    Each line's ink is capped at ``max_height_ratio`` of the height and
    ``max_width_ratio`` of the width; lines are centred, ``line_gap_em``
    apart. With a head top and ``head_offset_ratio`` the block is centred
    that far below the head, else its top sits at the anchor."""
    layout = card.layout
    portrait = video.height > video.width
    line_cap = video.height * (layout.portrait_max_height_ratio if portrait else layout.max_height_ratio)
    path, words = card_font_path(card), text.split()
    best = None
    for count in range(1, min(layout.max_lines, len(words)) + 1):
        for split in _line_splits(len(words), count):
            lines = [" ".join(words[a:b]) for a, b in split]
            boxes = [_card_line(path, 1000, line, card.tracking_em, layout.word_space_em)[1] for line in lines]
            size = min(min(video.width * layout.column(video)[1] / ((b[2] - b[0]) / 1000),
                           line_cap / ((b[3] - b[1]) / 1000)) for b in boxes)
            if best is None or size > best[0] + 1e-6:
                best = (size, lines)
    size = max(8, int(best[0]))
    laid = [_card_line(path, size, line, card.tracking_em, layout.word_space_em) for line in best[1]]
    gap = round(size * layout.line_gap_em)
    total = sum(round(bbox[3] - bbox[1]) for _, bbox in laid) + gap * (len(laid) - 1)
    offset = (layout.portrait_head_offset_ratio if portrait and layout.portrait_head_offset_ratio is not None
              else layout.head_offset_ratio)
    if head_top is not None and offset is not None:
        top = video.height * (head_top + offset) - total / 2
    else:
        top = video.height * (layout.portrait_anchor_ratio if portrait else layout.anchor_ratio)
    y = y0 = max(round(video.height * layout.top_margin_ratio), round(top))
    placed, baselines, left, right = [], [], video.width, 0
    for runs, bbox in laid:
        width = round(bbox[2] - bbox[0])
        x0 = (round(video.width * layout.column(video)[0]) if layout.align == "left"
              else round((video.width - width) / 2))
        origin, baseline = x0 - bbox[0], round(y - bbox[1])
        for word, run, x in runs:
            placed.append((word, _word_slot(origin, x, run)))
            baselines.append(baseline)
        left, right = min(left, x0), max(right, x0 + width)
        y += round(bbox[3] - bbox[1]) + gap
    return CardGeometry(size, tuple(placed), baselines[0], (left, y0, right, y0 + total), tuple(baselines))


def _card_line(path, size, text, tracking_em, word_space_em=None):
    """Words tracked tight, joined by a space tracked once (CSS letter-spacing shrinks it twice).

    Returns (word, run, x offset) per word and the line's ink box.
    """
    from magic_hour_subtitles._3_creative.typography.typography import load_font, measure_text
    space = (load_font(path, size).getlength(" ") + size * tracking_em if word_space_em is None
             else size * word_space_em)
    runs, x = [], 0.
    for word in text.split():
        run = measure_text(path, size, word, tracking_em)
        runs.append((word, run, x))
        x += run.advance + space
    bbox = (min(x + r.bbox[0] for _, r, x in runs), min(r.bbox[1] for _, r, _ in runs),
            max(x + r.bbox[2] for _, r, x in runs), max(r.bbox[3] for _, r, _ in runs))
    return runs, bbox


def _type_band(card: BackgroundCardStyle, size: int) -> tuple[float, float]:
    """(top, bottom) of the type's fixed band: capitals to descenders, whatever the letters."""
    _, bbox = _card_line(card_font_path(card), size, "Hgp", card.tracking_em)
    return bbox[1], bbox[3]


def _landscape_size(text, video, card: BackgroundCardStyle, room: float) -> int:
    """The largest size that fits ``room`` px wide within the card height limit."""
    _, bbox = _card_line(card_font_path(card), 1000, text, card.tracking_em, card.layout.word_space_em)
    top, bottom = _type_band(card, 1000)
    return max(8, int(min(room / ((bbox[2] - bbox[0]) / 1000 + 2 * card.layout.pad_x_em),
                          video.height * card.adaptive.max_card_height_ratio / ((bottom - top) / 1000))))


def _people_in_band(start, end, video, analyses, adaptive: AdaptiveCards) -> tuple[int, float, float]:
    """(people, left edge px, right edge px) in the landscape card band over a block."""
    import numpy as np
    samples = ([a for a in analyses if start <= a.timestamp < end]
               or [min(analyses, key=lambda a: abs(a.timestamp - start))])
    counts, lefts, rights, faces = [], [], [], []
    for analysis in samples:
        if analysis.person_map is None:
            continue
        person = np.asarray(analysis.person_map)
        person = person >= (255. if np.issubdtype(person.dtype, np.integer) else 1.) * .5
        top = int(adaptive.top_line_ratio * analysis.map_height)
        bottom = ceil((adaptive.top_line_ratio + adaptive.max_card_height_ratio) * analysis.map_height)
        occupied = person[top:bottom].mean(axis=0) > adaptive.occupied_share
        scale = video.width / len(occupied)
        runs, begin = [], None
        for column, taken in enumerate([*occupied, False]):
            if taken and begin is None:
                begin = column
            elif not taken and begin is not None:
                if (column - begin) * scale >= adaptive.min_person_width_ratio * video.width:
                    runs.append((begin * scale, column * scale))
                begin = None
        counts.append(len(runs))
        faces.append(len(analysis.face_boxes or ()))
        if runs:
            lefts.append(runs[0][0])
            rights.append(runs[-1][1])
    if not lefts:
        return 0, 0., 0.
    return (max(int(np.median(counts)), 2 if np.median(faces) >= 2 else 0),
            float(np.median(lefts)), float(np.median(rights)))


_ALPHABET = "abcdefghijklmnopqrstuvwxyz"


@dataclass(frozen=True)
class _CardLane:
    side: str  # "left", "right" or "centre"
    edge: float  # the person's edge the card reaches to, px
    room: float  # px the card may span


def _shot_at(time: float, analyses) -> int:
    """The shot on screen at ``time``: the number of analysed cuts at or before it."""
    return sum(a.scene_cut and a.timestamp <= time + 1e-6 for a in analyses)


def _split_at_cuts(choices, analyses) -> list[CardChoice]:
    """Cards still showing at a cut become one card on each side of it."""
    cuts = [a.timestamp for a in analyses if a.scene_cut]
    pieces = []
    for choice in choices:
        times = [choice.start, *(t for t in cuts if choice.start + 1e-6 < t < choice.end - 1e-6), choice.end]
        pieces += [replace(choice, start=start, end=end) for start, end in zip(times, times[1:])]
    return pieces


def _card_lanes(choices, video, analyses, card: BackgroundCardStyle) -> dict[int, _CardLane]:
    """Per shot, one lane for all its cards: opposite one person, else centred.

    Founder review 2026-11-17: a card may move at a cut, never within a shot,
    so the people are measured over the whole shot's caption time."""
    adaptive = card.adaptive
    centred = _CardLane("centre", video.width / 2, video.width * card.layout.max_width_ratio)
    spans: dict[int, list[float]] = {}
    for choice in choices:
        span = spans.setdefault(_shot_at(choice.start, analyses), [choice.start, choice.end])
        span[0], span[1] = min(span[0], choice.start), max(span[1], choice.end)
    shot_lanes = {}
    for shot, (start, end) in spans.items():
        lane = centred
        people, left, right = _people_in_band(start, end, video, analyses, adaptive) if analyses else (0, 0., 0.)
        if people == 1:
            side = "left" if (left + right) / 2 >= video.width / 2 else "right"
            edge = left if side == "left" else right
            margin = adaptive.edge_margin_ratio * video.width
            room = edge - margin if side == "left" else video.width - margin - edge
            if room >= adaptive.min_side_room_ratio * video.width:
                lane = _CardLane(side, edge, min(room, centred.room))
        shot_lanes[shot] = lane
    return shot_lanes


def _landscape_card(text, video, card: BackgroundCardStyle, size: int, lane: _CardLane) -> CardGeometry:
    """One line on the fixed top line, reaching about one letter into the person."""
    adaptive = card.adaptive
    runs, bbox = _card_line(card_font_path(card), size, text, card.tracking_em, card.layout.word_space_em)
    top, bottom = _type_band(card, size)
    pad = ceil(size * card.layout.pad_x_em)
    width = round(bbox[2] - bbox[0]) + 2 * pad
    # The average letter of the alphabet, not of this word, so a lane's
    # anchored edge stays put from word to word within a shot.
    _, alphabet = _card_line(card_font_path(card), size, _ALPHABET, card.tracking_em)
    cut = adaptive.cut_letters * (alphabet[2] - alphabet[0]) / len(_ALPHABET)
    x0 = (round(lane.edge + cut) - width if lane.side == "left"
          else round(lane.edge - cut) if lane.side == "right"
          else round((video.width - width) / 2))
    margin = round(adaptive.edge_margin_ratio * video.width)
    x0 = max(margin, min(video.width - margin - width, x0))
    y0 = round(video.height * adaptive.top_line_ratio)
    origin = x0 + pad - bbox[0]
    return CardGeometry(size, tuple((word, _word_slot(origin, x, run)) for word, run, x in runs), round(y0 - top),
                        (x0, y0, x0 + width, y0 + round(bottom - top)))


# Room above the head for less than this share of a card's usual height counts
# as no room when the card has a crowded position.
CROWDED_MIN_SHARE = .5


def _portrait_card(text, video, card: BackgroundCardStyle, head_top: float | None) -> CardGeometry:
    """Up to two balanced lines, the head cutting the bottom of the card a little."""
    layout, adaptive = card.layout, card.adaptive
    lines = 1 if len(text.split()) < 2 else 2
    room = head_top - layout.top_margin_ratio if head_top is not None else lines * layout.portrait_max_height_ratio
    line_cap = min(layout.portrait_max_height_ratio, room / (1.15 * lines))
    # A head with only a little room above it would squeeze the card into a
    # sliver ("as" at 5% of the height after a cut, 2026-11-30): with a crowded
    # position the card keeps its size and goes high instead.
    crowded = (adaptive.crowded_top_ratio is not None
               and line_cap < CROWDED_MIN_SHARE * layout.portrait_max_height_ratio)
    if line_cap < .04 or crowded:
        if adaptive.crowded_top_ratio is not None:
            high = replace(layout, portrait_anchor_ratio=adaptive.crowded_top_ratio, anchor_share=0.)
            return fit_card(text, video, replace(card, layout=high), None)
        return fit_card(text, video, card, head_top)
    two = replace(card, layout=replace(layout, max_lines=2, portrait_max_height_ratio=line_cap))
    geometry = _fit_lines(text, video, two, None)
    x0, y0, x1, y1 = geometry.card
    pad = round(geometry.font_px * .08)
    height = y1 - y0 + 2 * pad
    top = (round(head_top * video.height + adaptive.portrait_tuck_share * height) - height if head_top is not None
           else round(video.height * layout.portrait_anchor_ratio - layout.anchor_share * height))
    top = max(round(video.height * layout.top_margin_ratio), top)
    shift = top + pad - y0
    return replace(geometry, baseline=geometry.baseline + shift, baselines=tuple(b + shift for b in geometry.baselines),
                   card=(x0 - pad, top, x1 + pad, top + height))


def _adapted_cards(choices, video, analyses, card: BackgroundCardStyle):
    """(cards, place(choice, head top) -> geometry, side per card)."""
    adaptive = card.adaptive
    analyses = sorted(analyses, key=lambda a: a.timestamp)
    if video.height > video.width:
        return choices, (lambda choice, head_top: _portrait_card(choice.text, video, card, head_top)), {}
    choices = _split_at_cuts(choices, analyses)
    lanes = _card_lanes(choices, video, analyses, card)
    sizes: dict[int, int] = {}
    for choice in choices:  # every card of a shot shares its smallest size
        shot = _shot_at(choice.start, analyses)
        own = _landscape_size(choice.text, video, card, lanes[shot].room)
        sizes[shot] = min(sizes.get(shot, own), own)
    floor = max(8, round(adaptive.min_font_height_ratio * video.height))

    def place(choice, _):
        shot = _shot_at(choice.start, analyses)
        return _landscape_card(choice.text, video, card, max(floor, sizes[shot]), lanes[shot])
    return choices, place, {choice: lanes[_shot_at(choice.start, analyses)].side for choice in choices}


def plan_keyword_cards(states, plans, video, analyses, style, card: BackgroundCardStyle = BILLBOARD,
                       music_beats=()):
    """Put every caption on cards behind the speaker; return states, compositor, records.

    ``music_beats`` (s) feed ``beat_score`` when the headlines rank by it."""
    from bisect import bisect_right
    from magic_hour_subtitles._3_creative.placement.occlusion_policy import MAX_DROPOUT_FRAMES
    tops = shot_head_tops(analyses)
    picture = picture_band(analyses, video) if card.layout.picture_rise_ratio is not None else None
    fits = None
    if card.lead_in is not None and (card.lead_in.trailing or card.layout.min_font_ratio is not None):
        def fits(words, end):
            return _fits_on_top(words, end, video, analyses, card, picture)
    choices = (pick_headlines(plans, states, card, analyses, music_beats) if card.headlines
               else choose_cards(plans, states, card, fits))
    place, sides = None, {}
    if card.adaptive is not None and (video.height > video.width or card.adaptive.landscape):
        choices, place, sides = _adapted_cards(choices, video, analyses, card)
    # One place only: a carded block's caption words are replaced by its cards
    # (every block, unless the style picks headlines).
    starts = [plan.caption.start - 1e-6 for plan in plans]
    carded = {choice.caption_index for choice in choices}
    emptied = [replace(state, rendered_words=[], visual_style=None)
               if not card.headlines or bisect_right(starts, state.start) - 1 in carded else state
               for state in states]
    if card.fit_caption_width:
        strip = bool(card.headlines and card.headlines.strip_punctuation)
        emptied = [_fit_caption_words(state, style, video, card.layout.max_width_ratio, strip)
                   for state in emptied]
    fps = min(30., max(1., video.fps))
    # With video analysis the card goes behind the speaker, matted per frame.
    behind = bool(analyses) and card.behind
    cards, records = [], []
    for choice in choices:
        head_top = _head_top_at(choice.start, tops)
        geometry = place(choice, head_top) if place else fit_card(choice.text, video, card, head_top, picture)
        cards.append((choice, geometry, behind))
        record = dict(text=choice.text, caption_index=choice.caption_index,
            start=round(choice.start, 3), end=round(choice.end, 3), font_px=geometry.font_px,
            card=list(geometry.card), mode="BEHIND_SUBJECT" if behind else "FOREGROUND")
        if head_top is not None and (card.layout.head_offset_ratio is not None
                                     or head_line(head_top, video, card) is not None):
            record["head_top"] = round(head_top, 4)
        if choice in sides:
            record["side"] = sides[choice]
        if choice.lead:
            record["lead"] = " ".join(text for text, _ in choice.lead)
        if geometry.picture is not None:
            record["picture"] = list(geometry.picture)
        if card.headlines and card.headlines.beat_scoring:
            record["beat_score"] = choice.score
        records.append(record)
    chins = shot_chin_lines(analyses)
    cards = _big_words_above_heads(cards, tops, chins, video, card)
    for record, (_choice, geometry, _behind) in zip(records, cards):
        record["card"], record["font_px"] = list(geometry.card), geometry.font_px
    under = _small_line_baselines(cards, tops, chins, video, card)
    result, blocks = _splice_cards(emptied, cards, card, style, video, fps, under)
    compositor = dict(behind_subject=any(b["mode"] == "BEHIND_SUBJECT" for b in blocks),
        headline_blocks=tuple(blocks),
        frame_analyses=[replace(f, foreground_map=f.person_map, clutter_map=None, motion_map=None,
            gray_map=None, text_gray_map=None, chroma=None, face_map=None, face_boxes=(),
            face_directions=(), product_map=None, product_boxes=()) for f in analyses],
        headline_mask_max_dropout_frames=MAX_DROPOUT_FRAMES, dense_person_matte=behind,
        person_matte_backend=card.matte_backend)
    return result, compositor, records


def _fit_caption_words(state, style, video, width_ratio: float, strip_punctuation: bool = False):
    """``state`` with each word wider than ``width_ratio`` of the frame scaled down to it
    and centred (edge punctuation dropped when ``strip_punctuation``)."""
    max_width = video.width * width_ratio
    from magic_hour_subtitles._3_creative.typography.typography import measure_word
    words = []
    for word in state.rendered_words:
        if strip_punctuation and word.text.strip(_PUNCT):
            word = replace(word, text=word.text.strip(_PUNCT))
        shown = word.text.upper() if style.uppercase else word.text
        run = measure_word(style, shown, word.font_role, word.scale, word.resolved_font_path)
        width = run.bbox[2] - run.bbox[0]
        words.append(replace(word, scale=word.scale * max_width / width, x=round(video.width / 2))
                     if width > max_width else word)
    return replace(state, rendered_words=words)


def fit_lead_in(choice: CardChoice, geometry: CardGeometry, video, card: BackgroundCardStyle):
    """(word, slot x, font px) per lead-in word: left-aligned with the big type
    above its ink or, when trailing, the whole line centred on the frame."""
    from magic_hour_subtitles._3_creative.typography.typography import FONT_REGISTRY, load_font, measure_text
    lead = card.lead_in
    path = str(FONT_REGISTRY[lead.font_key].path)
    texts = [text for text, _ in choice.lead]
    size = lead.font_px(video)
    room = video.width * card.layout.column(video)[1]

    def layout(px):
        space = (load_font(path, px).getlength(" ") + px * card.tracking_em if lead.word_space_em is None
                 else px * lead.word_space_em)
        runs, x = [], 0.
        for text in texts:
            run = measure_text(path, px, text, card.tracking_em)
            runs.append((text, run, x))
            x += run.advance + space
        return runs, max(x + run.bbox[2] for _, run, x in runs) - min(x + run.bbox[0] for _, run, x in runs)

    # Lead-in lines keep a margin on both sides of the frame: the approval
    # check pads every word by its glow, which grows with the font (about half
    # an em on a 4K portrait).
    def margin(px):
        return max(video.width * LEAD_IN_EDGE_MARGIN_RATIO, LEAD_IN_EDGE_MARGIN_EM * px)
    runs, width = layout(size)
    if width > min(room, video.width - 2 * margin(size)):
        size = max(8, int(size * min(room, video.width - 2 * margin(size)) / width))
        runs, width = layout(size)
    origin = ((video.width - width) / 2 - min(x + run.bbox[0] for _, run, x in runs) if lead.trailing
              else geometry.card[0] - runs[0][1].bbox[0])
    # A card in a right-hand lane starts far right: a long lead-in line moves
    # left so it still ends inside the frame, but never past the left margin.
    left, right = margin(size), video.width - margin(size)
    ink_left = origin + min(x + run.bbox[0] for _, run, x in runs)
    ink_right = origin + max(x + run.bbox[2] for _, run, x in runs)
    if ink_right > right:
        origin -= min(ink_right - right, max(0., ink_left - left))
    elif ink_left < left:
        origin += left - ink_left
    return [(text, _word_slot(origin, x, run), size) for text, run, x in runs]


# Lead-in lines keep this share of the width, and at least this share of their
# font size, clear of each frame edge.
LEAD_IN_EDGE_MARGIN_RATIO = .05
LEAD_IN_EDGE_MARGIN_EM = .5


def _card_words(choice: CardChoice, geometry: CardGeometry, card: BackgroundCardStyle,
                font_size: int, video=None, small_baseline: int | None = None) -> list[RenderedWord]:
    """Big words, then lead-in words."""
    baselines = geometry.baselines or (geometry.baseline,) * len(geometry.words)
    words = [RenderedWord(text=text, x=x, y=y, scale=geometry.font_px / font_size,
        font_role=FontRole.HIGHLIGHT, asr_start=choice.start, asr_end=choice.end,
        raw_start=choice.start, raw_end=choice.end, aligned_start=choice.start,
        aligned_end=choice.end, visual_reveal_time=choice.start,
        resolved_font_path=card_font_path(card), resolved_color=choice.color or card.text_color,
        resolved_weight_boost=round(card.weight_boost_em * geometry.font_px),
        opacity=card.text_opacity, scale_x=geometry.scale_x)
        for (text, x), y in zip(geometry.words, baselines)]
    if choice.lead:
        from magic_hour_subtitles._3_creative.typography.typography import FONT_REGISTRY
        lead = card.lead_in
        if lead.trailing and small_baseline is not None:
            baseline = small_baseline
        elif lead.trailing:
            from magic_hour_subtitles._3_creative.typography.typography import measure_text
            bottom = (geometry.picture or (0, video.height))[1]
            # The small line's descenders and effect padding stay inside a
            # short frame too (1280x534: "People" reached 3 px below it).
            px = fit_lead_in(choice, geometry, video, card)[0][2]
            drop = measure_text(str(FONT_REGISTRY[lead.font_key].path), px, "p", card.tracking_em).bbox[3]
            baseline = min(bottom + round(video.width * lead.gap_ratio),
                           video.height - round(video.height * lead.bottom_margin_ratio),
                           video.height - round(drop + HANGING_BOTTOM_PAD_EM * px))
        else:
            baseline = geometry.card[1] - round(video.height * lead.ratios(video)[1])
        path = str(FONT_REGISTRY[lead.font_key].path)
        words += [RenderedWord(text=text, x=x, y=baseline, scale=px / font_size,
            font_role=FontRole.HIGHLIGHT, asr_start=onset, asr_end=choice.end,
            raw_start=onset, raw_end=choice.end, aligned_start=onset,
            aligned_end=choice.end, visual_reveal_time=onset,
            resolved_font_path=path, resolved_color=card.lead_in.color)
            for (text, x, px), (_, onset) in zip(fit_lead_in(choice, geometry, video, card), choice.lead)]
    return words


# A picture band this close to the frame height has no letterbox bars.
FULL_FRAME_PICTURE_SHARE = .9
# Gap between the big words' ink and the small line's ascenders, in em of the small size.
UNDER_BIG_WORDS_GAP_EM = .3
# Clear space (em of the small size) kept between that line's descenders and
# the top of the person's head.
UNDER_BIG_WORDS_HEAD_GAP_EM = .3
# Big words above a head on full-frame portrait (Billboard/Skyline style):
# top edge (share of the height) and the most of their ink the head may cover.
ABOVE_HEAD_TOP_RATIO = .03
ABOVE_HEAD_TUCK_SHARE = .25
# Soft dark halo behind a small line moved onto the person.
OVER_PERSON_SHADOW_ALPHA = 170
OVER_PERSON_SHADOW_BLUR_EM = .12


def _big_words_above_heads(cards, tops, chins, video, card: BackgroundCardStyle):
    """Full-frame portrait shots with a face: big words fitted above the head.

    Like Billboard and Skyline with a high head, the big words go to the top
    edge and only their bottom ``ABOVE_HEAD_TUCK_SHARE`` may pass behind the
    head; they shrink just enough for that, never grow. Other cards unchanged.
    """
    from bisect import bisect_right
    from magic_hour_subtitles._3_creative.typography.typography import measure_text
    if card.lead_in is None or not card.lead_in.trailing or card.layout.picture_rise_ratio is None:
        return cards
    starts, chin_starts = [s for s, _ in tops], [s for s, _ in chins]
    path = card_font_path(card)
    ascender = -measure_text(path, 1000, "l", card.tracking_em).bbox[1] / 1000
    descender = measure_text(path, 1000, "p", card.tracking_em).bbox[3] / 1000
    result = []
    for choice, geometry, behind in cards:
        head = tops[max(0, bisect_right(starts, choice.start) - 1)][1] if tops else None
        chin = chins[max(0, bisect_right(chin_starts, choice.start) - 1)][1] if chins else None
        if head is None or chin is None or not geometry.words or not _full_frame_portrait(geometry, video):
            result.append((choice, geometry, behind))
            continue
        top = round(video.height * ABOVE_HEAD_TOP_RATIO)
        # Ink height h with its top at ``top`` and at most a tuck share below the head.
        room = (head * video.height - top) / (1 - ABOVE_HEAD_TUCK_SHARE)
        size = min(geometry.font_px, int(room / (ascender + descender)))
        if size < 8:
            result.append((choice, geometry, behind))
            continue
        layout = card.layout
        runs, bbox = _card_line(path, size, choice.text, card.tracking_em, layout.word_space_em)
        left, _ = layout.column(video)
        x0 = round(video.width * left)
        baseline = round(top + ascender * size)
        words = tuple((word, _word_slot(x0 - bbox[0], x, run)) for word, run, x in runs)
        box = (x0, round(baseline + bbox[1]), x0 + round(bbox[2] - bbox[0]), round(baseline + bbox[3]))
        result.append((choice, replace(geometry, font_px=size, words=words, baseline=baseline, card=box,
                                       baselines=()), behind))
    return result


def shot_chin_lines(analyses) -> list[tuple[float, float | None]]:
    """(shot start, median bottom of the largest confident face as a share of
    the height, or None) per shot."""
    import numpy as np
    shots: list[list] = []
    for analysis in sorted(analyses, key=lambda a: a.timestamp):
        if analysis.scene_cut or not shots:
            shots.append([])
        shots[-1].append(analysis)
    result = []
    for shot in shots:
        bottoms = []
        for analysis in shot:
            faces = [d.box for d in getattr(analysis, "face_directions", ()) if d.confidence >= .7]
            if faces:
                bottoms.append(max(faces, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))[3])
        result.append((shot[0].timestamp, float(np.median(bottoms)) if bottoms and len(bottoms) * 2 > len(shot)
                       else None))
    return result


def _small_line_baselines(cards, tops, chins, video, card: BackgroundCardStyle) -> dict:
    """id(choice) -> baseline of its small line on full-frame portrait.

    Per shot, the big words always staying at the top: with a face, the small
    line goes just below the chin (the shot's median face bottom), never on
    the face; with no face, just under the big words when every group's small
    line there clears the person's head; otherwise the reference line under
    the picture (absent from the result).
    """
    from bisect import bisect_right
    from magic_hour_subtitles._3_creative.typography.typography import FONT_REGISTRY, measure_text
    lead = card.lead_in
    if lead is None or not lead.trailing or video is None:
        return {}
    path = str(FONT_REGISTRY[lead.font_key].path)
    starts = [start for start, _ in tops]
    chin_starts = [start for start, _ in chins]
    shots: dict[int, list] = {}
    for choice, geometry, _behind in cards:
        if choice.lead and _full_frame_portrait(geometry, video):
            shots.setdefault(max(0, bisect_right(starts, choice.start) - 1), []).append((choice, geometry))
    result = {}
    for shot, members in shots.items():
        head = tops[shot][1] if tops else None
        sizes = {id(c): fit_lead_in(c, g, video, card)[0][2] for c, g in members}
        px = max(sizes.values())
        ascender = -measure_text(path, px, "l", card.tracking_em).bbox[1]
        chin = chins[max(0, bisect_right(chin_starts, members[0][0].start) - 1)][1] if chins else None
        if chin is not None:
            # A face: the big words stay at the top; the small line goes just
            # below the chin (Rahul 2026-12-01), never on the face.
            baseline = round(chin * video.height + UNDER_BIG_WORDS_GAP_EM * px + ascender)
            result.update({id(c): baseline for c, _ in members})
            continue

        def clear(choice, geometry):
            if head is None:
                return True
            size = sizes[id(choice)]
            bottom = _under_big_words(choice, geometry, video, card) + measure_text(path, size, "p", card.tracking_em).bbox[3]
            return bottom + UNDER_BIG_WORDS_HEAD_GAP_EM * size <= head * video.height

        if all(clear(c, g) for c, g in members):
            result.update({id(c): _under_big_words(c, g, video, card) for c, g in members})
    return result

def _full_frame_portrait(geometry: CardGeometry, video) -> bool:
    """A portrait frame whose picture fills it: no bars to hang type from.

    VEED's reference is letterboxed, so its big words and small line sit close
    to the picture's edges; on full-frame portrait those edges are the top and
    bottom of the screen and the eye jumps between them (founder 2026-11-28)."""
    top, bottom = geometry.picture or (0, video.height)
    return video.height > video.width and bottom - top >= FULL_FRAME_PICTURE_SHARE * video.height


def _under_big_words(choice: CardChoice, geometry: CardGeometry, video, card: BackgroundCardStyle) -> int:
    """Baseline of a trailing small line set just under the group's big words
    (where the big words would hang when the group has none)."""
    from magic_hour_subtitles._3_creative.typography.typography import FONT_REGISTRY, measure_text
    lead = card.lead_in
    px = fit_lead_in(choice, geometry, video, card)[0][2]
    ascender = -measure_text(str(FONT_REGISTRY[lead.font_key].path), px, "l", card.tracking_em).bbox[1]
    if geometry.words:
        top = geometry.card[3]
    else:
        top = max(video.height * card.layout.top_margin_ratio,
                  (geometry.picture or (0, video.height))[0] - video.width * card.layout.picture_rise_ratio)
        return round(top + ascender)
    return round(top + UNDER_BIG_WORDS_GAP_EM * px + ascender)


def _settle_frames(choice, geometry, fps, motion: CardMotion):
    """(start, end, None, shown) segments; shown maps word index (big words,
    then lead-in) to its (opacity, y offset px), (1, 0) once in place.

    A blur-in read as flashing in founder review, so the word only moves and
    fades: linearly over ``fade_share`` of the move, so from 24 fps up no
    frame's opacity step exceeds 0.4."""
    frame = 1 / max(1., fps)
    steps = max(1, ceil(motion.settle_seconds * fps - 1e-6))
    offset = motion.settle_em * geometry.font_px
    onsets = [*choice.onsets, *(t for _, t in choice.lead)]
    big = len(choice.onsets)
    cuts = {choice.start, choice.end, *onsets}
    cuts |= {t + j * frame for t in choice.onsets for j in range(1, steps)}
    cuts = sorted(t for t in cuts if choice.start <= t <= choice.end)
    segments = []
    for a, b in zip(cuts, cuts[1:]):
        if b - a <= 1e-6:
            continue
        shown = {}
        for index, onset in enumerate(onsets):
            if onset > a + 1e-6:
                continue
            step = int((a - onset) / frame + 1e-6)
            time = min(1., (step + 1) / steps) if index < big else 1.
            opacity = min(1., time / motion.fade_share) if motion.fade_share > 0 else 1.
            shown[index] = (round(opacity, 3), round(offset * (1 - time) ** 3))
        segments.append((a, b, None, shown))
    return segments


def _dim_frames(choice, motion: CardMotion):
    """(start, end, None, shown) segments: every word from the card's start,
    at ``dim_opacity`` until its onset, then full."""
    cuts = sorted({choice.start, choice.end, *(t for t in choice.onsets if choice.start < t < choice.end)})
    return [(a, b, None, {i: (1. if onset <= a + 1e-6 else motion.dim_opacity, 0)
                          for i, onset in enumerate(choice.onsets)})
            for a, b in zip(cuts, cuts[1:]) if b - a > 1e-6]


def _fade_out_frames(choice, count, fps, card: BackgroundCardStyle):
    """(start, end, None, shown) segments: whole until the fade, then one step per frame."""
    frame = 1 / max(1., fps)
    steps = max(1, round(card.motion.fade_out_seconds * fps))
    fade_start = max(choice.start, choice.end - steps * frame)
    segments = [(choice.start, fade_start, None, None)] if fade_start - choice.start > 1e-6 else []
    for j in range(steps):
        a, b = fade_start + j * frame, min(choice.end, fade_start + (j + 1) * frame)
        if b - a > 1e-6:
            opacity = round(card.text_opacity * (1 - (j + 1) / (steps + 1)), 3)
            segments.append((a, b, None, {k: (opacity, 0) for k in range(count)}))
    return segments


def _card_frames(choice, geometry):
    """(start, end, card x-range): the whole card for the card's whole interval."""
    x0, _, x1, _ = geometry.card
    return [(choice.start, choice.end, (x0, x1))] if choice.end - choice.start > 1e-6 else []


def _splice_cards(states, cards, card, style, video, fps, under=None):
    """Split states at card frame boundaries and add each card's word and rectangle.

    Gaps inside a card interval get card-only states. Returns the new states
    and one compositor headline block per card.
    """
    if not cards:
        return list(states), []
    if card.motion.kind == "settle":
        frames = {id(choice): _settle_frames(choice, geometry, fps, card.motion) for choice, geometry, _ in cards}
    elif card.motion.kind == "dim":
        frames = {id(choice): _dim_frames(choice, card.motion) for choice, _, _ in cards}
    elif card.motion.kind == "cut" and card.motion.fade_out_seconds > 0:
        frames = {id(choice): _fade_out_frames(choice, len(geometry.words), fps, card)
                  for choice, geometry, _ in cards}
    else:
        frames = {id(choice): [(*seg, None) for seg in _card_frames(choice, geometry)]
                  for choice, geometry, _ in cards}
    cuts_all = sorted({t for segs in frames.values() for a, b, _, _ in segs for t in (a, b)})
    result = []
    for state in sorted(states, key=lambda s: s.start):
        cuts = sorted({state.start, state.end, *(t for t in cuts_all if state.start < t < state.end)})
        result.extend(replace(state, start=a, end=b) for a, b in zip(cuts, cuts[1:]))
    for choice, _, _ in cards:
        covered = sorted((s.start, s.end) for s in result if s.end > choice.start and s.start < choice.end)
        cursor, gaps = choice.start, []
        for a, b in covered:
            if a > cursor + 1e-6:
                gaps.append((cursor, a))
            cursor = max(cursor, b)
        if cursor < choice.end - 1e-6:
            gaps.append((cursor, choice.end))
        result.extend(SubtitleState(rendered_words=[], start=a, end=b) for a, b in gaps)
    result.sort(key=lambda s: s.start)
    # Card words carry a resolved font path; this style applies the card's tracking to it.
    card_style = replace(style, primary_tracking_em=card.tracking_em, resolved_font_tracking=True,
                         text_blend_mode="normal")
    blocks = []
    for choice, geometry, behind in cards:
        rows, card_rows = [], []
        _, y0, _, y1 = geometry.card
        state_style = card_style
        lead = card.lead_in
        if choice.lead and lead.shadow_alpha:
            # Shaded lead-in words leave the flat card pass; the big words stay flat.
            px = lead.unscaled_px(video)
            state_style = replace(card_style, shadow_alpha=lead.shadow_alpha,
                                  shadow_offset=max(1, round(lead.shadow_offset_em * px)),
                                  shadow_blur=round(lead.shadow_blur_em * px, 2))
        elif choice.lead and id(choice) in (under or {}):
            # Moved onto the person (full-frame portrait): pale words there sat
            # near 2:1 on a light sweater, so they take a soft dark halo.
            px = lead.unscaled_px(video)
            state_style = replace(card_style, shadow_alpha=OVER_PERSON_SHADOW_ALPHA, shadow_offset=0,
                                  shadow_blur=round(OVER_PERSON_SHADOW_BLUR_EM * px, 2))
        all_words = _card_words(choice, geometry, card, card_style.font_size, video,
                                small_baseline=(under or {}).get(id(choice)))
        big = len(geometry.words)
        for i, state in enumerate(result):
            if not (choice.start - 1e-6 <= state.start and state.end <= choice.end + 1e-6):
                continue
            rect, shown = next(((r, v) for a, b, r, v in frames[id(choice)] if a - 1e-6 <= state.start < b - 1e-6),
                               (None, None))
            # shown None: every word in place (cut entries).
            keep = range(len(all_words)) if shown is None else sorted(shown)
            words = [all_words[k] if shown is None or shown[k] == (1., 0)
                     else replace(all_words[k], opacity=shown[k][0], y_offset=shown[k][1]) for k in keep]
            lines = state.decoration_lines
            if rect is not None and card.card_color is not None:
                # The card rectangle is a horizontal line of thickness h; a wide
                # line covers y - (h - 1) // 2 onwards, so this fills y0..y1 - 1.
                lines = (*lines, ResolvedDecorationLine(x1=rect[0], x2=rect[1], y=y0 + (y1 - y0 - 1) // 2,
                                                        thickness=y1 - y0, color=card.card_color))
            offset = len(state.rendered_words)
            indices = tuple(offset + n for n, k in enumerate(keep)
                            if k < big or state_style is card_style)
            result[i] = replace(state, rendered_words=[*state.rendered_words, *words], decoration_lines=lines,
                                visual_style=state_style)
            card_rows.append((state.start, indices))
            # Lead-in words stay in front of the speaker.
            behind_indices = tuple(offset + n for n, k in enumerate(keep) if k < big)
            rows.append((state.start, behind_indices if behind else ()))
        if rows:
            block = dict(start=choice.start, end=choice.end,
                         mode="BEHIND_SUBJECT" if behind else "FOREGROUND",
                         states=tuple(rows), card_states=tuple(card_rows))
            if behind and card.front_outline_em:
                block["front_outline"] = (max(2, round(card.front_outline_em * geometry.font_px)),
                                          card.text_color)
            blocks.append(block)
    return result, blocks
