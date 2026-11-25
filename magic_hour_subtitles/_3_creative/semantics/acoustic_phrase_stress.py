"""Acoustic phrase-stress accents and punch landings for stress-driven grammars.

Templates with ``CaptionTemplateSpec.acoustic_phrase_stress`` (Redline's
kinetic grammar, Pastor's stressed headlines) take each spoken phrase's
measured stress winner as its accent. ``split_punch_words`` hands a block's
final landing accent its own caption. The sealed reason codes
(``redline:acoustic-primary``, ``redline:punch``, ``redline:punch-leadin``)
keep their original serialized names: saved CreativePlans carry them and
downstream treatments read them.
"""
from dataclasses import replace


# Rhythm: an accent that ends its block can land alone as a "punch" caption.
PUNCH_MIN_LEADIN_SECONDS = .40   # the lead-in must be readable before the punch
PUNCH_MIN_DISPLAY_SECONDS = .45  # the punch must not flash
PUNCH_PAUSE_SECONDS = .20        # a breath after the word marks a landing
PUNCH_STRESS = .55               # measured acoustic stress that marks a landing


def apply_acoustic_phrase_stress(plans, word_prominence):
    """Seal each spoken phrase's acoustic winner, including stressed function words.

    No lexical eligibility, repeated-word suppression, global accent budget or
    onset-spacing gate may remove a measured beat. Missing audio is explicitly
    marked by the speech scorer and uses its semantic fallback. Split a visual
    block only if it crosses a spoken phrase boundary; word objects stay intact.
    """
    from magic_hour_subtitles._2_speech.caption_chunker import spoken_phrase_ranges
    from magic_hour_subtitles.core.models import Caption, ExpressionType
    words = [w for p in plans for w in p.caption.words]
    ends = {r.stop for r in spoken_phrase_ranges(words)}
    result, offset = [], 0
    for plan, row in zip(plans, word_prominence):
        start = 0
        for stop in range(1, len(plan.caption.words) + 1):
            if offset + stop not in ends and stop != len(plan.caption.words):
                continue
            segment = row[start:stop]
            focus = next((k for k, item in enumerate(segment) if item.selected), None)
            signal = segment[focus] if focus is not None else None
            result.append(replace(plan, caption=Caption(list(plan.caption.words[start:stop])),
                primary_span=(focus,) if focus is not None else (),
                dynamic_hero_index=focus, hero_emphasis_index=focus, confident_emphasis_index=focus,
                keyword_spans=(), keyword_indices=(), semantic_font_roles=(),
                expression_types=(ExpressionType.NONE,) * (stop - start),
                emphasis_intent=None, treatment_plan=None,
                hero_score=(7. + 12. * signal.acoustic_score
                            if signal.acoustic_confidence else 7.) if signal else 0.,
                hero_reason='+'.join(signal.reasons) if signal else '',
                prominence_reasons=(*plan.prominence_reasons,
                    'redline:acoustic-primary',
                    'template:accent-selected' if signal else 'template:phrase-support',
                    *(signal.reasons if signal else ()))))
            start = stop
        offset += len(plan.caption.words)
    return result


def _ends_a_name(words, key):
    """Whether the landing word closes a capitalised pair such as "Jane Doe"."""
    before, last = words[key - 1].text.strip(), words[key].text.strip()
    return (before[:1].isupper() and last[:1].isupper() and before[-1:].isalpha()
            and before != "I" and not before.startswith(("I'", "I\u2019")))


def split_punch_words(plans, word_prominence=None):
    """Split "the power of | AMBITION" when the accent is spoken as a landing.

    Only blocks whose selected accent is their final word qualify, with at
    least two lead-in words, enough time for both parts, and either measured
    stress, a following pause or hero strength. Word objects and timestamps
    are unchanged; the lead-in simply hands over at the accent's onset.
    """
    from magic_hour_subtitles.core.models import Caption, ExpressionType
    result = []
    for i, plan in enumerate(plans):
        words = plan.caption.words
        key = plan.primary_span[0] if plan.primary_span else None
        following = plans[i + 1].caption.start if i + 1 < len(plans) else words[-1].end + .6
        row = word_prominence[i] if word_prominence and i < len(word_prominence) else ()
        stress = getattr(row[key], "acoustic_score", .5) if key is not None and key < len(row) else .5
        if 'redline:acoustic-primary' in plan.prominence_reasons:
            # The winner's score is sealed before any display-only splitting.
            stress = (plan.hero_score - 7.) / 12. if key is not None else .5
        landing = (stress >= PUNCH_STRESS or following - words[-1].end >= PUNCH_PAUSE_SECONDS
                   or plan.hero_score >= 15.)
        if (key is None or key != len(words) - 1 or len(words) < 3 or not landing
                or _ends_a_name(words, key)
                or words[key].start - words[0].start < PUNCH_MIN_LEADIN_SECONDS
                or following - words[key].start < PUNCH_MIN_DISPLAY_SECONDS):
            result.append(plan)
            continue
        result.append(replace(plan, caption=Caption(list(words[:key])), primary_span=(),
            dynamic_hero_index=None, hero_emphasis_index=None, confident_emphasis_index=None,
            hero_score=0., expression_types=(ExpressionType.NONE,) * key,
            prominence_reasons=(*plan.prominence_reasons, "redline:punch-leadin")))
        result.append(replace(plan, caption=Caption([words[key]]), primary_span=(0,),
            dynamic_hero_index=0, hero_emphasis_index=0, confident_emphasis_index=0,
            expression_types=(ExpressionType.NONE,),
            prominence_reasons=(*plan.prominence_reasons, "redline:punch")))
    return result
