"""Characters on screen and one accent color per character.

People are the vision pass's person regions (people only, never products) in
the frames the scene accent decodes. Their crops, backdrop greyed out, are
embedded with local CLIP and clustered into characters; two detector-backed
faces in one frame prevent their regions from merging. Each character gets one color for the
whole video: an unnatural skin CLIP reads on their faces (Hulk's green),
else CLIP's color family over their crops (shade measured on their
own pixels; a dull, graded character may take the family's canonical hue
when CLIP is steadily sure), else their dominant vivid hue. Two characters
never share a hue. A block belongs to the character seen speaking it, or to
its voice's character (``Word.speaker_id``) when none is seen; when the
evidence disagrees the block has no character and its template falls back.
Deterministic; CLIP weights are read from the local Hugging Face cache only.
"""
from dataclasses import replace

import numpy as np

from .scene_accent import (HUE_BINS, HUE_NAMES, SKIN_MAX_HUE, SKIN_MAX_SATURATION,
                           _block_shot, _pixel_channels)

# Characters. Person regions smaller than this share of the picture are
# ignored. Crops (from CROP_FRAME_WIDTH frames) whose CLIP embeddings are at
# least this similar on average are one character.
SPEAKER_MIN_REGION_SHARE = .03
CROP_FRAME_WIDTH = 448
CHARACTER_SIMILARITY = .8
# A character's color: CLIP's color family over all their crops, when its
# mean probability reaches the bar and leads the runner-up by the margin;
# the shade is the mean of their mildly chromatic pixels within the
# tolerance of the family when those cover FAMILY_MIN_SHARE of their pixels,
# else the family's canonical hue (graded or shadowed, e.g. olive-lit green
# skin). Without a confident family, their dominant vivid hue (bins scored
# with their neighbours) must cover SPEAKER_MIN_HUE_SHARE of their pixels.
CHARACTER_FAMILY_MIN_PROBABILITY = .3
CHARACTER_FAMILY_MIN_MARGIN = .08
FAMILY_HUE_TOLERANCE = 40
FAMILY_MIN_SATURATION = 60
FAMILY_MIN_CHROMA = 16
FAMILY_MIN_SHARE = .05
SPEAKER_MIN_HUE_SHARE = .15
# Face boxes (enlarged by this fraction per side) are left out of a
# character's pixels: dim skin would otherwise read as orange or red.
FACE_MARGIN = .15
# Characters whose hues are closer than this would read as one.
SPEAKER_MIN_HUE_SEPARATION = 30.
# A voice belongs to a character seen speaking at least this many of its
# blocks, and in at least this share of the blocks where a speaker is seen.
VOICE_MIN_BLOCKS = 2
# A block's on-screen speaker is voted from the shot frames within this many
# seconds of the frame nearest the block's midpoint.
BLOCK_FRAME_SLACK_SECONDS = .5
# A character with at most this share of vivid pixels is dull: only then
# may CLIP's family give its canonical hue.
CHARACTER_DULL_MAX_VIVID_SHARE = .05
# Replacing measurement with CLIP's guess needs a clearer lead than
# choosing a shade does (scored on person-only crops).
CHARACTER_CANONICAL_MIN_PROBABILITY = .45
# Repeated evidence across cuts may qualify at a lower score, while keeping
# the same family-vote, margin and dull-pixel requirements.
CHARACTER_REPEATED_MIN_PROBABILITY = .4
CHARACTER_REPEATED_MIN_SHOTS = 3
CHARACTER_CANONICAL_MIN_MARGIN = .25
# ...and at least this share of their crops must each name that family.
CHARACTER_CANONICAL_MIN_VOTE_SHARE = .6
# CLIP this sure of "black, white or grey" means the character has no color.
CHARACTER_NEUTRAL_MIN_PROBABILITY = .4
# A character seen in at least this many frames is established: seen
# speaking, it outranks the block's voice.
CHARACTER_MIN_APPEARANCES = 4
VOICE_MIN_AGREEMENT = .6
# CLIP color families and their canonical hues (degrees).
FAMILY_HUES = dict(red=0, orange=30, yellow=55, green=120, teal=175, blue=220, purple=275, pink=330)
CLIP_MODEL = "openai/clip-vit-base-patch32"
CLIP_NEUTRAL_PROMPT = "a person dressed in black, white or grey"
# Skin no person has: a character whose detected faces CLIP reads as one of
# these families (Hulk's green, a blue alien) takes it, whatever they wear.
# Warm families are left out (faces in warm light), as is natural skin.
CLIP_NATURAL_SKIN_PROMPT = "a face with natural human skin"
UNNATURAL_SKIN_FAMILIES = ("green", "teal", "blue", "purple")
# Small, cold-graded faces of one green character read green, teal or blue,
# so the unnatural families are pooled: over at least this many face crops,
# this share must have an unnatural top family and their mean unnatural
# probability must reach this mass; the leading unnatural family names the
# color. (Smart Hulk: 79% and .61; dim teal-graded people: 55% and .44.)
CHARACTER_SKIN_MIN_FACES = 3
CHARACTER_SKIN_MIN_VOTE_SHARE = .7
CHARACTER_SKIN_MIN_MASS = .5
# One person's faces are confidently unnatural or natural at these
# probabilities of their top family (natural faces rarely score high).
PERSON_UNNATURAL_SKIN_MIN_PROBABILITY = .45
NATURAL_SKIN_MIN_PROBABILITY = .3


def block_speaker(plan):
    """One uncontradicted voice covering a majority of the block, or None."""
    voices = [w.speaker_id for w in plan.caption.words if w.speaker_id is not None]
    return voices[0] if len(set(voices)) == 1 and len(voices) > len(plan.caption.words) / 2 else None


def _person_components(analysis, shape):
    """Labelled person regions (people only, not products) at frame size."""
    import cv2
    person = analysis.person_map if analysis is not None else None
    if not isinstance(person, np.ndarray) or not person.size:
        return None, []
    maximum = 255. if np.issubdtype(person.dtype, np.integer) else 1.
    binary = cv2.resize((person.astype(np.float32) >= maximum * .5).astype(np.uint8),
                        (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(binary)
    minimum = SPEAKER_MIN_REGION_SHARE * shape[0] * shape[1]
    return labels, [i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] >= minimum]


class ClipCharacterModel:
    """Local CLIP image embeddings (who) and color-family scores (which color).

    Weights load once, lazily, from the local Hugging Face cache; nothing is
    downloaded. Same inputs always give the same outputs.
    """

    def __init__(self, model_id=CLIP_MODEL):
        self.model_id, self._loaded = model_id, None
        self.load_seconds, self.crops_embedded = None, 0

    def _load(self):
        if self._loaded is None:
            import time
            started = time.perf_counter()
            import torch
            from transformers import CLIPModel, CLIPProcessor
            prompts = [f"a person in {color}" for color in FAMILY_HUES] + [CLIP_NEUTRAL_PROMPT]
            skin = [f"a face with {color} skin" for color in FAMILY_HUES] + [CLIP_NATURAL_SKIN_PROMPT]
            processor = CLIPProcessor.from_pretrained(self.model_id, local_files_only=True)
            model = CLIPModel.from_pretrained(self.model_id, local_files_only=True).eval()
            with torch.no_grad():
                text, skin = (model.get_text_features(**processor(text=t, return_tensors="pt", padding=True))
                              for t in (prompts, skin))
            self._loaded = (model, processor, torch, text / text.norm(dim=-1, keepdim=True),
                            skin / skin.norm(dim=-1, keepdim=True))
            self.load_seconds = round(time.perf_counter() - started, 3)
        return self._loaded

    def embed(self, crops):
        """Unit image embeddings (n, d) of RGB crops."""
        from PIL import Image
        model, processor, torch, *_ = self._load()
        self.crops_embedded += len(crops)
        rows = []
        with torch.no_grad():
            for start in range(0, len(crops), 32):
                batch = [Image.fromarray(c) for c in crops[start:start + 32]]
                features = model.get_image_features(**processor(images=batch, return_tensors="pt"))
                rows.append((features / features.norm(dim=-1, keepdim=True)).numpy())
        return np.concatenate(rows)

    def families(self, embeddings, *, skin=False):
        """Probabilities (n, 9) over FAMILY_HUES then "none" for embeddings.

        ``skin`` scores face crops by skin color ("none" is natural skin).
        """
        model, _, torch, clothing, skin_text = self._load()
        with torch.no_grad():
            logits = model.logit_scale.exp() * torch.from_numpy(embeddings) @ (skin_text if skin else clothing).T
        return logits.softmax(-1).numpy()


def decode_crop_frames(path, timestamps, width=CROP_FRAME_WIDTH):
    """RGB frames at ``width`` for the given timestamps (character crops)."""
    import cv2
    from magic_hour_subtitles._0_media.frames import open_video_capture
    cap = open_video_capture(path)
    frames = {}
    try:
        for timestamp in sorted(set(timestamps)):
            cap.set(cv2.CAP_PROP_POS_MSEC, timestamp * 1000)
            ok, frame = cap.read()
            if ok:
                height = max(1, round(frame.shape[0] * width / frame.shape[1]))
                frames[timestamp] = cv2.cvtColor(cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA),
                                                 cv2.COLOR_BGR2RGB)
    finally:
        cap.release()
    return frames


def _face_mask(analysis, shape):
    """Detected face boxes, enlarged by FACE_MARGIN on each side, at frame size."""
    mask = np.zeros(shape, bool)
    for left, top, right, bottom in _detected_faces(analysis):
        dx, dy = (right - left) * FACE_MARGIN, (bottom - top) * FACE_MARGIN
        x0, x1 = int(max(0., left - dx) * shape[1]), int(np.ceil(min(1., right + dx) * shape[1]))
        y0, y1 = int(max(0., top - dy) * shape[0]), int(np.ceil(min(1., bottom + dy) * shape[0]))
        mask[y0:y1, x0:x1] = True
    return mask


def _detected_faces(analysis):
    """Detector-backed faces, excluding occupancy's protective head guesses.

    ``face_boxes`` also contains upper-person fallbacks over hands and arms.
    They protect placement, but cannot prove two people are on screen.
    """
    return tuple(e.box for e in getattr(analysis, "face_directions", ()) or ())


def _hue_distance(a, b):
    return abs((a - b + 180) % 360 - 180)


def _cluster(embeddings, threshold, cannot_link=frozenset()):
    """Clusters (lists of row indices) by the shared average-linkage clustering."""
    from magic_hour_subtitles._2_speech.speaker_voices import cluster_voices
    labels = cluster_voices(embeddings, threshold, cannot_link)
    return [[i for i, l in enumerate(labels) if l == label] for label in sorted(set(labels))]


def _window(values, b):
    """A hue bin with its two neighbours (a garment's hue often straddles bins)."""
    return values[b] + values[(b - 1) % HUE_BINS] + values[(b + 1) % HUE_BINS]


def _skin_family(skins):
    """(family, record) when the character's faces show a skin no person has, else (None, record)."""
    names = [*FAMILY_HUES, "none"]
    if skins is None or len(skins) < CHARACTER_SKIN_MIN_FACES:
        return None, dict(skin_faces=0 if skins is None else len(skins))
    unnatural = [names.index(name) for name in UNNATURAL_SKIN_FAMILIES]
    probs = skins.mean(axis=0)
    top = unnatural[int(np.argmax(probs[unnatural]))]
    votes = float(np.isin(skins.argmax(axis=1), unnatural).mean())
    mass = float(probs[unnatural].sum())
    record = dict(skin_faces=len(skins), skin_family=names[top], skin_score=round(mass, 3),
                  skin_vote_share=round(votes, 3))
    confident = votes >= CHARACTER_SKIN_MIN_VOTE_SHARE and mass >= CHARACTER_SKIN_MIN_MASS
    return (names[top] if confident else None), record


def _person_skin(rows):
    """One person's face skin from their scores: "unnatural", "natural" or None."""
    if not len(rows):
        return None
    probs = rows.mean(axis=0)
    top = int(np.argmax(probs))
    name = [*FAMILY_HUES, "none"][top]
    if name in UNNATURAL_SKIN_FAMILIES and probs[top] >= PERSON_UNNATURAL_SKIN_MIN_PROBABILITY:
        return "unnatural"
    return "natural" if name == "none" and probs[top] >= NATURAL_SKIN_MIN_PROBABILITY else None


def _character_color(people, families, skins=None):
    """Candidate hues for one character: unnatural skin, CLIP's color family (shade from pixels) or pixels alone."""
    probs = families.mean(axis=0)
    names = [*FAMILY_HUES, "none"]
    ranked = np.argsort(-probs)
    top = names[ranked[0]]
    record = dict(clip_family=top, clip_scores={names[i]: round(float(probs[i]), 3) for i in ranked[:3]})
    skin, skin_record = _skin_family(skins)
    record.update(skin_record)
    if skin is not None:
        return [(float(FAMILY_HUES[skin]), "character_skin",
                 f"CLIP sees {skin} skin ({record['skin_vote_share']:.0%} of {record['skin_faces']} "
                 f"faces unnatural, mass {record['skin_score']:.2f})")], record
    counts = sum(p["counts"] for p in people)
    sin, cos = sum(p["sin"] for p in people), sum(p["cos"] for p in people)
    pixels = sum(p["pixels"] for p in people)
    hues = np.concatenate([p["hues"] for p in people])
    if (top != "none" and probs[ranked[0]] >= CHARACTER_FAMILY_MIN_PROBABILITY
            and probs[ranked[0]] - probs[ranked[1]] >= CHARACTER_FAMILY_MIN_MARGIN):
        centre = FAMILY_HUES[top]
        near = hues[np.abs((hues - centre + 180) % 360 - 180) <= FAMILY_HUE_TOLERANCE]
        if near.size >= FAMILY_MIN_SHARE * max(1, pixels):
            angles = np.radians(near)
            hue = float(np.degrees(np.arctan2(np.sin(angles).sum(), np.cos(angles).sum())) % 360)
            return [(hue, "character", f"CLIP sees {top} ({probs[ranked[0]]:.2f}); "
                                       f"shade from {near.size / max(1, pixels):.0%} of their pixels")], record
        vivid_share = counts.sum() / max(1, pixels)
        record["vivid_share"] = round(float(vivid_share), 3)
        # Stability: most of their crops, one by one, must name the family
        # too; one confident crop cannot carry a guess.
        votes = float((families.argmax(axis=1) == ranked[0]).mean())
        record["family_vote_share"] = round(votes, 3)
        # Repeated observations across cuts can support a dull character
        # whose family score is just below the single-view confidence gate.
        repeated = (len({p.get("shot") for p in people}) >= CHARACTER_REPEATED_MIN_SHOTS
                    and len({(p.get("shot"), p.get("frame")) for p in people}) >= CHARACTER_MIN_APPEARANCES)
        probability_floor = (CHARACTER_REPEATED_MIN_PROBABILITY if repeated
                             else CHARACTER_CANONICAL_MIN_PROBABILITY)
        if (vivid_share <= CHARACTER_DULL_MAX_VIVID_SHARE and votes >= CHARACTER_CANONICAL_MIN_VOTE_SHARE
                and probs[ranked[0]] >= probability_floor
                and probs[ranked[0]] - probs[ranked[1]] >= CHARACTER_CANONICAL_MIN_MARGIN):
            return [(float(centre), "character_canonical",
                     f"CLIP sees {top} ({probs[ranked[0]]:.2f}); too dull to measure, canonical {top}")], record
        # Vivid pixels of another hue contradict the family: trust the pixels.
    elif (top == "none" and probs[ranked[0]] >= CHARACTER_NEUTRAL_MIN_PROBABILITY
          and probs[ranked[0]] - probs[ranked[1]] >= CHARACTER_FAMILY_MIN_MARGIN):
        # Dressed in black, white or grey: vivid pixels inside the padded
        # person region are their surroundings, not them.
        return [], record
    windowed = np.array([_window(counts, b) for b in range(HUE_BINS)])
    candidates = []
    for b in np.argsort(-windowed):
        share = windowed[b] / max(1, pixels)
        if share < SPEAKER_MIN_HUE_SHARE:
            break
        hue = float(np.degrees(np.arctan2(_window(sin, b), _window(cos, b))) % 360)
        if all(_hue_distance(hue, c[0]) >= SPEAKER_MIN_HUE_SEPARATION for c in candidates):
            candidates.append((hue, "character_pixels", f"{HUE_NAMES[b]} covers {share:.0%} of their pixels"))
    return candidates, record


def _frame_people(frame, analysis, large):
    """Person regions of one frame with their crop and color evidence."""
    import cv2
    labels, components = _person_components(analysis, frame.shape[:2])
    if not components or large is None:
        return []
    hue, _, vivid, bins = _pixel_channels([frame])
    sat = cv2.cvtColor(frame, cv2.COLOR_RGB2HSV)[:, :, 1].ravel().astype(int)
    rgb = frame.reshape(-1, 3).astype(int)
    chroma = rgb.max(axis=1) - rgb.min(axis=1)
    # Faces are skin in any light; warm hair and dim skin are only
    # moderately saturated, a warm garment (a red suit) strongly.
    usable = (~_face_mask(analysis, frame.shape[:2]).ravel()
              & ~((hue <= SKIN_MAX_HUE) & (sat < SKIN_MAX_SATURATION)))
    scale = large.shape[1] / frame.shape[1]
    found = []
    for component in components:
        region = labels == component
        ys, xs = np.nonzero(region)
        y0, y1 = int(ys.min() * scale), int((ys.max() + 1) * scale)
        x0, x1 = int(xs.min() * scale), int((xs.max() + 1) * scale)
        # CLIP sees the person only: the backdrop inside the box is neutral
        # grey, so two people in one studio do not look alike.
        crop = large[y0:y1, x0:x1].copy()
        outside = cv2.resize((~region[ys.min():ys.max() + 1, xs.min():xs.max() + 1]).astype(np.uint8),
                             (crop.shape[1], crop.shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)
        crop[outside] = 128
        inside = region.ravel() & usable
        chosen = vivid & inside
        angles = np.radians(hue[chosen] * 2.)
        sin, cos = np.zeros(HUE_BINS), np.zeros(HUE_BINS)
        np.add.at(sin, bins[chosen], np.sin(angles))
        np.add.at(cos, bins[chosen], np.cos(angles))
        mild = inside & (sat >= FAMILY_MIN_SATURATION) & (chroma >= FAMILY_MIN_CHROMA)
        # A face centre inside the region: a whole person, not a hand or arm.
        inside_faces = [(l, t, r, b) for l, t, r, b in _detected_faces(analysis)
                        if region[min(frame.shape[0] - 1, int((t + b) / 2 * frame.shape[0])),
                                  min(frame.shape[1] - 1, int((l + r) / 2 * frame.shape[1]))]]
        faced = bool(inside_faces)
        height, width = large.shape[:2]
        faces = [np.ascontiguousarray(large[int(t * height):max(int(t * height) + 1, int(b * height)),
                                            int(l * width):max(int(l * width) + 1, int(r * width))])
                 for l, t, r, b in inside_faces]
        found.append(dict(component=int(component), crop=np.ascontiguousarray(crop), faced=faced, faces=faces,
                          counts=np.bincount(bins[chosen], minlength=HUE_BINS).astype(float),
                          sin=sin, cos=cos, pixels=int(inside.sum()), hues=hue[mild] * 2.))
    return found


def resolve_block_characters(plans, shots, shot_frames, shot_analyses, crop_frames, clip):
    """Who each block belongs to, by look and voice, and that character's color.

    People are the vision pass's person regions in the decoded frames;
    ``clip`` (a ClipCharacterModel) embeds their crops (from ``crop_frames``,
    {timestamp: RGB}) and the crops are clustered into characters. A block
    belongs first to an established colored character seen speaking, then
    to its voice's character, then to whoever is seen. Conflicting established
    identities abstain. Returns (per-block dict or None, {character: report}).
    """
    people = []
    for shot, (frames, frame_analyses) in enumerate(zip(shot_frames, shot_analyses, strict=True)):
        for index, (frame, analysis) in enumerate(zip(frames, frame_analyses, strict=True)):
            large = crop_frames.get(getattr(analysis, "timestamp", None))
            people += [dict(p, shot=shot, frame=index) for p in _frame_people(frame, analysis, large)]
    if not people:
        return [None] * len(plans), {}
    embeddings = clip.embed([p["crop"] for p in people])
    families = clip.families(embeddings)
    # Skin color from each person's detected face crops.
    owners = [i for i, p in enumerate(people) for _ in p.get("faces", ())]
    face_skins = (clip.families(clip.embed([f for p in people for f in p.get("faces", ())]), skin=True)
                  if owners else np.zeros((0, len(FAMILY_HUES) + 1)))

    def skins_of(members):
        chosen = set(members)
        return face_skins[[k for k, i in enumerate(owners) if i in chosen]]
    # Two people (each with a face) seen in one frame are two characters,
    # however alike; separate parts of one person (two hands) may still join.
    # So are a confidently unnatural-skinned face and a confidently natural
    # one (Smart Hulk and a man in the same dark clothes).
    skin = [_person_skin(face_skins[[k for k, owner in enumerate(owners) if owner == i]])
            for i in range(len(people))]
    together = frozenset((i, j) for i in range(len(people)) for j in range(i + 1, len(people))
                         if (people[i]["faced"] and people[j]["faced"]
                             and (people[i]["shot"], people[i]["frame"]) == (people[j]["shot"], people[j]["frame"]))
                         or {skin[i], skin[j]} == {"unnatural", "natural"})
    clusters = sorted(_cluster(embeddings, CHARACTER_SIMILARITY, together), key=min)
    member_of = {i: n for n, members in enumerate(clusters) for i in members}
    by_place = {(p["shot"], p["frame"], p["component"]): i for i, p in enumerate(people)}
    seen_people = _speaking_people(plans, shots, shot_frames, shot_analyses, by_place, member_of)
    # One person framed differently (close-up, wide) can form two clusters:
    # clusters heard in the same voice that already read as the same color
    # may merge unless two faced people prove they are different. Disconnected
    # hands can share a frame with their owner's body. A shared voice alone
    # never merges two looks (Spider-Man and Hulk).
    members_of = [set(members) for members in clusters]
    first_hue = []
    for members in clusters:
        candidates, _ = _character_color([people[i] for i in members], families[members], skins_of(members))
        first_hue.append(candidates[0][0] if candidates else None)
    parent = list(range(len(clusters)))

    def root(n):
        while parent[n] != n:
            n = parent[n]
        return n
    by_voice = {}
    for plan, person in zip(plans, seen_people):
        voice = block_speaker(plan)
        if voice is not None and person is not None:
            by_voice.setdefault(voice, []).append(member_of[person])
    for voice, seen in sorted(by_voice.items()):
        ranked = sorted(set(seen), key=lambda n: (-seen.count(n), n))
        for other in ranked[1:]:
            a, b = root(ranked[0]), root(other)
            same_color = (first_hue[a] is not None and first_hue[b] is not None
                          and _hue_distance(first_hue[a], first_hue[b]) < SPEAKER_MIN_HUE_SEPARATION)
            incompatible = any((i, j) in together or (j, i) in together
                               for i in members_of[a] for j in members_of[b])
            if a != b and same_color and not incompatible:
                parent[b] = a
                members_of[a] |= members_of[b]
    grouped = {}
    for n, members in enumerate(clusters):
        grouped.setdefault(root(n), []).extend(members)
    clusters = sorted(grouped.values(), key=min)
    names = {i: f"character-{n + 1}" for n, members in enumerate(clusters) for i in members}
    # One color per character, strongest evidence first, never two alike.
    characters, taken = {}, []
    for members in sorted(clusters, key=lambda m: -sum(people[i]["pixels"] for i in m)):
        candidates, record = _character_color([people[i] for i in members], families[members],
                                              skins_of(members))
        record.update(appearances=len({(people[i]["shot"], people[i]["frame"]) for i in members}),
                      shots=sorted({people[i]["shot"] for i in members}))
        pick = next((c for c in candidates
                     if all(_hue_distance(c[0], t) >= SPEAKER_MIN_HUE_SEPARATION for t in taken)), None)
        if pick is None:
            record.update(hue=None, source="none",
                          reason="hue already used by another character" if candidates else "no confident color")
        else:
            taken.append(pick[0])
            record.update(hue=round(pick[0] / 360, 4), source=pick[1], reason=pick[2])
        characters[names[members[0]]] = record
    on_screen = [names[i] if i is not None else None for i in seen_people]
    # Each voice belongs to the character most often on screen speaking it.
    voice_votes = {}
    for plan, character in zip(plans, on_screen):
        voice = block_speaker(plan)
        if voice is not None and character is not None:
            voice_votes.setdefault(voice, []).append(character)
    voice_character = {}
    for voice, votes in voice_votes.items():
        best = max(sorted(set(votes)), key=votes.count)
        if votes.count(best) >= VOICE_MIN_BLOCKS and votes.count(best) / len(votes) >= VOICE_MIN_AGREEMENT:
            voice_character[voice] = best
    for name, record in characters.items():
        record["voices"] = sorted(v for v, c in voice_character.items() if c == name)
    # An established, colored character seen speaking wins (voices blur under
    # music); otherwise the voice's character, then whoever is seen (a
    # partial body, a dark figure).
    def established(name):
        return name is not None and characters[name]["hue"] is not None and (
            characters[name]["appearances"] >= CHARACTER_MIN_APPEARANCES)
    blocks = []
    for plan, seen in zip(plans, on_screen):
        voice = block_speaker(plan)
        sightings = voice_votes.get(voice, [])
        rival = next((c for c in sorted(set(sightings)) if c != seen and established(c)
                      and sightings.count(c) >= sightings.count(seen)), None)
        if established(seen) and rival is not None:
            # A line heard over another character's shot: the voice is seen as
            # both, so neither color is claimed and the template falls back.
            blocks.append(dict(character=None, how=f"{voice} is seen as both {seen} and {rival}",
                               hue=None, source="none", reason="speaker ambiguous"))
            continue
        if established(seen):
            character, how = seen, "speaking on screen"
        elif voice in voice_character:
            character, how = voice_character[voice], f"{voice} is {voice_character[voice]}"
        elif seen is not None:
            character, how = seen, "speaking on screen"
        else:
            blocks.append(None)
            continue
        info = characters[character]
        blocks.append(dict(character=character, how=how, hue=info["hue"], source=info["source"],
                           reason=info["reason"]))
    return blocks, characters


def _speaking_people(plans, shots, shot_frames, shot_analyses, by_place, member_of):
    """Per block, the index (into ``by_place`` values) of the person seen speaking it, or None."""
    seen = []
    for plan in plans:
        shot = _block_shot(plan, shots) if shots else None
        votes = []
        if shot is not None:
            start, end = plan.caption.start, plan.caption.end
            # The block's own moment: the shot's frames nearest its words
            # (a long shot may cut between people without a detected cut).
            pairs = list(enumerate(zip(shot_frames[shot], shot_analyses[shot], strict=True)))
            timed = [(abs(a.timestamp - (start + end) / 2), i) for i, (_, a) in pairs if a is not None]
            nearest = min((d for d, _ in timed), default=None)
            near = {i for d, i in timed if d <= nearest + BLOCK_FRAME_SLACK_SECONDS
                    and start - BLOCK_FRAME_SLACK_SECONDS <= shot_analyses[shot][i].timestamp
                    <= end + BLOCK_FRAME_SLACK_SECONDS}
            for index, (frame, analysis) in pairs:
                if index in near:
                    component, _ = speaking_component(analysis, frame.shape[:2])
                    if (shot, index, component) in by_place:
                        votes.append(by_place[(shot, index, component)])
        # Detections have a different index in every frame. Vote by identity,
        # not detection index; a tie is insufficient evidence of a speaker.
        identities = [member_of[i] for i in votes]
        winner = max(set(identities), key=identities.count) if identities else None
        seen.append(next((i for i in votes if member_of[i] == winner), None)
                    if winner is not None and identities.count(winner) > len(identities) / 2 else None)
    return seen


def speaking_component(analysis, shape):
    """The speaking person's component label in one frame: (label or None, evidence)."""
    from ..placement.podcast_placement import derive_face_bands, measure_box_motion, resolve_active_speaker
    labels, components = _person_components(analysis, shape)
    if not components:
        return None, "no person in frame"
    # Face coordinates and motion must belong to this detection frame. A
    # median face from other moments can land on a listener after a pan/cut.
    observed = replace(analysis, face_boxes=_detected_faces(analysis)) if analysis is not None else None
    if observed is not None and len(observed.face_boxes) > 1:
        # The placement resolver groups faces into screen-left/right bands.
        # Identity needs individual faces, including two on the same side.
        def mouth_activity(box):
            bands = derive_face_bands(box)
            mouth = measure_box_motion(observed.motion_map, bands.mouth_band)
            # Whole-face motion (nodding, camera motion) is not evidence of
            # speaking. Require motion localized around the mouth.
            face = measure_box_motion(observed.motion_map, bands.face_core)
            return max(0., mouth - face)

        ranked = sorted(((mouth_activity(box), box) for box in observed.face_boxes),
                        key=lambda row: -row[0])
        if ranked[0][0] <= ranked[1][0] * 1.25 + .005:
            return None, "multiple detected faces, speaker unclear"
        observed = replace(observed, face_boxes=(ranked[0][1],))
    state = resolve_active_speaker([observed], None) if observed is not None else None
    if state is not None and state.face_box is not None and state.speaker_id in ("left", "right", "center"):
        x = min(shape[1] - 1, int((state.face_box[0] + state.face_box[2]) / 2 * shape[1]))
        y = min(shape[0] - 1, int((state.face_box[1] + state.face_box[3]) / 2 * shape[0]))
        if labels[y, x] in components:
            return int(labels[y, x]), f"active speaker {state.speaker_id}@{state.confidence:.2f}"
    if len(components) == 1:
        return int(components[0]), "only person in frame"
    return None, f"{len(components)} people, speaker unclear"
