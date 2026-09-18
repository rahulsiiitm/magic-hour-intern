id: cinematic_kinetic_editorial_v1

family: cinematic_editorial
energy: high
motion_intensity: low
semantic_intensity: high

eligibility:
  genres:
    - cinematic_story
    - sports
    - entertainment
    - trailer
    - documentary
    - product_story
  pace:
    - medium
    - fast
  preferred_formats:
    - landscape
    - cinematic_wide

typography:
  family_class: heavy_geometric_grotesk
  case: uppercase
  body_weight: 800
  hero_weight: 900

  scale_roles:
    support: 0.60
    normal: 1.00
    key: 1.20
    hero: 1.50
    mega: 2.00

  max_visible_words: 5

palette:
  body: "#FFFFFF"
  accent: "#FD060A"
  shadow: "#000000"

emphasis:
  phrase_based: true
  allow_scale_hero: true
  allow_color_hero: true
  color_and_scale_independent: true
  max_mega_words: 1

composition:
  allowed:
    - single_hero
    - compact_phrase
    - inline_accent
    - support_hero_stack
    - hero_sandwich
    - vertical_build
    - asymmetric_stack

placement:
  strategy: composition_aware
  prefer_negative_space: true

  allowed:
    - upper_left
    - upper_right
    - mid_left
    - mid_right
    - center
    - center_over_subject

  face_overlap:
    preferred: avoid
    hard_forbid: false

motion:
  entry: hard_cut
  update: hard_cut
  exit: hard_cut

cadence:
  state_duration_ms:
    min: 220
    preferred: 300-600

  completed_phrase_hold_ms:
    preferred: 500-1000

  semantic_beat_reset: true

continuity:
  reset_on_scene_cut: false
  preserve_phrase_across_cut: true

presentation_modes:
  - live_overlay
  - typographic_interstitial

variation:
  seeded: true