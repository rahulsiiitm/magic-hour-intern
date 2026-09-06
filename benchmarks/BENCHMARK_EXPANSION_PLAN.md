# Benchmark Expansion Plan

This plan prepares the next genre-fusion evaluation dataset. It does not select media, assign labels, or predict strategy behavior.

The existing `holdout` split has already been viewed during strategy analysis. It remains in the manifest for compatibility but is historical holdout data and must be treated as part of the analysis set. New sealed evaluation data uses `final-holdout`.

## Development additions

Add 14 development samples:

| Category | Additional samples |
|---|---:|
| Podcast/interview | 2 |
| Talking-head | 3 |
| Educational/tutorial | 1 |
| Product/tech | 0 |
| Social-entertainment | 3 |
| Gaming/stream | 1 |
| Sports | 1 |
| Cinematic/story | 1 |
| Other | 2 |
| **Total** | **14** |

## Final-holdout additions

Add 14 sealed final-holdout samples:

| Category | Additional samples |
|---|---:|
| Podcast/interview | 2 |
| Talking-head | 2 |
| Educational/tutorial | 2 |
| Product/tech | 2 |
| Social-entertainment | 2 |
| Gaming/stream | 1 |
| Sports | 1 |
| Cinematic/story | 1 |
| Other | 1 |
| **Total** | **14** |

## Final-holdout rules

The final holdout must:

- contain every content category;
- consist mostly of clear examples, with roughly three or four natural boundary cases;
- include normal-speech, sparse-speech, and silent content;
- include portrait and landscape content;
- contain no duplicate creators, source videos, or near-identical edits shared with development;
- have expected genres, expected category, label confidence, and relevant metadata frozen before inference;
- remain unexecuted until a candidate strategy and its decision rules are frozen;
- have no fusion results viewed before that freeze.

Useful natural boundary tags are:

- `podcast-vs-talking-head`
- `tutorial-vs-product-tech`
- `sports-vs-educational`
- `cinematic-vs-social`
- `gameplay-vs-commentary`

Boundary cases should improve coverage without dominating the benchmark.
