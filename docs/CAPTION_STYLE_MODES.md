# Caption style modes

Canonical renderer/layout behavior uses semantic names:

| Legacy identifier | Canonical mode |
| --- | --- |
| `baseline` | `classic` |
| `v1` | `editorial` |
| `v2` | `polished` |
| `v3` | `dynamic` |

`V1`/`V2`/`V3` are historical compatibility identifiers. Public flags,
configuration input, CLI input, and existing serialized output continue to
accept or emit those identifiers where they did before. New internal code uses
`CLASSIC`/`EDITORIAL`/`POLISHED`/`DYNAMIC`.

`DYNAMIC` is a renderer/layout behavior family. It is separate from creative
subtitle mode, `creative_style`, `CreativePlan`, design systems, and style
profiles.
