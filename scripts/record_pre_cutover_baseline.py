"""Record pre-cutover baseline subtitle states across all 8 canonical benchmark videos."""
import json
import sys
from pathlib import Path
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from scripts.run_creative_plan_shadow_benchmark import CANONICAL_BENCHMARKS
from src.core.models import PipelineConfig, StyleConfig, LayoutConfig
from src.pipeline import run_pipeline

def state_to_dict(s):
    return {
        "start": round(s.start, 4),
        "end": round(s.end, 4),
        "text": " ".join(w.text for w in s.rendered_words),
        "is_entrance": s.is_caption_entrance,
        "enter_progress": round(s.caption_enter_progress, 4),
        "words": [
            {
                "text": w.text,
                "font_path": Path(w.resolved_font_path).name if w.resolved_font_path else None,
                "color": str(w.resolved_color),
                "glow_alpha": w.resolved_glow_alpha,
                "x": w.x,
                "y": w.y,
                "scale": round(w.scale, 4),
                "opacity": round(w.opacity, 4),
                "font_role": getattr(w.font_role, "value", str(w.font_role)),
            }
            for w in getattr(s, "rendered_words", [])
        ],
    }

def main():
    out_dir = REPO_ROOT / "benchmarks" / "baseline_states"
    out_dir.mkdir(parents=True, exist_ok=True)

    for item in CANONICAL_BENCHMARKS:
        vid_id = item["id"]
        vid_path = str(item["path"])
        print(f"Recording pre-cutover baseline for {vid_id}...")

        captured_states = []
        captured_style = []

        def fake_compose(*args, **kwargs):
            captured_states.extend(kwargs.get("states", []))
            captured_style.append(kwargs.get("style"))
            return "out.mp4"

        cfg = PipelineConfig(
            input_video=vid_path,
            output_video="out.mp4",
            style=StyleConfig(),
            layout=LayoutConfig(),
            style_v3=True,
            dynamic_captions=True,
            creative_style=True,
        )

        with patch("src.pipeline.compose", side_effect=fake_compose):
            run_pipeline(cfg)

        serialized = [state_to_dict(s) for s in captured_states]
        out_file = out_dir / f"{vid_id}_pre_cutover.json"
        with open(out_file, "w", encoding="utf-8") as f:
            json.dump(serialized, f, indent=2)

        print(f"  Saved {len(serialized)} states to {out_file.name}")

if __name__ == "__main__":
    main()
