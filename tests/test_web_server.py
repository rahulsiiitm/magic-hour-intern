from pathlib import Path

from web.server import build_pipeline_config


def test_creative_uses_profile_routing_without_free_form_planner(tmp_path):
    config = build_pipeline_config(
        Path("input.mp4"),
        tmp_path / "output.mp4",
        {"engine": "creative", "preset": "auto"},
        device="cpu",
        compute_type="int8",
    )

    assert config.auto_classify_content is True
    assert config.creative_style is True
    assert config.dynamic_captions is True
    assert config.ai_creative is False
    assert config.ai_vision is True
    assert config.ai_palette is True
    assert config.caption_style_preset is None


def test_manual_preset_overrides_creative_auto_template(tmp_path):
    config = build_pipeline_config(
        Path("input.mp4"),
        tmp_path / "output.mp4",
        {"engine": "creative", "preset": "handwritten_hero"},
        device="cpu",
        compute_type="int8",
    )

    assert config.auto_classify_content is True
    assert config.caption_style_preset == "handwritten_hero"


def test_normal_does_not_enable_profile_routing(tmp_path):
    config = build_pipeline_config(
        Path("input.mp4"),
        tmp_path / "output.mp4",
        {"engine": "normal", "preset": "auto"},
        device="cpu",
        compute_type="int8",
    )

    assert config.auto_classify_content is False
    assert config.ai_palette is False
    assert config.creative_style is False
    assert config.dynamic_captions is True
    assert config.ai_creative is False


def test_studio_catalog_uses_production_template_ids():
    from unittest.mock import Mock
    from web.server import StudioRequestHandler
    from src._3_creative.style.template_registry import LAUNCH_TEMPLATE_IDS
    handler = Mock()
    StudioRequestHandler.handle_presets(handler)
    payload = handler.send_json.call_args.args[0]
    assert [item["id"] for item in payload["presets"]] == ["auto", *LAUNCH_TEMPLATE_IDS]
