"""Default AI execution and explicit offline opt-outs."""
from magic_hour_subtitles.cli import main
from magic_hour_subtitles.core.models import PipelineConfig, StyleConfig, LayoutConfig
from magic_hour_subtitles.core.contracts import CaptionStyleMode


def test_config_defaults_disable_planner_and_vision():
    config = PipelineConfig('in.mp4', 'out.mp4', StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC), LayoutConfig())
    assert not config.ai_creative and not config.ai_vision
    assert not config.ai_review


def test_explicit_ai_creative_enables_planner_and_vision():
    config = PipelineConfig('in.mp4', 'out.mp4', StyleConfig(caption_style_mode=CaptionStyleMode.DYNAMIC), LayoutConfig(), ai_creative=True)
    assert config.ai_creative and config.ai_vision
    assert not config.ai_review


def test_cli_defaults_and_independent_vision_opt_out():
    with main.make_context('subtitles',['in.mp4'],resilient_parsing=True) as ctx:
        assert ctx.params['ai_creative'] and ctx.params['ai_vision']
    with main.make_context('subtitles',['in.mp4','--no-ai-vision'],resilient_parsing=True) as ctx:
        assert ctx.params['ai_creative'] and not ctx.params['ai_vision']
    with main.make_context('subtitles',['in.mp4','--no-ai-creative'],resilient_parsing=True) as ctx:
        assert not ctx.params['ai_creative']
