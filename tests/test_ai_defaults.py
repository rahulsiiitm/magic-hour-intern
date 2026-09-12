"""Default AI execution and explicit offline opt-outs."""
from magic_hour_subtitles.cli import main
from magic_hour_subtitles.models import PipelineConfig, StyleConfig, LayoutConfig


def test_config_defaults_enable_planner_and_vision():
    config=PipelineConfig('in.mp4','out.mp4',StyleConfig(style_v3=True),LayoutConfig())
    assert config.ai_creative and config.ai_vision
    assert not config.ai_review


def test_disabling_planning_disables_vision():
    config=PipelineConfig('in.mp4','out.mp4',StyleConfig(),LayoutConfig(),ai_creative=False)
    assert not config.ai_creative and not config.ai_vision


def test_cli_defaults_and_independent_vision_opt_out():
    with main.make_context('subtitles',['in.mp4'],resilient_parsing=True) as ctx:
        assert ctx.params['ai_creative'] and ctx.params['ai_vision']
    with main.make_context('subtitles',['in.mp4','--no-ai-vision'],resilient_parsing=True) as ctx:
        assert ctx.params['ai_creative'] and not ctx.params['ai_vision']
    with main.make_context('subtitles',['in.mp4','--no-ai-creative'],resilient_parsing=True) as ctx:
        assert not ctx.params['ai_creative']
