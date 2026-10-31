"""Canonical imports and runtime dependency boundaries."""
import ast
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.parametrize('module', [
    'magic_hour_subtitles.core.models', 'magic_hour_subtitles._2_speech.caption_chunker',
    'magic_hour_subtitles._3_creative.creative_plan', 'magic_hour_subtitles._3_creative.creative_plan_io',
    'magic_hour_subtitles._5_render.compositor', 'magic_hour_subtitles.pipeline', 'web.server',
    'magic_hour_subtitles._3_creative.motion.motion_style_plan',
    'magic_hour_subtitles._3_creative.motion.motion_sequence_plan',
    'magic_hour_subtitles._3_creative.motion.keyframe_motion', 'magic_hour_subtitles._4_layout.keyframe_sampling',
])
def test_canonical_import_in_fresh_process(module):
    result = subprocess.run([sys.executable, '-c', f'import {module}'],
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr


def test_product_cli_does_not_expose_renderer_generations():
    from click.testing import CliRunner
    from magic_hour_subtitles.cli import main
    help_result = CliRunner().invoke(main, ['--help'])
    assert help_result.exit_code == 0
    assert '--style ' not in help_result.output
    assert '--subtitle-mode' in help_result.output


def test_current_template_registry_has_only_product_ids():
    from magic_hour_subtitles._3_creative.style.template_registry import (CLI_ONLY_TEMPLATE_IDS, DRAFT_TEMPLATE_IDS,
                                                         FINAL_TEMPLATE_IDS, MANUAL_TEMPLATE_IDS, TEMPLATE_CATALOG)
    assert set(TEMPLATE_CATALOG) == {'normal-subtitle', *MANUAL_TEMPLATE_IDS,
                                     *CLI_ONLY_TEMPLATE_IDS}
    assert set(MANUAL_TEMPLATE_IDS) == {*FINAL_TEMPLATE_IDS, *DRAFT_TEMPLATE_IDS}
    assert not set(DRAFT_TEMPLATE_IDS) & set(FINAL_TEMPLATE_IDS)
    assert not set(CLI_ONLY_TEMPLATE_IDS) & set(MANUAL_TEMPLATE_IDS)


@pytest.mark.parametrize('relative_path,forbidden', [
    ('magic_hour_subtitles/_4_layout/layout.py', {
        'AnimationProfileId', 'CaptionIntent', 'CaptionTreatmentDirector',
    }),
    ('magic_hour_subtitles/_5_render', {
        'ContentCategory', 'FontCategory', 'VideoGenre', 'MotionStylePlan',
        'MotionProvenance', 'adapt_template_plans', 'TEMPLATE_CATALOG',
        'redline_kinetic',
    }),
])
def test_runtime_layers_do_not_reinterpret_creative_decisions(relative_path, forbidden):
    path = Path(__file__).parents[1] / relative_path
    files = sorted(path.glob('*.py')) if path.is_dir() else [path]
    assert files
    violations = []
    for file in files:
        tree = ast.parse(file.read_text(encoding='utf-8'))
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                symbol = node.id
            elif isinstance(node, ast.Attribute):
                symbol = node.attr
            elif isinstance(node, ast.alias):
                symbol = node.name.rsplit('.', 1)[-1]
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                symbol = node.value
            else:
                continue
            if symbol in forbidden:
                violations.append(f'{file.name}:{node.lineno}: {symbol}')
    assert not violations, '\n'.join(violations)
