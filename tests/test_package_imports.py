"""Canonical modules must import without the removed root alias loader."""
import subprocess
import sys

import pytest


@pytest.mark.parametrize('module', [
    'src.core.models', 'src._2_speech.caption_chunker',
    'src._3_creative.creative_plan', 'src._3_creative.creative_plan_io',
    'src._5_render.compositor', 'src.pipeline', 'web.server',
])
def test_canonical_import_in_fresh_process(module):
    result = subprocess.run([sys.executable, '-c', f'import {module}'],
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr


def test_product_cli_does_not_expose_renderer_generations():
    from click.testing import CliRunner
    from src.cli import main
    help_result = CliRunner().invoke(main, ['--help'])
    assert help_result.exit_code == 0
    assert '--style ' not in help_result.output
    assert '--subtitle-mode' in help_result.output
