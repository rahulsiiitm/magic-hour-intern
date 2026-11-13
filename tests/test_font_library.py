"""Complete bundled-library coverage without model downloads or network access."""
import hashlib
import json
from dataclasses import replace

import pytest

from magic_hour_subtitles._3_creative.typography.typography import FONT_REGISTRY, FONTS_DIR, creative_font_catalog, load_font
from magic_hour_subtitles._3_creative.planning.creative_planning.contracts import VideoDirection


@pytest.mark.parametrize('key', sorted(FONT_REGISTRY))
def test_every_font_has_semantics_license_and_loadable_face(key):
    font=FONT_REGISTRY[key]
    assert font.key == key and font.path.is_file()
    assert font.family and font.category and font.semantic_tags and font.cautions
    assert set(font.recommended_roles) <= {'PRIMARY','KEYWORD'} and font.recommended_roles
    assert 1 <= font.weight <= 1000
    assert (FONTS_DIR/font.license_file).is_file()
    assert load_font(str(font.path),32).getlength('Make words matter') > 0
    assert VideoDirection.parse(dict(fonts=[key],palette=['#FFFFFF'],mood='validation')).fonts == (key,)
    for tag,low,default,high in font.variable_axes:
        assert len(tag)==4 and low <= default <= high


def test_manifest_covers_every_file_and_hash():
    manifest=json.loads((FONTS_DIR/'catalog.json').read_text(encoding='utf-8'))
    rows=manifest['fonts']
    assert len(rows)==len({row['key'] for row in rows})
    assert {row['path'] for row in rows} == {p.relative_to(FONTS_DIR).as_posix() for p in FONTS_DIR.rglob('*.ttf')}
    for row in rows:
        assert row['sha256']==hashlib.sha256((FONTS_DIR/row['path']).read_bytes()).hexdigest()
        assert FONT_REGISTRY[row['key']].family==row['family']


def test_catalog_excludes_missing_fonts_and_shares_family_metadata(monkeypatch):
    key='library_bungee_bungee_regular'
    original=FONT_REGISTRY[key]
    fonts,families=creative_font_catalog()
    assert key in fonts and families[original.family]['recommended_roles']==['KEYWORD']
    assert families[original.family]['tags']
    monkeypatch.setitem(FONT_REGISTRY,key,replace(original,path=FONTS_DIR/'absent.ttf'))
    fonts,_=creative_font_catalog()
    assert key not in fonts


def test_contextual_direction_receives_entire_semantic_catalog():
    from magic_hour_subtitles._3_creative.planning.caption_analysis import analyze_captions
    from magic_hour_subtitles._3_creative.planning.creative_planning.planner import plan_creative
    from magic_hour_subtitles.core.models import Caption,Word,VideoInfo
    key='library_bungee_bungee_regular'
    captured=[]
    class Provider:
        vision_model=None
        def request(self,stage,instruction,payload,images=()):
            if stage=='direction':
                captured.append(payload)
                return dict(fonts=[key],palette=['#FFFFFF'],mood='playful')
            line=dict(word_start=0,word_end=1,primary_font=key,keyword_font=key,
                      primary_scale=1,keyword_scale=1,primary_color='#FFFFFF',keyword_color='#FFFFFF',alignment='center')
            return dict(treatments=[dict(caption_id=0,lines=[line],emphasis=[],anchor='center',uppercase=False,animation='none')])
    plans=analyze_captions([Caption([Word('Hello',0,1)])])
    treatments,_=plan_creative(Provider(),plans,VideoInfo(1280,720,30,2))
    assert set(captured[0]['font_families']) == {f.family for f in FONT_REGISTRY.values()}
    assert all(k in FONT_REGISTRY for k in captured[0]['fonts'])
    assert key in captured[0]['font_families']['Bungee']['keys']
    assert captured[0]['font_families']['Bungee']['category'] == 'display-sans'
    assert treatments[0].lines[0].primary_font == key


def _load_setup_module():
    import importlib.util
    from pathlib import Path
    path = Path(__file__).resolve().parents[1] / 'setup.py'
    spec = importlib.util.spec_from_file_location('mhs_setup', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_packaging_excludes_fonts_with_pending_license():
    setup_module = _load_setup_module()
    pending = setup_module.pending_license_families(FONTS_DIR)
    assert 'Druk_Wide' in pending
    assert 'Helvetica_Now_Display' not in pending and 'Inter' not in pending and 'Passion_One' not in pending


def test_template_with_missing_font_fails_clearly(monkeypatch, tmp_path):
    from magic_hour_subtitles._3_creative.style.template_registry import TEMPLATE_CATALOG, resolve_production_template
    key = TEMPLATE_CATALOG['pastor'].preset.hero_font
    monkeypatch.setitem(FONT_REGISTRY, key, replace(FONT_REGISTRY[key], path=tmp_path / 'absent.ttf'))
    with pytest.raises(FileNotFoundError, match=f"'pastor' needs font '{key}'"):
        resolve_production_template(explicit_template='pastor')


def test_wheel_build_drops_fonts_left_by_an_earlier_build(tmp_path, monkeypatch):
    from setuptools import Distribution
    setup_module = _load_setup_module()
    monkeypatch.setattr(setup_module.build_py, 'run', lambda self: None)  # assets step only
    stale = tmp_path / 'magic_hour_subtitles' / 'assets' / 'fonts' / 'Druk_Wide' / 'stale.ttf'
    stale.parent.mkdir(parents=True)
    stale.write_bytes(b'old build')
    command = setup_module.BuildPyWithAssets(Distribution())
    command.build_lib = str(tmp_path)
    command.run()
    fonts = tmp_path / 'magic_hour_subtitles' / 'assets' / 'fonts'
    assert not (fonts / 'Druk_Wide').exists()
    assert (fonts / 'Inter').is_dir()
