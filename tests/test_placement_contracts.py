"""Stage B metadata validation only; no placement decisions are exercised."""
from dataclasses import FrozenInstanceError, replace
import ast
import importlib.util
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
import pytest

from magic_hour_subtitles._1_understanding.analysis_bundle import AnalysisBundle
from magic_hour_subtitles._1_understanding.analysis_cache import AnalysisManifest
from magic_hour_subtitles._1_understanding.occupancy.track import EMPTY_TRACK
from magic_hour_subtitles._3_creative.placement.contracts import (
    CandidateEvaluation, PlacementCandidate, PlacementIntent, PlacementScene,
)
from magic_hour_subtitles.core.models import FrameAnalysis, Placement


@pytest.fixture
def bundle():
    array = np.arange(24, dtype=np.uint8).reshape(4, 6)
    frames = tuple(FrameAnalysis(t, i, 6, 4, array, array, array)
                   for t, i in ((0., 0), (1., 30)))
    manifest = AnalysisManifest('analysis-manifest.v1', 'frame-analysis-npz.v1',
        'fixture', 1, 640, 360, 2., 30., (), (), ())
    return AnalysisBundle('analysis-bundle.v1', manifest, frames, EMPTY_TRACK, ())


@pytest.fixture
def candidate():
    return PlacementCandidate('seed:bottom', 'legacy-general.v1',
        Placement('bottom-center', 100, 200, 200, 60), (98, 198, 302, 262), 'layout.v1')


def test_frozen_metadata_and_borrowed_references(bundle, candidate):
    scene = PlacementScene(0, 0., 1., bundle, [1, 0])
    intent = PlacementIntent(['product', 'face'])
    evaluation = CandidateEvaluation(candidate, [['face_overlap', 'peak overlap exceeded']])
    for obj, field in ((scene, 'display_end'), (intent, 'protected_targets'),
                       (candidate, 'source'), (evaluation, 'cost')):
        with pytest.raises(FrozenInstanceError):
            setattr(obj, field, None)
    assert scene.analysis is bundle
    assert scene.analysis.frame_manifest is bundle.frame_manifest
    assert scene.analysis.occupancy_track is EMPTY_TRACK
    assert evaluation.candidate is candidate
    assert replace(candidate, candidate_id='another').placement is candidate.placement
    assert scene.sample_indices == (0, 1)
    assert intent.protected_targets == ('face', 'product')
    with pytest.raises(TypeError):
        evaluation.rejections[0][0] = 'other'


def test_defensive_collections(candidate, bundle):
    targets, indices = ['face'], [0]
    bounds = [98, 198, 302, 262]
    features, rejections, contributions = [['head', .1]], [['face', 'blocked']], [['head', .3]]
    severity = [2., .5]
    intent = PlacementIntent(targets)
    scene = PlacementScene(0, 0, 1, bundle, indices)
    measured = replace(candidate, visual_bbox=bounds)
    ev = CandidateEvaluation(candidate, rejections, features, contributions,
                             occupancy_severity=severity)
    targets.clear(); indices.clear(); bounds.clear(); severity.clear()
    features[0][1] = 9; rejections[0][1] = 'changed'; contributions[0][1] = 9
    assert intent.protected_targets == ('face',)
    assert scene.sample_indices == (0,)
    assert measured.visual_bbox == (98, 198, 302, 262)
    assert ev.features == (('head', .1),)
    assert ev.rejections == (('face', 'blocked'),)
    assert ev.contributions == (('head', .3),)
    assert ev.occupancy_severity == (2., .5)


@pytest.mark.parametrize('start,end', [(1, 0), (0, 0), (-1, 1), (0, 3),
                                     (float('nan'), 1), (0, float('inf'))])
def test_invalid_intervals(bundle, start, end):
    with pytest.raises(ValueError):
        PlacementScene(0, start, end, bundle)


@pytest.mark.parametrize('indices', [[0, 0], [-1], [2], [True], [.5]])
def test_invalid_sample_references(bundle, indices):
    with pytest.raises(ValueError):
        PlacementScene(0, 0, 1, bundle, indices)


@pytest.mark.parametrize('index', [-1, True, .5])
def test_invalid_caption_index(bundle, index):
    with pytest.raises(ValueError):
        PlacementScene(index, 0, 1, bundle)


@pytest.mark.parametrize('targets', [['face', 'face'], ['bottom-center'], [''], ['speaker']])
def test_invalid_intent(targets):
    with pytest.raises(ValueError):
        PlacementIntent(targets)


@pytest.mark.parametrize('bounds', [(0, 0, 0, 1), (0, 2, 1, 1), (0, 0, 1),
                                    (0, 0, float('inf'), 1), (float('nan'), 0, 1, 1)])
def test_invalid_visual_geometry(candidate, bounds):
    with pytest.raises(ValueError):
        replace(candidate, visual_bbox=bounds)


@pytest.mark.parametrize('field,value', [('width', 0), ('height', -1),
    ('x', float('nan')), ('y', float('inf')), ('text_alignment', 'unknown')])
def test_invalid_placement_geometry(candidate, field, value):
    with pytest.raises(ValueError):
        replace(candidate, placement=replace(candidate.placement, **{field: value}))


@pytest.mark.parametrize('field', ['candidate_id', 'source', 'geometry_revision'])
def test_candidate_identity_metadata(candidate, field):
    with pytest.raises(ValueError):
        replace(candidate, **{field: ' '})


def test_geometry_independent_of_anchor_identity(candidate):
    changed = replace(candidate, placement=replace(candidate.placement, x=120),
                      visual_bbox=(118, 198, 322, 262), geometry_revision='layout.v2')
    assert changed.candidate_id == candidate.candidate_id
    assert changed.placement.name == candidate.placement.name
    assert changed != candidate
    # Valid measured observations may still fail future containment constraints.
    assert replace(candidate, visual_bbox=(-2, -2, 20, 20)).visual_bbox[0] == -2


@pytest.mark.parametrize('field', ['features', 'contributions'])
@pytest.mark.parametrize('value', [float('nan'), float('inf'), -float('inf'), True])
def test_nonfinite_observations(candidate, field, value):
    with pytest.raises(ValueError):
        CandidateEvaluation(candidate, **{field: [('value', value)]})


@pytest.mark.parametrize('field', ['features', 'contributions', 'rejections'])
def test_duplicate_observation_names(candidate, field):
    value = 'detail' if field == 'rejections' else .2
    with pytest.raises(ValueError):
        CandidateEvaluation(candidate, **{field: [('same', value), ('same', value)]})


@pytest.mark.parametrize('severity', [(-1, 0), (0, -.1), (0, 1.1), (0, float('nan')),
                                      (float('inf'), 0), (0,)])
def test_invalid_occupancy_severity(candidate, severity):
    with pytest.raises(ValueError):
        CandidateEvaluation(candidate, occupancy_severity=severity)


def test_rejection_and_cost_semantics(candidate):
    for cost in (0., float('nan'), float('inf')):
        with pytest.raises(ValueError):
            CandidateEvaluation(candidate, [('face', 'blocked')], cost=cost)
    assert CandidateEvaluation(candidate).accepted
    assert CandidateEvaluation(candidate).cost is None
    assert not CandidateEvaluation(candidate, [('face', 'blocked')]).accepted
    assert CandidateEvaluation(candidate, cost=-.5).cost == -.5
    for bound in (0., 1.):
        # Summed overlapping regions can legitimately exceed one.
        assert CandidateEvaluation(candidate, occupancy_severity=(2., bound)).accepted


@pytest.mark.parametrize('cost', [float('nan'), float('inf'), True])
def test_invalid_accepted_cost(candidate, cost):
    with pytest.raises(ValueError):
        CandidateEvaluation(candidate, cost=cost)


def test_geometry_edge_overflow(candidate):
    with pytest.raises(ValueError):
        replace(candidate, placement=replace(candidate.placement, x=1e308, width=1e308))


def test_deterministic_serialization_and_value_roundtrip(candidate, bundle):
    intent = PlacementIntent(['person', 'face'])
    assert PlacementIntent(**json.loads(intent.to_json())) == intent
    data = json.loads(candidate.to_json())
    restored = PlacementCandidate(**{**data, 'placement': Placement(**data['placement'])})
    assert restored == candidate
    ev = CandidateEvaluation(candidate, features=[('z', .5), ('a', -.2)], cost=.3)
    assert ev.to_json() == replace(ev, features=list(reversed(ev.features))).to_json()
    data = json.loads(ev.to_json())
    restored_ev = CandidateEvaluation(**{**data, 'candidate': restored})
    assert restored_ev == ev
    assert restored_ev.to_json() == ev.to_json()
    scene = PlacementScene(0, 0, 1, bundle, [1, 0])
    data = json.loads(scene.to_json())
    assert data['analysis_manifest_key'] == bundle.frame_manifest.key
    assert data['source_frame_indices'] == [0, 30]
    assert scene.to_json() == PlacementScene(0, 0, 1, bundle, [0, 1]).to_json()
    assert 'person_map' not in scene.to_json()
    assert 'frame_analysis' not in scene.to_json()


@pytest.mark.parametrize('read_only', [False, True])
def test_construction_never_touches_analysis_buffers(bundle, candidate, read_only):
    array = bundle.frame_analysis[0].person_map
    if read_only:
        array.setflags(write=False)
    original = array.copy()
    writable = array.flags.writeable
    with patch('magic_hour_subtitles._1_understanding.vision.VisionAnalyzer.analyze', side_effect=AssertionError), \
         patch('cv2.VideoCapture', side_effect=AssertionError), \
         patch('magic_hour_subtitles._2_speech.transcription.transcribe', side_effect=AssertionError), \
         patch('magic_hour_subtitles._1_understanding.analysis_cache.AnalysisCache.write', side_effect=AssertionError):
        scene = PlacementScene(0, 0, 1, bundle, [0])
        scene.to_json()
        CandidateEvaluation(candidate).to_json()
    assert scene.analysis.frame_analysis[0].person_map is array
    assert array.flags.writeable == writable
    np.testing.assert_array_equal(array, original)


def test_contract_module_has_no_runtime_project_dependency_or_io():
    # Isolate this module from the pre-existing package __init__ re-exports.
    path = Path(__file__).parents[1] / 'magic_hour_subtitles/_3_creative/placement/contracts.py'
    tree = ast.parse(path.read_text(encoding='utf-8'))
    imports = [node for node in tree.body if isinstance(node, (ast.Import, ast.ImportFrom))]
    assert all(not (isinstance(node, ast.ImportFrom) and (node.module or '').startswith('magic_hour_subtitles'))
               for node in imports)
    spec = importlib.util.spec_from_file_location('_placement_contracts_isolated', path)
    module = importlib.util.module_from_spec(spec)
    code = compile(tree, str(path), 'exec')
    sys.modules[spec.name] = module
    try:
        with patch('builtins.open', side_effect=AssertionError), \
             patch('pathlib.Path.open', side_effect=AssertionError), \
             patch('cv2.VideoCapture', side_effect=AssertionError):
            exec(code, module.__dict__)
            assert module.PlacementIntent().protected_targets == ('face',)
    finally:
        del sys.modules[spec.name]
