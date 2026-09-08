import ast
import json
from pathlib import Path
import unittest
from scripts.creative_editing import CreativeSegment, associate, shot_intervals, validate_timeline


class CreativeTests(unittest.TestCase):
    def test_serialization_observation_separate_from_interpretation(self):
        s=CreativeSegment(0,1,observation='Cut',creative_reason='May punctuate a phrase')
        r=json.loads(json.dumps(s.to_dict()));self.assertEqual(r['duration'],1)
        self.assertNotEqual(r['observation'],r['creative_reason'])

    def test_invalid_intervals(self):
        for a,b in ((1,0),(-1,2),(1,1),(0,float('nan'))):
            with self.assertRaises(ValueError): CreativeSegment(a,b).to_dict()

    def test_order_overlap_and_duration(self):
        validate_timeline([CreativeSegment(0,1),CreativeSegment(1,2)],2)
        for intervals in ([(1,2),(0,1)],[(0,1.5),(1,2)],[(0,3)]):
            with self.assertRaises(ValueError): validate_timeline([CreativeSegment(a,b) for a,b in intervals],2)

    def test_shots_suppress_nearby_candidates(self):
        self.assertEqual(shot_intervals([.1,1,1.1,2],3),[(0,1),(1,2),(2,3)])
        with self.assertRaises(ValueError):shot_intervals([4],3)

    def test_music_and_semantic_association(self):
        events=[dict(time=1.1,type='onset'),dict(time=1.5,type='speech_end')]
        self.assertEqual(associate(1,events)[0]['type'],'onset')
        self.assertEqual(associate(1.5,events)[0]['type'],'speech_end')
        self.assertEqual(associate(3,events),[])

    def test_text_roles(self):
        self.assertEqual(CreativeSegment(0,1,typography_role='EDITORIAL_SERIF').to_dict()['typography_role'],'EDITORIAL_SERIF')
        with self.assertRaises(ValueError):CreativeSegment(0,1,typography_role='invented').to_dict()

    def test_production_isolation(self):
        for path in (Path(__file__).resolve().parents[1]/'magic_hour_subtitles').glob('*.py'):
            for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
                if isinstance(node,ast.ImportFrom): self.assertNotIn('creative_editing',node.module or '')
                if isinstance(node,ast.Import): self.assertTrue(all('creative_editing' not in n.name for n in node.names))


if __name__=='__main__':unittest.main()
