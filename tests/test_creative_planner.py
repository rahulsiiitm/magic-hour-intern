import copy
import json
from pathlib import Path
import unittest
from scripts.creative_planner import CreativeContext,CreativePlanner,semantic_features,validate_plan
from scripts.evaluate_creative_planner import build_context,event_matches


class PlannerTests(unittest.TestCase):
    def context(self,confidence=.9,text='friends share a reaction',importance=.5):
        return CreativeContext(9,semantic_beats=[dict(start=i,end=i+3,text=text,importance=importance,confidence=confidence) for i in (0,3,6)],
                               available_shots=[dict(kind='face',subject='person',confidence=confidence),dict(kind='other',subject='people',confidence=confidence)])

    def test_context_and_decision_serialization(self):
        c=self.context();self.assertEqual(json.loads(json.dumps(c.to_dict())),c.to_dict())
        d=CreativePlanner().plan(c)[0];self.assertEqual(json.loads(json.dumps(d.to_dict())),d.to_dict())

    def test_deterministic_and_ordered(self):
        c=self.context();a=CreativePlanner().plan(c);self.assertEqual(a,CreativePlanner().plan(c));validate_plan(a,9)
        with self.assertRaises(ValueError):validate_plan(list(reversed(a)),9)

    def test_low_confidence_conservative(self):
        ds=CreativePlanner().plan(self.context(.1));self.assertTrue(all(d.visual_action=='HOLD_SHOT' for d in ds))
        self.assertTrue(all(d.emphasis_strength==0 for d in ds))

    def test_scenic_restraint_and_no_invented_title(self):
        c=CreativeContext(7,available_shots=[dict(kind='scenic',subject='river',confidence=.9)])
        ds=CreativePlanner().plan(c);self.assertEqual(ds[0].visual_action,'SLOW_HOLD')
        self.assertTrue(all(d.typography_role=='NO_TEXT' for d in ds))

    def test_semantic_importance_influences_emphasis(self):
        a=CreativePlanner().plan(self.context(importance=.2))[0]
        b=CreativePlanner().plan(self.context(importance=.9))[0]
        self.assertGreater(b.emphasis_strength,a.emphasis_strength)

    def test_prosody_influences_motion(self):
        c=self.context();a=CreativePlanner().plan(c)[0]
        c.prosody_timeline=[dict(start=0,end=9,relative_energy=1,energy_rise=1,relative_rate=1,confidence=.9)]
        b=CreativePlanner().plan(c)[0];self.assertGreater(b.emphasis_strength,a.emphasis_strength)
        self.assertGreater(b.motion_profile['pacing'],a.motion_profile['pacing'])

    def test_verified_music_moves_candidate_unverified_does_not(self):
        c=CreativeContext(10,available_shots=[dict(kind='scenic',subject='river',confidence=.9)])
        c.music_timeline=[dict(time=3.2,strength=1,confidence=.9)]
        self.assertEqual(CreativePlanner().plan(c)[0].end,3.2)
        c.music_timeline[0]['confidence']=.2;self.assertEqual(CreativePlanner().plan(c)[0].end,3.)

    def test_face_reflection_holds_and_serif_role(self):
        ds=CreativePlanner().plan(self.context(text='I feel alone and afraid',importance=.8))
        self.assertTrue(all(d.visual_action=='STAY_ON_PRIMARY' for d in ds))
        self.assertEqual(ds[0].typography_role,'EDITORIAL_SERIF')

    def test_concept_intent_and_visual_context(self):
        self.assertEqual(semantic_features('friends together')['concept'],'people sharing an activity')
        c=self.context();self.assertTrue(any(d.broll_intent['should_use'] for d in CreativePlanner().plan(c)))
        c.available_shots=[];self.assertTrue(all(d.visual_action=='HOLD_SHOT' for d in CreativePlanner().plan(c)))

    def test_no_reference_leakage(self):
        r=dict(duration=3,segments=[dict(start=0,end=3,shot_type='scenic shot',visual_subject='river',speech_status='unreliable',
                    editorial_action='CUT_TO_BROLL',typography_role='HANDWRITTEN_ACCENT',creative_reason='secret',hero_phrase='secret')],
               acoustic=dict(words=[],onsets=[],prosody=dict(segments=[])),shot_candidates=[1])
        a=build_context(r);b=copy.deepcopy(r)
        b['segments'][0].update(start=.2,end=2.8,editorial_action='NO_ACTION',typography_role='DISPLAY_HERO',creative_reason='changed',hero_phrase='changed')
        b['shot_candidates']=[2];self.assertEqual(a,build_context(b))
        self.assertNotIn('secret',json.dumps(a.to_dict()))

    def test_matching_one_to_one(self):
        self.assertEqual(event_matches([1,1.1],[1])['matches'],1)

    def test_no_production_planner_dependency(self):
        for p in (Path(__file__).resolve().parents[1]/'magic_hour_subtitles').glob('*.py'):
            self.assertNotIn('creative_planner',p.read_text(encoding='utf-8'))


if __name__=='__main__':unittest.main()
