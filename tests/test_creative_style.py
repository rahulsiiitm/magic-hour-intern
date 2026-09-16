import unittest
from dataclasses import replace
from src._3_creative.style.creative_style import *
from src._3_creative.semantics.creative_intent import resolve_creative_intent
from src._3_creative.planning.caption_analysis import analyze_captions
from src._4_layout.layout import LayoutEngine, resolve_visual_config
from src.core.models import Word, Caption, VideoInfo, StyleConfig, LayoutConfig


class ComposerTests(unittest.TestCase):
    def setUp(self):
        self.video = VideoInfo(720,1280,30,3)
        self.style,self.layout=resolve_visual_config(self.video,StyleConfig(style_v3=True),LayoutConfig(max_lines=2,position='bottom-center-safe'))

    def build(self,text,category):
        plan=analyze_captions([Caption([Word(t,i*.4,i*.4+.3,aligned_start=i*.4,aligned_end=i*.4+.3) for i,t in enumerate(text.split())])])[0]
        intent=resolve_creative_intent(plan,category=category)
        args=(intent,plan,video_style_identity(category),self.video,self.style,self.layout)
        return plan,args,compose_style(*args)

    def test_deterministic_and_identity_coherent(self):
        plan,args,result=self.build('gaming laptop','product-tech')
        self.assertEqual(result,compose_style(*args))
        neutral=replace(args[0],mode=Mode.NEUTRAL,emphasis_span=())
        quiet=compose_style(neutral,*args[1:])
        self.assertEqual(result[3]['video_identity'],quiet[3]['video_identity'])

    def test_compatible_intents(self):
        for text,cat,animation in [('and when someone reacts','podcast-interview','SOFT_FADE'),('gaming laptop','product-tech','PHRASE_LAND'),('What?','gaming-stream','IMPACT_POP'),('no accidents','cinematic-story','PHRASE_LAND')]:
            _,_,r=self.build(text,cat)
            self.assertFalse(r[3]['fallback'])
            self.assertEqual(r[3]['animation'],animation)
            self.assertLessEqual(r[1].max_lines,2)

    def test_parameter_bounds_and_timing(self):
        plan,args,r=self.build('gaming laptop','product-tech')
        before=[vars(w).copy() for w in plan.caption.words]
        states=LayoutEngine(self.video,*r[:3]).build_dynamic_states([plan])
        self.assertEqual(before,[vars(w) for w in plan.caption.words])
        for state in states:
            for word in state.rendered_words:
                self.assertGreaterEqual(state.start+1e-8,word.aligned_start+.03)
        self.assertLessEqual(r[0].editorial_scale,1.36)
        self.assertTrue(all(0<=a<=110 and 0<=b<=110 for a,b,_ in GLOWS.values()))

    def test_stable_invalid_and_geometry_fallback(self):
        plan,args,_=self.build('gaming laptop','product-tech')
        invalid=compose_style(None,*args[1:])
        self.assertEqual(invalid[0],self.style)
        self.assertTrue(invalid[3]['fallback'])
        self.assertEqual(invalid,compose_style(None,*args[1:]))
        unsafe=compose_style(*args[:3],self.video,replace(self.style,font_size=500),self.layout)
        self.assertTrue(unsafe[3]['fallback'])

    def test_reflective_speech_not_punch(self):
        """Lines with cinematic trigger words must not become PUNCH even if short."""
        from src._3_creative.semantics.creative_intent import resolve_creative_intent, CreativeIntentMode
        plan, _, result = self.build('fear disappears', 'gaming-stream')
        intent = resolve_creative_intent(plan, category='gaming-stream')
        # Has cinematic token ('fear', 'disappears') => must NOT be PUNCH
        self.assertNotEqual(intent.mode, CreativeIntentMode.PUNCH)

    def test_cinematic_fires_outside_cinematic_category(self):
        """CINEMATIC intent is not gated on video category; reflective tokens in any category promote it."""
        from src._3_creative.semantics.creative_intent import resolve_creative_intent, CreativeIntentMode
        plan, _, result = self.build('that feeling never disappears', 'product-tech')
        intent = resolve_creative_intent(plan, category='product-tech')
        # 'feeling'/'disappears' are cinematic triggers => CINEMATIC regardless of category
        self.assertEqual(intent.mode, CreativeIntentMode.CINEMATIC)

    def test_one_repeat_allowed(self):
        """A→A is permitted: same animation on back-to-back captions is fine (anim_run=1)."""
        plan, args, result = self.build('gaming laptop', 'product-tech')
        first_anim = result[3].get('animation')
        # Second caption with anim_run=1 must NOT switch
        r2 = compose_style(*args, prev_animation=first_anim, anim_run=1)
        if not r2[3]['fallback']:
            self.assertEqual(r2[3]['animation'], first_anim,
                             'anim_run=1 must allow the repeat (A→A is fine)')

    def test_third_identical_is_replaced(self):
        """A→A→A is forbidden: third consecutive triggers an alternate (anim_run=2)."""
        plan, args, result = self.build('gaming laptop', 'product-tech')
        first_anim = result[3].get('animation')
        if result[3]['fallback'] or first_anim is None:
            return
        r3 = compose_style(*args, prev_animation=first_anim, anim_run=2)
        if not r3[3]['fallback']:
            self.assertNotEqual(r3[3]['animation'], first_anim,
                                'anim_run=2 must break the run (A→A→? != A)')

    def test_scheduler_deterministic(self):
        """compose_style with the same (prev_animation, anim_run) always yields the same result."""
        plan, args, result = self.build('gaming laptop', 'product-tech')
        first_anim = result[3].get('animation')
        r_a = compose_style(*args, prev_animation=first_anim, anim_run=2)
        r_b = compose_style(*args, prev_animation=first_anim, anim_run=2)
        self.assertEqual(r_a[3]['animation'], r_b[3]['animation'])

    def test_punch_word_only_on_exclamation_triggers(self):
        """PUNCH requires explicit high-arousal signal; neutral short phrases stay NEUTRAL/EMPHASIS."""
        from src._3_creative.semantics.creative_intent import resolve_creative_intent, CreativeIntentMode
        plan, _, _ = self.build('kind of', 'product-tech')
        intent = resolve_creative_intent(plan, category='product-tech')
        self.assertNotEqual(intent.mode, CreativeIntentMode.PUNCH)

