import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from PIL import Image
from magic_hour_subtitles.content_classification import GenreCandidate, GenrePrediction, GenreFusion, RepresentativeFrame, VideoGenre
from magic_hour_subtitles.ffmpeg import run_ffmpeg
from magic_hour_subtitles.visual_genre import (
    CategoryVisualGenreClassifier,
    LocalCLIPCategoryModel,
    LocalCLIPGenreModel,
    OpenCVFrameDecoder,
    SemanticVisualGenreClassifier,
    VISUAL_CATEGORY_PROMPTS,
    classify_video_visual,
    make_contact_sheet,
)


def _ffmpeg_available() -> bool:
    try:
        from magic_hour_subtitles.ffmpeg import get_ffmpeg_exe
        get_ffmpeg_exe()
        return True
    except Exception:
        return False


def _cv2_available() -> bool:
    try:
        import cv2  # noqa: F401
        return True
    except ImportError:
        return False


class VisualGenreTests(unittest.TestCase):
    @unittest.skipUnless(_ffmpeg_available() and _cv2_available(),
                         "FFmpeg or cv2 not available in this environment")
    def test_real_decoder_portrait_landscape_and_short(self):

        with tempfile.TemporaryDirectory() as temp:
            for width, height, duration in ((90, 160, 5), (160, 90, 5), (90, 160, .2)):
                path = Path(temp) / 'video.mp4'
                run_ffmpeg('-v', 'error', '-y', '-f', 'lavfi', '-i',
                           f'color=red:s={width}x{height}:r=10:d={duration}', str(path))
                frames = OpenCVFrameDecoder().decode(path, duration)
                again = OpenCVFrameDecoder().decode(path, duration)
                self.assertEqual(len(frames), 5 if duration == 5 else 1)
                self.assertEqual([f.timestamp for f in frames], [f.timestamp for f in again])
                self.assertEqual(len({f.timestamp for f in frames}), len(frames))
                self.assertTrue(all(0 <= f.timestamp < duration for f in frames))
                self.assertEqual(frames[0].image.size, (width, height))

    def test_decode_failure_is_unknown(self):
        decoder = Mock()
        decoder.decode.side_effect = OSError('invalid')
        self.assertIs(classify_video_visual('bad', 5, decoder=decoder).genre, VideoGenre.UNKNOWN)

    def test_contact_sheet_geometry(self):
        frames = [RepresentativeFrame(i, Image.new('RGB', (100, 200), 'red')) for i in range(5)]
        sheet = make_contact_sheet(frames)
        self.assertEqual(sheet.size, (768, 512))
        self.assertEqual(sheet.tobytes(), make_contact_sheet(frames).tobytes())
        for i in range(5):
            self.assertEqual(sheet.getpixel((i % 3 * 256 + 128, i // 3 * 256 + 128)), (255, 0, 0))
        self.assertNotEqual(sheet.getpixel((0, 128)), (255, 0, 0))
        with self.assertRaises(ValueError):
            make_contact_sheet([])

    def test_provider_input_and_sorted_candidates(self):
        frames = (RepresentativeFrame(0, Image.new('RGB', (20, 30))),)
        model = Mock()
        model.classify.return_value = (GenreCandidate(VideoGenre.GAMEPLAY, .61), GenreCandidate(VideoGenre.SPORTS_HIGHLIGHT, .82))
        prediction = SemanticVisualGenreClassifier(model).classify(frames)
        model.classify.assert_called_once_with(frames)
        self.assertIs(prediction.genre, VideoGenre.SPORTS_HIGHLIGHT)
        self.assertEqual(prediction.candidates[0].score, .82)

    def test_unknown_exception_and_invalid_candidates(self):
        frames = (RepresentativeFrame(0, Image.new('RGB', (20, 30))),)
        model = Mock()
        model.classify.return_value = (GenreCandidate(VideoGenre.GAMEPLAY, .60), GenreCandidate(VideoGenre.SPORTS_HIGHLIGHT, .601))
        self.assertIs(SemanticVisualGenreClassifier(model).classify(frames).genre, VideoGenre.UNKNOWN)
        model.classify.side_effect = RuntimeError('inference failed')
        self.assertIs(SemanticVisualGenreClassifier(model).classify(frames).genre, VideoGenre.UNKNOWN)
        self.assertIs(SemanticVisualGenreClassifier(model).classify(()).genre, VideoGenre.UNKNOWN)
        with self.assertRaises(ValueError):
            GenreCandidate(VideoGenre.GAMEPLAY, 1.1)

    def test_missing_model_is_local_only(self):
        frames = (RepresentativeFrame(0, Image.new('RGB', (20, 30))),)
        with patch('transformers.CLIPProcessor.from_pretrained', side_effect=OSError('missing')) as loader:
            prediction = SemanticVisualGenreClassifier(LocalCLIPGenreModel()).classify(frames)
        self.assertIs(prediction.genre, VideoGenre.UNKNOWN)
        self.assertTrue(loader.call_args.kwargs['local_files_only'])

    def test_production_visual_classifier_uses_coarse_category_candidates(self):
        frames = (RepresentativeFrame(0, Image.new('RGB', (20, 30))),)
        model = Mock()
        model.classify.return_value = (
            GenreCandidate(VideoGenre.PRODUCT_SHOWCASE, .72),
            GenreCandidate(VideoGenre.EDUCATIONAL_EXPLAINER, .68),
        )
        prediction = CategoryVisualGenreClassifier(model).classify(frames)
        self.assertIs(prediction.genre, VideoGenre.PRODUCT_SHOWCASE)
        self.assertIn("visual:category-margin=0.0400", prediction.evidence)

    def test_production_visual_classifier_abstains_on_category_ambiguity(self):
        frames = (RepresentativeFrame(0, Image.new('RGB', (20, 30))),)
        model = Mock()
        model.classify.return_value = (
            GenreCandidate(VideoGenre.PODCAST, .6500),
            GenreCandidate(VideoGenre.TALKING_HEAD_EXPLAINER, .6495),
        )
        prediction = CategoryVisualGenreClassifier(model).classify(frames)
        self.assertIs(prediction.genre, VideoGenre.UNKNOWN)

    def test_classify_video_visual_uses_category_classifier_by_default(self):
        frames = (RepresentativeFrame(0, Image.new('RGB', (20, 30))),)
        decoder = Mock()
        decoder.decode.return_value = frames
        expected = GenrePrediction(VideoGenre.PODCAST, .8)
        with patch.object(CategoryVisualGenreClassifier, 'classify', return_value=expected) as classify:
            prediction = classify_video_visual('video.mp4', 10, decoder=decoder)
        self.assertIs(prediction, expected)
        classify.assert_called_once_with(frames)

    def test_coarse_category_model_loads_only_local_assets(self):
        frames = (RepresentativeFrame(0, Image.new('RGB', (20, 30))),)
        with patch('transformers.CLIPProcessor.from_pretrained', side_effect=OSError('missing')) as loader:
            prediction = CategoryVisualGenreClassifier(LocalCLIPCategoryModel()).classify(frames)
        self.assertIs(prediction.genre, VideoGenre.UNKNOWN)
        self.assertTrue(loader.call_args.kwargs['local_files_only'])
        self.assertFalse(loader.call_args.kwargs['use_fast'])

    def test_coarse_category_model_caches_text_features(self):
        import torch

        frames = (RepresentativeFrame(0, Image.new('RGB', (20, 30))),)
        processor = Mock()
        prompt_count = sum(len(items) for items in VISUAL_CATEGORY_PROMPTS.values())
        processor.side_effect = lambda **kwargs: (
            {
                'input_ids': torch.ones((prompt_count, 2), dtype=torch.long),
                'attention_mask': torch.ones((prompt_count, 2), dtype=torch.long),
            }
            if 'text' in kwargs else
            {'pixel_values': torch.ones((1, 3, 2, 2))}
        )
        model = Mock()
        model.cpu.return_value = model
        model.eval.return_value = model
        model.get_text_features.return_value = torch.ones((prompt_count, 2))
        model.get_image_features.return_value = torch.ones((1, 2))
        with (
            patch('transformers.CLIPProcessor.from_pretrained', return_value=processor),
            patch('transformers.CLIPModel.from_pretrained', return_value=model),
        ):
            classifier = LocalCLIPCategoryModel()
            classifier.classify(frames)
            classifier.classify(frames)
        model.get_text_features.assert_called_once()
        self.assertEqual(model.get_image_features.call_count, 2)

    def test_category_support_and_visual_rescue(self):
        t = GenrePrediction(VideoGenre.PRODUCT_REVIEW, .75)
        v = GenrePrediction(VideoGenre.TECH_DEMO, .80)
        self.assertGreater(GenreFusion().fuse(t, v).confidence, .75)
        rescue = GenreFusion().fuse(GenrePrediction(VideoGenre.UNKNOWN, 0), GenrePrediction(VideoGenre.SPORTS_HIGHLIGHT, .85))
        self.assertEqual(rescue.category.value, 'sports')
        self.assertAlmostEqual(GenreFusion().fuse(t, GenrePrediction(VideoGenre.UNKNOWN, 0)).confidence, .75)

    def test_renderer_has_no_genre_dependency(self):
        text = (Path(__file__).parents[1] / 'magic_hour_subtitles/renderer.py').read_text(encoding='utf-8')
        self.assertNotIn('VideoGenre', text)
