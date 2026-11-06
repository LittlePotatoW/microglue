import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from microglue import config
from microglue.data.micro_augmentation import (
    MicroConfig,
    augment_micro,
    augment_micro_pair,
    dark_pair_rng,
    pair_rng,
)
from microglue.data.build_dataset import generate_standard_folder
from microglue.data.postprocess import (
    _apply_single,
    postprocess_oper,
    postprocess_pipeline,
    validate_configuration,
)


class DarkRandomnessTest(unittest.TestCase):
    """Check seeded dark augmentation without changing other RNG streams."""

    def setUp(self):
        """Configure dark-only augmentation and a deterministic test image."""
        self.augmentations = config.POSTPROCESS_AUGMENTATIONS
        self.dark_probability = config.POSTPROCESS_DARK_PROBABILITY
        config.POSTPROCESS_AUGMENTATIONS = ["dark"]
        x = np.linspace(0, 255, 256, dtype=np.uint8)
        self.image = np.broadcast_to(x[None, :, None], (256, 256, 3)).copy()

    def tearDown(self):
        """Restore the shared augmentation configuration."""
        config.POSTPROCESS_AUGMENTATIONS = self.augmentations
        config.POSTPROCESS_DARK_PROBABILITY = self.dark_probability

    def test_dark_probability_default_is_one(self):
        """Keep the project's default dark trigger probability at 100 percent."""
        self.assertEqual(
            config.DEFAULTS["dataset"]["postprocess"]["dark_probability"], 1.0
        )

    def test_dark_probability_is_passed_to_augmentation(self):
        """Pass the configured trigger probability to GlueFactory."""
        from gluefactory.datasets.augmentations import augmentations

        received = []

        def factory(conf):
            """Record the augmentation configuration."""
            received.append(conf)
            return object()

        config.POSTPROCESS_DARK_PROBABILITY = 0.37
        with patch.dict(augmentations, {"dark": factory}), patch(
            "microglue.data.postprocess._apply_seeded_gluefactory_augmentation",
            side_effect=lambda aug, image, rng: image,
        ):
            _apply_single(self.image, "dark", rng=np.random.default_rng(3))
        self.assertEqual(received, [{"p": 0.37}])

    def test_dark_probability_must_be_between_zero_and_one(self):
        """Reject configured dark trigger probabilities outside [0, 1]."""
        config.POSTPROCESS_DARK_PROBABILITY = 1.01
        with self.assertRaisesRegex(ValueError, "POSTPROCESS_DARK_PROBABILITY"):
            validate_configuration()

    def test_pair_augmentation_is_reproducible(self):
        """Verify pair views repeat exactly from the same pair seed."""
        first = postprocess_pipeline(
            self.image, self.image, dark_rng=dark_pair_rng(1234, 7)
        )
        second = postprocess_pipeline(
            self.image, self.image, dark_rng=dark_pair_rng(1234, 7)
        )
        for left, right in zip(first, second):
            np.testing.assert_array_equal(left, right)

    def test_pair_seed_changes_dark_output(self):
        """Verify distinct pair seeds produce distinct dark augmentation draws."""
        first = postprocess_pipeline(
            self.image, self.image, dark_rng=dark_pair_rng(1234, 7)
        )
        second = postprocess_pipeline(
            self.image, self.image, dark_rng=dark_pair_rng(1235, 7)
        )
        self.assertTrue(any(not np.array_equal(a, b) for a, b in zip(first, second)))

    def test_direct_image_call_accepts_generator(self):
        """Verify standalone postprocessing honors an explicit generator."""
        first = postprocess_oper(self.image, rng=np.random.default_rng(99))
        second = postprocess_oper(self.image, rng=np.random.default_rng(99))
        np.testing.assert_array_equal(first, second)

    def test_direct_image_call_uses_configured_seed_by_default(self):
        """Verify omitted generators use a deterministic shared stream."""
        original_seed = config.SEED
        try:
            config.SEED = original_seed + 1
            first = postprocess_oper(self.image)
            config.SEED = original_seed
            postprocess_oper(self.image)
            config.SEED = original_seed + 1
            second = postprocess_oper(self.image)
        finally:
            config.SEED = original_seed
        np.testing.assert_array_equal(first, second)

    def test_standalone_micro_calls_use_configured_seed_by_default(self):
        """Verify single and paired micro calls use their shared seeded stream."""
        original_seed = config.SEED
        settings = MicroConfig(p=1.0)
        try:
            config.SEED = original_seed + 2
            first_single = augment_micro(self.image, settings)
            first_pair = augment_micro_pair(self.image, self.image, settings)
            config.SEED = original_seed
            augment_micro(self.image, settings)
            config.SEED = original_seed + 2
            second_single = augment_micro(self.image, settings)
            second_pair = augment_micro_pair(self.image, self.image, settings)
        finally:
            config.SEED = original_seed
        np.testing.assert_array_equal(first_single, second_single)
        for left, right in zip(first_pair, second_pair):
            np.testing.assert_array_equal(left, right)

    def test_dataset_generation_repeats_dark_pixels_with_shared_seed(self):
        """Verify repeated dataset builds produce identical dark-augmented files."""
        original_seed = config.SEED
        original_pairs_per_image = config.DATASET_PAIRS_PER_IMAGE

        def make_fixed_pair(image, rng):
            """Return fixed overlapping windows for this test dataset."""
            return image[:96, :96], image[8:104, 8:104], np.eye(3)

        project_root = Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory(dir=project_root) as temp_dir:
            root = Path(temp_dir)
            source = root / "source"
            source.mkdir()
            image = np.random.default_rng(17).integers(
                0, 256, size=(128, 128, 3), dtype=np.uint8
            )
            encoded, buffer = cv2.imencode(".png", image)
            self.assertTrue(encoded)
            buffer.tofile(source / "source.png")
            try:
                config.SEED = original_seed + 17
                config.DATASET_PAIRS_PER_IMAGE = 2
                first_dir = generate_standard_folder(
                    input_folders=[source], out_folder=root / "first",
                    pair_maker=make_fixed_pair, random_rotation=False,
                    source_max_edge=None, postprocess_max_edge=None,
                    train_ratio=1, val_ratio=0, test_ratio=0,
                )
                second_dir = generate_standard_folder(
                    input_folders=[source], out_folder=root / "second",
                    pair_maker=make_fixed_pair, random_rotation=False,
                    source_max_edge=None, postprocess_max_edge=None,
                    train_ratio=1, val_ratio=0, test_ratio=0,
                )
            finally:
                config.SEED = original_seed
                config.DATASET_PAIRS_PER_IMAGE = original_pairs_per_image

            first_images = sorted((first_dir / "images").glob("*.png"))
            second_images = sorted((second_dir / "images").glob("*.png"))
            self.assertEqual([path.name for path in first_images],
                             [path.name for path in second_images])
            for first_path, second_path in zip(first_images, second_images):
                first = cv2.imdecode(np.fromfile(first_path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
                second = cv2.imdecode(np.fromfile(second_path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
                np.testing.assert_array_equal(first, second)

    def test_dark_stream_does_not_advance_micro_or_global_rngs(self):
        """Verify dark draws stay isolated from micro and module RNG state."""
        expected_micro = pair_rng(23, 4).random(8)
        np.random.seed(53)
        random.seed(81)
        expected_numpy_state = np.random.get_state()
        expected_python_state = random.getstate()

        postprocess_pipeline(
            self.image, self.image, dark_rng=dark_pair_rng(23, 4)
        )

        np.testing.assert_array_equal(expected_micro, pair_rng(23, 4).random(8))
        actual_numpy_state = np.random.get_state()
        self.assertEqual(expected_numpy_state[0], actual_numpy_state[0])
        np.testing.assert_array_equal(expected_numpy_state[1], actual_numpy_state[1])
        self.assertEqual(expected_numpy_state[2:], actual_numpy_state[2:])
        self.assertEqual(expected_python_state, random.getstate())


if __name__ == "__main__":
    unittest.main()
