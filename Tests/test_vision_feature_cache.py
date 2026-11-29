import unittest

from minimlx_runtime.vision_feature_cache import VisionFeatureCache


class VisionFeatureCacheTests(unittest.TestCase):
    def test_metrics_track_actual_get_and_put_calls(self):
        cache = VisionFeatureCache(max_size=2)
        image = ["image-content:ocr-fixture"]
        features = object()

        self.assertIsNone(cache.get(image))
        cache.put(image, features)
        self.assertIs(cache.get(image), features)
        self.assertEqual(
            cache.metrics(),
            {"hits": 1, "misses": 1, "stores": 1, "entries": 1},
        )

    def test_clear_resets_entries_and_metrics(self):
        cache = VisionFeatureCache(max_size=2)
        image = ["image-content:ocr-fixture"]
        cache.get(image)
        cache.put(image, object())

        cache.clear()

        self.assertEqual(
            cache.metrics(),
            {"hits": 0, "misses": 0, "stores": 0, "entries": 0},
        )


if __name__ == "__main__":
    unittest.main()
