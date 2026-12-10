import tempfile
import unittest
from pathlib import Path

import torch

from src.teacher.cache import TeacherCache, VITH_MODEL
from src.teacher.vith import align_patch_grid, extract_last_layer


class TestViTHPilotCache(unittest.TestCase):
    def test_patch_centers_and_validity(self):
        # A linear physical-coordinate field should evaluate to the DGIM coordinate.
        native = torch.tensor([7.5, 23.5, 39.5, 55.5])
        xy = torch.stack(torch.meshgrid(native, native, indexing='ij'))
        mask = torch.ones(4, 4, dtype=torch.bool)
        mask[1, 2] = False
        aligned, valid = align_patch_grid(xy.half(), mask, (64, 64))
        self.assertEqual(aligned.shape, (2, 8, 8))
        self.assertEqual(aligned[:, 2, 1].tolist(), [16, 8])
        self.assertFalse(valid[0].any())
        self.assertFalse(valid[2, 4])
        self.assertTrue((aligned[:, ~valid] == 0).all())

    def test_final_patch_tokens_and_partial_patch(self):
        class FakeViT:
            def get_intermediate_layers(self, rgb, *, n, reshape, norm):
                self.args = (rgb, n, reshape, norm)
                return (rgb[:, :1, ::16, ::16],)

        model = FakeViT()
        feature, mask = extract_last_layer(model, torch.ones(1, 24, 32), None, 'cpu')
        rgb, n, reshape, norm = model.args
        self.assertEqual((n, reshape, norm), (1, True, True))
        self.assertEqual(rgb.shape, (1, 3, 32, 32))
        self.assertEqual(feature.shape, (1, 2, 2))
        self.assertEqual(mask.tolist(), [[True, True], [False, False]])

    def test_native_cache_roundtrip_rejects_different_pixels(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / 'source'
            source.write_bytes(b'test')
            image = torch.zeros(1, 32, 32)
            cache = TeacherCache.create(root / 'cache', root, source, source, 1, model=VITH_MODEL)
            cache.save(root / 'image', torch.ones(1280, 2, 2), torch.ones(2, 2).bool(), image, None)
            cache.finish()
            reader = TeacherCache(root / 'cache', root)
            feats, valid = reader.load(root / 'image', image, None)
            self.assertEqual(feats.shape, (1280, 4, 4))
            self.assertTrue((feats[:, valid] == 1).all())
            with self.assertRaisesRegex(ValueError, 'image content'):
                reader.load(root / 'image', image + 1, None)


if __name__ == '__main__':
    unittest.main()
