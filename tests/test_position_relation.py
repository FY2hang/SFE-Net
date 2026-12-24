import unittest

import torch

from ultralytics.nn.modules.transformer import _position_relation


METRICS = ('none', 'iou', 'giou', 'gwd', 'kld', 'gcd')


class PositionRelationTest(unittest.TestCase):
    def setUp(self):
        self.src = torch.tensor([[[0.25, 0.30, 0.12, 0.10], [0.70, 0.65, 0.20, 0.15]]])
        self.tgt = torch.tensor([[[0.25, 0.30, 0.12, 0.10], [0.52, 0.45, 0.08, 0.11]]])

    def test_relation_shape_and_finiteness(self):
        for metric in METRICS:
            with self.subTest(metric=metric):
                relation = _position_relation(self.src, self.tgt, relation_metric=metric)
                self.assertEqual(relation.shape, (1, 2, 2, 6))
                self.assertTrue(torch.isfinite(relation).all())

    def test_rs_ra_control_has_zero_fifth_entry(self):
        relation = _position_relation(self.src, self.tgt, relation_metric='none')
        self.assertEqual(torch.count_nonzero(relation[..., 4]), 0)

    def test_relation_scalar_is_symmetric(self):
        for metric in ('iou', 'giou', 'gwd', 'kld', 'gcd'):
            with self.subTest(metric=metric):
                forward = _position_relation(self.src, self.tgt, relation_metric=metric)[..., 4]
                reverse = _position_relation(self.tgt, self.src, relation_metric=metric)[..., 4]
                torch.testing.assert_close(forward, reverse.transpose(-1, -2), rtol=1e-5, atol=1e-6)

    def test_iou_is_zero_for_disjoint_boxes(self):
        src = torch.tensor([[[0.10, 0.10, 0.05, 0.05]]])
        tgt = torch.tensor([[[0.90, 0.90, 0.05, 0.05]]])
        iou = _position_relation(src, tgt, relation_metric='iou')[..., 4]
        self.assertEqual(torch.count_nonzero(iou), 0)

    def test_relation_backward_is_finite(self):
        for metric in METRICS:
            with self.subTest(metric=metric):
                src = self.src.clone().requires_grad_(True)
                relation = _position_relation(src, self.tgt, relation_metric=metric)
                relation.sum().backward()
                self.assertTrue(torch.isfinite(src.grad).all())

    def test_invalid_relation_metric_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'Unsupported relation metric'):
            _position_relation(self.src, self.tgt, relation_metric='unknown')


if __name__ == '__main__':
    unittest.main()
