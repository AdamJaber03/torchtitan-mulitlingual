# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import torch

from torchtitan.components.loss import BidirectionalL2Loss


class TestBidirectionalL2Loss(unittest.TestCase):
    def test_matched_pairs_zero_loss(self):
        """Identical pair members -> zero loss, normalized or raw."""
        torch.manual_seed(0)
        for normalize in (True, False):
            v = torch.randn(8)
            vecs = torch.stack([v, v]).unsqueeze(0)  # [Batch=1, MaxSeqs=2, D=8]
            valid_mask = torch.tensor([[True, True]])
            loss_fn = BidirectionalL2Loss(normalize=normalize)
            out = loss_fn._l2(vecs, valid_mask)
            self.assertAlmostEqual(out.item(), 0.0, places=5)

    def test_antipodal_unit_vectors_bound(self):
        """normalize=True: antipodal unit vectors -> loss == 4.0, the max of the [0,4] bound."""
        a = torch.zeros(4)
        a[0] = 1.0
        b = -a
        vecs = torch.stack([a, b]).unsqueeze(0)  # [1, 2, 4]
        valid_mask = torch.tensor([[True, True]])
        loss_fn = BidirectionalL2Loss(normalize=True)
        out = loss_fn._l2(vecs, valid_mask)
        self.assertAlmostEqual(out.item(), 4.0, places=5)

    def test_raw_vs_normalized_scale_differs(self):
        """normalize=False should NOT bound the loss to [0,4] -- scaling up raw vector magnitude
        should scale up the raw loss, but leave the normalized loss unchanged."""
        torch.manual_seed(1)
        a = torch.randn(16)
        b = torch.randn(16)
        for scale in (1.0, 100.0):
            vecs = torch.stack([a * scale, b * scale]).unsqueeze(0)
            valid_mask = torch.tensor([[True, True]])
            raw_loss = BidirectionalL2Loss(normalize=False)._l2(vecs, valid_mask)
            norm_loss = BidirectionalL2Loss(normalize=True)._l2(vecs, valid_mask)
            if scale == 1.0:
                raw_loss_at_1 = raw_loss.item()
                norm_loss_at_1 = norm_loss.item()
            else:
                # raw loss scales ~ scale^2; normalized loss is scale-invariant.
                self.assertGreater(raw_loss.item(), raw_loss_at_1 * 50)
                self.assertAlmostEqual(norm_loss.item(), norm_loss_at_1, places=4)

    def test_zero_valid_vectors_returns_graph_safe_zero(self):
        vecs = torch.randn(2, 3, 5, requires_grad=True)
        valid_mask = torch.zeros(2, 3, dtype=torch.bool)
        loss_fn = BidirectionalL2Loss()
        out = loss_fn._l2(vecs, valid_mask)
        self.assertAlmostEqual(out.item(), 0.0, places=6)
        out.backward()
        self.assertIsNotNone(vecs.grad)

    def test_odd_valid_vectors_returns_graph_safe_zero(self):
        vecs = torch.randn(1, 3, 5, requires_grad=True)
        valid_mask = torch.tensor([[True, True, True]])  # 3 valid -> odd
        loss_fn = BidirectionalL2Loss()
        out = loss_fn._l2(vecs, valid_mask)
        self.assertAlmostEqual(out.item(), 0.0, places=6)
        out.backward()
        self.assertIsNotNone(vecs.grad)

    def test_multidepth_layer_reduction_mean_vs_sum(self):
        torch.manual_seed(2)
        valid_mask = torch.tensor([[True, True]])
        layer_a = torch.randn(1, 2, 4)
        layer_b = torch.randn(1, 2, 6)  # different D per layer is fine, _l2 handles each independently
        vecs = {4: layer_a, 8: layer_b}

        loss_mean = BidirectionalL2Loss(layer_reduction="mean")
        loss_sum = BidirectionalL2Loss(layer_reduction="sum")

        per_layer_a = loss_mean._l2(layer_a, valid_mask)
        per_layer_b = loss_mean._l2(layer_b, valid_mask)
        expected_mean = (per_layer_a + per_layer_b) / 2.0
        expected_sum = per_layer_a + per_layer_b

        labels = torch.full((1, 10), 5)
        input_dict = {"contrastive_vectors": vecs, "valid_seq_mask": valid_mask}

        out_mean = loss_mean(input_dict, labels)
        out_sum = loss_sum(input_dict, labels)

        valid_tokens = (labels != -100).sum()
        self.assertAlmostEqual(out_mean.item(), (expected_mean * valid_tokens).item(), places=3)
        self.assertAlmostEqual(out_sum.item(), (expected_sum * valid_tokens).item(), places=3)

    def test_valid_tokens_scaling(self):
        torch.manual_seed(3)
        vecs = torch.randn(1, 2, 4)
        valid_mask = torch.tensor([[True, True]])
        loss_fn = BidirectionalL2Loss()
        input_dict = {"contrastive_vectors": vecs, "valid_seq_mask": valid_mask}

        labels = torch.tensor([[1, 2, -100, 3, 4]])  # 4 valid tokens, 1 ignored
        out = loss_fn(input_dict, labels)
        expected = loss_fn._l2(vecs, valid_mask) * 4
        self.assertAlmostEqual(out.item(), expected.item(), places=4)

    def test_missing_key_returns_zero(self):
        loss_fn = BidirectionalL2Loss()
        labels = torch.tensor([[1, 2, 3]])
        out = loss_fn({"valid_seq_mask": torch.tensor([[True]])}, labels)
        self.assertAlmostEqual(out.item(), 0.0, places=6)


if __name__ == "__main__":
    unittest.main()
