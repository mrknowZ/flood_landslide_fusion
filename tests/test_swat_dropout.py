import unittest
from unittest.mock import patch

import torch

from src.training.swat_dropout import GroupDropout


class GroupDropoutTests(unittest.TestCase):
    def test_independent_patch_masks_and_identity_at_inference(self):
        layer = GroupDropout()
        x = torch.arange(1, 4 * 25 * 2 * 3 + 1.).reshape(4, 25, 2, 3)
        expected = x.clone()
        expected[[0, 2], :1] = 0
        expected[[0, 2], 2:6] = 0
        expected[[1, 2], 11:16] = 0
        draws = torch.tensor([[.1, .9], [.9, .1], [.1, .1], [.9, .9]])
        with patch("src.training.swat_dropout.torch.rand", return_value=draws) as random:
            torch.testing.assert_close(layer(x), expected)
            random.assert_called_once_with((4, 2), device=x.device)
        self.assertTrue(torch.all(x > 0))
        with patch("src.training.swat_dropout.torch.rand") as random:
            self.assertIs(layer.eval()(x), x)
            random.assert_not_called()
