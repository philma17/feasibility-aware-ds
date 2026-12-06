"""Checkpoint loading and NumPy inference without provisioned model assets."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from sim.ds import PthMLP, load_torch_reference
from vendor.S2NNDS.NNModels import DyanmicsNet


class CheckpointTests(unittest.TestCase):
    def test_numpy_vector_field_matches_the_source_network(self):
        inputs = np.array([[-0.4, 0.2], [0.0, 0.0], [0.6, -0.5]])
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "model_f.pth"
            for activation in (torch.nn.Tanh, torch.nn.ReLU, torch.nn.ELU):
                with self.subTest(activation=activation.__name__):
                    model = DyanmicsNet(2, [3], activation()).double().eval()
                    with torch.no_grad():
                        model.layers_f[0].weight.copy_(torch.tensor([[2.0, 0.0], [0.0, 1.0], [-1.0, 1.0]]))
                        model.layers_f[1].weight.copy_(torch.tensor([[1.0, 2.0, -1.0], [-2.0, -1.0, 1.0]]))
                        expected = model(torch.from_numpy(inputs)).numpy()
                    torch.save(model, path)
                    np.testing.assert_allclose(PthMLP(str(path))(inputs), expected, atol=1e-14, rtol=0)

    def test_unknown_checkpoint_class_is_rejected(self):
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "unknown.pth"
            torch.save(torch.nn.Identity(), path)
            with self.assertRaisesRegex(ValueError, "Cannot load S2NNDS checkpoint"):
                load_torch_reference(path)
