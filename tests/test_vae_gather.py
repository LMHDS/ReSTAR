"""CPU-only control-flow tests for the inference VAE's collective calls."""
import importlib.util
import sys
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock, patch

MODULE = (Path(__file__).resolve().parents[1] /
          "models/infinitystar/infinity/models/videovae/utils/context_parallel.py")


class GatherTests(unittest.TestCase):
    def setUp(self):
        torch = self.torch = ModuleType("torch")
        torch.nn = ModuleType("torch.nn")
        torch.distributed = ModuleType("torch.distributed")
        torch.distributed.all_gather = Mock(return_value=None)
        torch.distributed.barrier = Mock()
        torch.compiler = Mock()
        torch.compiler.disable = lambda: lambda func: func
        torch.empty = Mock(side_effect=lambda *a, **kw: object())
        torch.is_grad_enabled = Mock(return_value=False)
        modules = {m.__name__: m for m in (torch, torch.nn, torch.distributed)}
        spec = importlib.util.spec_from_file_location("vae_context", MODULE)
        self.module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, modules):
            spec.loader.exec_module(self.module)
        self.gathers = (self.module.dist_encoder_gather_result,
                        self.module.dist_decoder_gather_result)
        self.cp = self.module.ContextParallelUtils

    def test_single_rank_returns_same_tensor(self):
        for size in (0, 1):
            self.cp._CONTEXT_PARALLEL_SIZE = size
            for gather in self.gathers:
                tensor = object()
                self.assertIs(gather(tensor), tensor)
        self.torch.distributed.all_gather.assert_not_called()
        self.torch.distributed.barrier.assert_not_called()

    def test_collective_mutates_output_list(self):
        self.cp._CONTEXT_PARALLEL_SIZE = 2
        self.cp._CONTEXT_PARALLEL_GROUP = group = object()
        self.module._gather_tensor_shape = Mock(return_value=[(3, 4), (3, 4)])
        for gather in self.gathers:
            tensor = Mock()
            outputs = gather(tensor)
            self.assertEqual(len(outputs), 2)
            self.torch.distributed.all_gather.assert_called_with(
                outputs, tensor.contiguous.return_value, group=group)

    def test_training_fails_explicitly(self):
        self.cp._CONTEXT_PARALLEL_SIZE = 2
        self.module._gather_tensor_shape = Mock(return_value=[(3, 4), (3, 4)])
        self.torch.is_grad_enabled.return_value = True
        for gather in self.gathers:
            with self.assertRaisesRegex(RuntimeError, "inference only"):
                gather(Mock(requires_grad=True))
        self.torch.distributed.all_gather.assert_not_called()


if __name__ == "__main__":
    unittest.main()
