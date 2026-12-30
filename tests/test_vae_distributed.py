"""Run with python tests/test_vae_distributed.py on a CPU with PyTorch and Gloo."""
from datetime import timedelta
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch
import torch.distributed as dist
from torch.multiprocessing import spawn

MODULE = (Path(__file__).resolve().parents[1] /
          "models/infinitystar/infinity/models/videovae/utils/context_parallel.py")


def worker(rank, rendezvous):
    spec = importlib.util.spec_from_file_location("vae_context", MODULE)
    ctx = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ctx)
    dist.init_process_group("gloo", init_method=rendezvous, world_size=2, rank=rank,
                            timeout=timedelta(seconds=30))
    try:
        cp = ctx.ContextParallelUtils
        cp._CONTEXT_PARALLEL_GROUP = dist.group.WORLD
        cp._CONTEXT_PARALLEL_SIZE = 2
        for gather in (ctx.dist_encoder_gather_result, ctx.dist_decoder_gather_result):
            for lengths in ((3, 3), (2, 3), (0, 2)):
                # Transpose so the local shard can be non-contiguous.
                shards = [(torch.arange(n * 4).view(4, n) + 100 * i).T
                          for i, n in enumerate(lengths)]
                actual = gather(shards[rank])
                assert len(actual) == len(shards)
                for item, expected in zip(actual, shards):
                    torch.testing.assert_close(item, expected)
    finally:
        dist.destroy_process_group()


@unittest.skipUnless(dist.is_available() and dist.is_gloo_available(), "requires Gloo")
class DistributedGather(unittest.TestCase):
    def test_vae_inference(self):
        with TemporaryDirectory() as directory:
            url = (Path(directory).resolve() / "rendezvous").as_uri()
            spawn(worker, args=(url,), nprocs=2)


if __name__ == "__main__":
    unittest.main()
