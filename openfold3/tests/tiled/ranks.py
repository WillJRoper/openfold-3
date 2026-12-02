# SPDX-License-Identifier: Apache-2.0
"""Runs a test body on several CPU ranks (gloo) in one pytest process."""

import os
import tempfile

import torch
import torch.multiprocessing as mp

from openfold3.tiled.comm import SingleComm, TorchComm


def _entry(rank, world, init_file, fn, args):
    torch.distributed.init_process_group(
        "gloo", init_method=f"file://{init_file}", rank=rank, world_size=world
    )
    try:
        fn(TorchComm(), *args)
    finally:
        torch.distributed.destroy_process_group()


def run_ranks(world: int, fn, *args) -> None:
    """Calls ``fn(comm, *args)`` on ``world`` ranks; any rank's failure fails the test.

    One rank uses ``SingleComm`` in-process, as production does.

    Args:
        world: Number of ranks.
        fn: Module-level function (it is pickled to the child processes).
        *args: Picklable arguments.
    """
    if world == 1:
        fn(SingleComm(), *args)
        return
    fd, init_file = tempfile.mkstemp()
    os.close(fd)
    os.unlink(init_file)  # the file store creates it
    try:
        mp.spawn(_entry, args=(world, init_file, fn, args), nprocs=world, join=True)
    finally:
        if os.path.exists(init_file):
            os.unlink(init_file)
