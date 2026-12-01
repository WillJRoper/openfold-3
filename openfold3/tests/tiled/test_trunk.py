# SPDX-License-Identifier: Apache-2.0
"""Tiled trunk matches stock ``OpenFold3.run_trunk`` (plan T5).

A reduced-depth OF3 with randomised weights, fp64 on CPU, 1-4 ranks. The
batch exercises every pair feature: several chains (one cyclic, two copies of
one entity), random token bonds, a random MSA with paired rows, and templates.
Stock and tiled runs start from the same seed, so rank 0 draws the same MSA
subsample as stock.
"""

import pytest
import torch

from openfold3.core.utils.tensor_utils import tensor_tree_map
from openfold3.projects.of3_all_atom.project_entry import OF3ProjectEntry
from openfold3.projects.of3_all_atom.runner import OpenFold3AllAtom
from openfold3.tests.tiled.ranks import run_ranks
from openfold3.tests.utils.data_utils import random_of3_features
from openfold3.tiled.model import run_trunk, share_batch


def _model():
    torch.manual_seed(0)
    config = OF3ProjectEntry().get_model_config_with_presets()
    arch = config.architecture
    arch.pairformer.no_blocks = 2
    arch.msa.msa_module.no_blocks = 2
    emb = arch.msa.msa_module_embedder  # sample 5 of 9 rows, so the RNG matters
    emb.min_subsampled_all_msa = emb.max_subsampled_all_msa = 5
    config.settings.memory.eval.use_triton_triangle_kernels = False  # none on CPU
    model = OpenFold3AllAtom(config).model
    g = torch.Generator().manual_seed(0)
    for p in model.parameters():  # zero inits would hide whole sub-layers
        if p.dim() >= 2:
            p.data = torch.randn(p.shape, generator=g) / p.shape[-1] ** 0.5
        else:
            p.data += 0.1 * torch.randn(p.shape, generator=g)
    return model.double().eval()


def _batch(n, n_msa, n_templ):
    torch.manual_seed(1)
    b = random_of3_features(1, n, n_msa, n_templ, is_eval=True)
    cut = [0, n // 3, 2 * n // 3, n]
    asym = torch.zeros(n, dtype=torch.int32)
    for c in range(3):
        asym[cut[c] : cut[c + 1]] = c
    b["asym_id"] = asym[None]
    b["entity_id"] = torch.tensor([0 if a < 2 else 1 for a in asym])[None].int()
    b["sym_id"] = torch.tensor([1 if a == 1 else 0 for a in asym])[None].int()
    res = torch.cat([torch.arange(cut[c + 1] - cut[c]) for c in range(3)])
    b["residue_index"] = res[None].int()
    b["cyclic_mask"] = (asym == 2)[None]
    bonds = (torch.rand(n, n) < 0.05).int()
    b["token_bonds"] = (bonds | bonds.T)[None]
    b["msa"] = torch.randint(0, 32, (1, n_msa, n), dtype=torch.uint8)
    b["msa_mask"] = (torch.rand(1, n_msa, n) > 0.1).float()
    b["has_deletion"] = (torch.rand(1, n_msa, n) > 0.7).float()
    b["deletion_value"] = torch.rand(1, n_msa, n)
    b["profile"] = torch.rand(1, n, 32)
    b["deletion_mean"] = torch.rand(1, n)
    del b["ground_truth"], b["loss_weights"]
    return tensor_tree_map(lambda t: t.double() if t.is_floating_point() else t, b)


def _run(comm, n, cycles, chunk, tile_rows):
    model, batch = _model(), _batch(n, n_msa=9, n_templ=2)
    with torch.no_grad():
        torch.manual_seed(2)
        want = model.run_trunk(batch, num_cycles=cycles, inplace_safe=True)
        mine = share_batch(comm, batch if comm.rank == 0 else None)
        torch.manual_seed(2)
        s_input, s, zp = run_trunk(
            comm, model, mine, cycles, chunk=chunk, tile_rows=tile_rows, device="cpu"
        )
    z = zp.gather_full(comm)[:n, :n]
    for got, ref in zip((s_input, s, z), want, strict=True):
        ref = ref[0]
        torch.testing.assert_close(
            got, ref, rtol=1e-7, atol=1e-7 * ref.abs().max().item()
        )
    for other in comm.all_gather(s.contiguous()):  # s replicated exactly
        torch.testing.assert_close(other, s, rtol=0, atol=0)


@pytest.mark.parametrize("world", [1, 2, 3, 4])
@pytest.mark.parametrize(
    "n, cycles, chunk, tile_rows", [(29, 1, 8, 5), (40, 2, 32, 16)]
)
def test_trunk_matches_stock(world, n, cycles, chunk, tile_rows):
    run_ranks(world, _run, n, cycles, chunk, tile_rows)
