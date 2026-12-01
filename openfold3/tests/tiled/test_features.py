# SPDX-License-Identifier: Apache-2.0
"""Per-tile pair features equal the stock dense ones (plan T5, §4.5)."""

import pytest
import torch
from ml_collections import ConfigDict

from openfold3.core.model.feature_embedders.template_embedders import (
    TemplatePairEmbedderAllAtom,
)
from openfold3.core.utils.relpos import relpos_complex
from openfold3.tests.utils.data_utils import random_template_features
from openfold3.tiled.features import relpos_tile, ring_lengths, template_feats_tile

TILES = [(slice(0, 7), slice(0, 23)), (slice(5, 23), slice(3, 9)), (slice(0, 23),) * 2]


def _tokens(n=23):
    asym = torch.tensor([0] * 8 + [1] * 6 + [2] * 9)
    res = torch.cat([torch.arange(8), torch.arange(6), torch.arange(4, 13)])
    res[3] = res[2]  # two tokens of one residue (rel_token path)
    return {
        "residue_index": res,
        "token_index": torch.arange(n),
        "asym_id": asym,
        "entity_id": (asym > 0).long(),  # chains 1 and 2 are copies
        "sym_id": (asym == 2).long(),
        "cyclic_mask": (asym >= 1),  # two cyclic chains of different length
    }


@pytest.mark.parametrize("rows, cols", TILES)
def test_relpos_tile(rows, cols):
    b = _tokens()
    want = relpos_complex(b, max_relative_idx=4, max_relative_chain=2)
    tok = dict(b, ring=ring_lengths(b["residue_index"], b["asym_id"], b["cyclic_mask"]))
    got = relpos_tile(tok, rows, cols, 4, 2)
    torch.testing.assert_close(got, want[rows, cols], rtol=0, atol=0)


@pytest.mark.parametrize("rows, cols", TILES)
def test_template_feats_tile(rows, cols):
    torch.manual_seed(0)
    emb = TemplatePairEmbedderAllAtom(
        c_in=16,
        c_aatype=32,
        c_out=12,
        distogram=ConfigDict({"min_bin": 3.25, "max_bin": 50.75, "n_bins": 39}),
    ).double()
    for p in emb.parameters():
        p.data.normal_()
    b = {k: v[0] for k, v in random_template_features(1, 2, 23).items()}
    b = {k: v.double() if v.is_floating_point() else v for k, v in b.items()}
    asym = _tokens()["asym_id"]
    want = emb._embed_feats(dict(b, asym_id=asym))
    for s in range(2):
        slot = {k: v[s] for k, v in b.items()}
        got = template_feats_tile(emb, slot, asym, rows, cols)
        torch.testing.assert_close(got, want[s, rows, cols], rtol=1e-12, atol=1e-12)
