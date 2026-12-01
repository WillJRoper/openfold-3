# SPDX-License-Identifier: Apache-2.0
"""Every OpenFold3 attribute the tiled ops call into exists, with the expected shape.

An upstream rename or restructure fails here, in one place, instead of deep
inside a tiled op (plan §4.2).
"""

from openfold3.core.model.latent.pairformer import PairFormerBlock

C_S, C_Z, HIDDEN, HEADS = 32, 16, 24, 4


def _block():
    return PairFormerBlock(
        c_s=C_S,
        c_z=C_Z,
        c_hidden_pair_bias=8,
        no_heads_pair_bias=HEADS,
        c_hidden_mul=HIDDEN,
        c_hidden_pair_att=8,
        no_heads_pair=HEADS,
        transition_type="swiglu",
        transition_n=2,
        pair_dropout=0.25,
        fuse_projection_weights=False,
        inf=1e9,
    )


def _shape(linear):
    return tuple(linear.weight.shape)  # [out, in]


def test_pair_stack():
    ps = _block().pair_stack
    for tm in (ps.tri_mul_out, ps.tri_mul_in):
        for name in ("linear_a_p", "linear_a_g", "linear_b_p", "linear_b_g"):
            assert _shape(getattr(tm, name)) == (HIDDEN, C_Z)
        assert _shape(tm.linear_g) == (C_Z, C_Z)
        assert _shape(tm.linear_z) == (C_Z, HIDDEN)
        assert tm.layer_norm_in.c_in == (C_Z,) and tm.layer_norm_out.c_in == (HIDDEN,)
    # Both are starting-node modules: PairBlock makes the second an ending-node
    # attention by transposing z around it (latent/base_blocks.py), and the
    # tiled ending-node op relies on exactly that.
    assert ps.tri_att_start.starting and ps.tri_att_end.starting
    for ta in (ps.tri_att_start, ps.tri_att_end):
        assert _shape(ta.linear_z) == (HEADS, C_Z)
        assert ta.layer_norm.c_in == (C_Z,) and ta.inf == 1e9
        for name in ("linear_q", "linear_k", "linear_v", "linear_o", "linear_g"):
            assert hasattr(ta.mha, name)
    tr = ps.pair_transition
    assert (
        tr.layer_norm.c_in == (C_Z,)
        and hasattr(tr, "swiglu")
        and _shape(tr.linear_out)[0] == C_Z
    )


def test_attention_pair_bias():
    apb = _block().attn_pair_bias
    assert apb.layer_norm_a.c_in == (C_S,) and apb.layer_norm_z.c_in == (C_Z,)
    assert _shape(apb.linear_z) == (HEADS, C_Z) and apb.inf == 1e9
    assert hasattr(apb, "mha")
