# SPDX-License-Identifier: Apache-2.0
"""Tiled, multi-rank inference for OpenFold3 inputs too large for one GPU.

Pair-sized tensors are split into row panels across ranks (one rank per GPU,
any number of nodes) and processed in tiles sized to each rank's memory. See
``docs/tiled/README.md``.
"""
