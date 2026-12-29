#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict


import pickle
import unittest

import torch
import torchrec


class RowWiseAdagradTest(unittest.TestCase):
    def test_sparse_gradient_matches_dense_gradient(self) -> None:
        dense = torch.nn.EmbeddingBag(6, 4, mode="sum", sparse=False)
        sparse = torch.nn.EmbeddingBag(6, 4, mode="sum", sparse=True)
        sparse.load_state_dict(dense.state_dict())
        dense_opt = torchrec.optim.RowWiseAdagrad(dense.parameters(), lr=0.2, eps=1e-8)
        sparse_opt = torchrec.optim.RowWiseAdagrad(
            sparse.parameters(), lr=0.2, eps=1e-8, sparse_gradients=True
        )

        for indices in (torch.tensor([0, 0, 2, 5]), torch.tensor([2, 3, 3, 5])):
            offsets = torch.tensor([0, 2])
            dense_opt.zero_grad()
            sparse_opt.zero_grad()
            dense(indices, offsets).square().sum().backward()
            sparse(indices, offsets).square().sum().backward()
            dense_opt.step()
            sparse_opt.step()

            torch.testing.assert_close(sparse.weight, dense.weight)
            torch.testing.assert_close(
                sparse_opt.state[sparse.weight]["sum"],
                dense_opt.state[dense.weight]["sum"],
            )

    def test_sparse_gradients_flag_survives_pickle(self) -> None:
        sparse = torch.nn.EmbeddingBag(6, 4, mode="sum", sparse=True)
        optimizer = torchrec.optim.RowWiseAdagrad(
            sparse.parameters(), lr=0.2, sparse_gradients=True
        )
        restored = pickle.loads(pickle.dumps(optimizer))
        self.assertTrue(restored.param_groups[0]["sparse_gradients"])

        # A state dict saved without the flag loads with it off.
        state_dict = optimizer.state_dict()
        del state_dict["param_groups"][0]["sparse_gradients"]
        optimizer.load_state_dict(state_dict)
        self.assertFalse(optimizer.param_groups[0].get("sparse_gradients", False))

    def test_default_state_dict_has_no_sparse_gradients_key(self) -> None:
        dense = torch.nn.EmbeddingBag(6, 4, mode="sum", sparse=False)
        optimizer = torchrec.optim.RowWiseAdagrad(dense.parameters(), lr=0.2)
        self.assertNotIn("sparse_gradients", optimizer.param_groups[0])
        self.assertNotIn("sparse_gradients", optimizer.state_dict()["param_groups"][0])

    def test_sparse_gradient_raises_by_default(self) -> None:
        sparse = torch.nn.EmbeddingBag(6, 4, mode="sum", sparse=True)
        optimizer = torchrec.optim.RowWiseAdagrad(sparse.parameters())
        sparse(torch.tensor([0, 2]), torch.tensor([0])).sum().backward()

        with self.assertRaisesRegex(RuntimeError, "sparse gradients"):
            optimizer.step()

    def test_optim(self) -> None:
        embedding_bag = torch.nn.EmbeddingBag(
            num_embeddings=4, embedding_dim=4, mode="sum"
        )
        # pyrefly: ignore[implicit-import]
        opt = torchrec.optim.RowWiseAdagrad(embedding_bag.parameters())
        index, offsets = torch.tensor([0, 3]), torch.tensor([0, 1])
        embedding_bag_out = embedding_bag(index, offsets)
        opt.zero_grad()
        embedding_bag_out.sum().backward()
        opt.step()

    def test_optim_equivalence(self) -> None:
        # If rows are initialized to be the same and uniform, then RowWiseAdagrad and canonical Adagrad are identical
        rowwise_embedding_bag = torch.nn.EmbeddingBag(
            num_embeddings=4, embedding_dim=4, mode="sum"
        )
        embedding_bag = torch.nn.EmbeddingBag(
            num_embeddings=4, embedding_dim=4, mode="sum"
        )
        state_dict = {
            "weight": torch.Tensor(
                [[1, 1, 1, 1], [2, 2, 2, 2], [3, 3, 3, 3], [4, 4, 4, 4]]
            )
        }
        rowwise_embedding_bag.load_state_dict(state_dict)
        embedding_bag.load_state_dict(state_dict)

        # pyrefly: ignore[implicit-import]
        row_wise_opt = torchrec.optim.RowWiseAdagrad(rowwise_embedding_bag.parameters())
        # Citrine C2: dense Adagrad can use the foreach implementation.
        opt = torch.optim.Adagrad(embedding_bag.parameters(), foreach=True)

        index, offsets = torch.tensor([0, 3]), torch.tensor([0, 1])

        for _ in range(5):
            row_wise_opt.zero_grad()
            opt.zero_grad()

            embedding_bag(index, offsets).sum().backward()
            opt.step()

            rowwise_embedding_bag(index, offsets).sum().backward()
            row_wise_opt.step()

            torch.testing.assert_close(
                embedding_bag.state_dict()["weight"],
                rowwise_embedding_bag.state_dict()["weight"],
            )
