#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# pyre-strict

import unittest
from typing import Any, cast, Dict, Optional
from unittest.mock import patch

import torch
from hypothesis import given, settings, strategies as st
from pyre_extensions import none_throws
from torchrec.distributed.embedding_sharding import bucketize_kjt_before_all2all
from torchrec.modules.embedding_configs import (
    DataType,
    EmbeddingBagConfig,
    EmbeddingConfig,
    PoolingType,
)
from torchrec.modules.embedding_modules import EmbeddingBagCollection
from torchrec.modules.hash_mc_evictions import (
    HashZchEvictionConfig,
    HashZchEvictionPolicyName,
)
from torchrec.modules.hash_mc_modules import (
    _compute_lengths_from_hits,
    _fresh_region_scores,
    HashZchManagedCollisionModule,
)
from torchrec.modules.mc_embedding_modules import ManagedCollisionEmbeddingBagCollection
from torchrec.modules.mc_modules import (
    ManagedCollisionCollection,
    ManagedCollisionModule,
)
from torchrec.modules.utils import make_hash_zch_buckets_non_persistent
from torchrec.sparse.jagged_tensor import JaggedTensor, KeyedJaggedTensor


class TestMCH(unittest.TestCase):
    @unittest.skipIf(
        torch.cuda.device_count() < 1,
        "Not enough GPUs, this test requires at least one GPU",
    )
    @given(long_dtype=st.booleans())
    @settings(deadline=None)
    def test_zch_hash_inference(self, long_dtype: bool) -> None:
        # prepare
        dtype = torch.int64 if long_dtype else torch.int32
        m1 = HashZchManagedCollisionModule(
            zch_size=20,
            device=torch.device("cuda"),
            total_num_buckets=2,
            long_dtype=long_dtype,
            eviction_policy_name=HashZchEvictionPolicyName.SINGLE_TTL_EVICTION,
            eviction_config=HashZchEvictionConfig(
                features=[],
                single_ttl=10,
            ),
        )
        self.assertEqual(m1._hash_zch_identities.dtype, dtype)
        in1 = {
            "f": JaggedTensor(
                values=torch.arange(0, 20, 2, dtype=dtype, device="cuda"),
                lengths=torch.tensor([4, 6], dtype=torch.int64, device="cuda"),
            ),
        }
        o1 = m1(in1)["f"].values()
        self.assertTrue(
            torch.equal(torch.unique(o1), torch.arange(0, 10, device="cuda")),
            f"{torch.unique(o1)=}",
        )

        in2 = {
            "f": JaggedTensor(
                values=torch.arange(1, 20, 2, dtype=dtype, device="cuda"),
                lengths=torch.tensor([8, 2], dtype=torch.int64, device="cuda"),
            ),
        }
        o2 = m1(in2)["f"].values()
        self.assertTrue(
            torch.equal(torch.unique(o2), torch.arange(10, 20, device="cuda")),
            f"{torch.unique(o2)=}",
        )

        for device_str in ["cpu", "cuda"]:
            # Inference
            m_infer = HashZchManagedCollisionModule(
                zch_size=20,
                device=torch.device(device_str),
                total_num_buckets=2,
                long_dtype=long_dtype,
            )

            m_infer.reset_inference_mode()
            m_infer.to(device_str)

            torch.testing.assert_close(
                #  `Union[Tensor, Module]`.
                # pyrefly: ignore[bad-argument-type]
                none_throws(m_infer.input_mapper._zch_size_per_training_rank),
                torch.tensor([10, 10], dtype=torch.int64, device=device_str),
                rtol=0,
                atol=0,
            )
            torch.testing.assert_close(
                #  `Union[Tensor, Module]`.
                # pyrefly: ignore[bad-argument-type]
                none_throws(m_infer.input_mapper._train_rank_offsets),
                torch.tensor([0, 10], dtype=torch.int64, device=device_str),
                rtol=0,
                atol=0,
            )

            m_infer._hash_zch_identities = torch.nn.Parameter(
                m1._hash_zch_identities[:, :1],
                requires_grad=False,
            )
            in12 = {
                "f": JaggedTensor(
                    values=torch.arange(0, 20, dtype=dtype, device=device_str),
                    lengths=torch.tensor(
                        [4, 6, 8, 2], dtype=torch.int64, device=device_str
                    ),
                ),
            }
            m_infer = torch.jit.script(m_infer)
            o_infer = m_infer(in12)["f"].values()
            o12 = torch.stack([o1, o2], dim=1).view(-1).to(device_str)
            torch.testing.assert_close(o_infer, o12, rtol=0, atol=0)

        m3 = HashZchManagedCollisionModule(
            zch_size=10,
            device=torch.device("cuda"),
            total_num_buckets=2,
            long_dtype=long_dtype,
            eviction_policy_name=HashZchEvictionPolicyName.SINGLE_TTL_EVICTION,
            eviction_config=HashZchEvictionConfig(
                features=[],
                single_ttl=10,
            ),
        )
        self.assertEqual(m3._hash_zch_identities.dtype, dtype)
        in3 = {
            "f": JaggedTensor(
                values=torch.arange(10, 20, dtype=dtype, device="cuda"),
                lengths=torch.tensor([4, 6], dtype=torch.int64, device="cuda"),
            ),
        }
        o3 = m3(in3)["f"].values()
        self.assertTrue(
            torch.equal(torch.unique(o3), torch.arange(0, 10, device="cuda")),
            f"{torch.unique(o3)=}",
        )
        # validate that original ids are assigned to identities
        self.assertTrue(
            torch.equal(
                torch.unique(m3._hash_zch_identities),
                torch.arange(10, 20, dtype=dtype, device="cuda"),
            ),
            f"{torch.unique(m3._hash_zch_identities)=}",
        )

    def test_scriptability(self) -> None:
        zch_size = 10
        mc_modules = {
            "t1": cast(
                ManagedCollisionModule,
                HashZchManagedCollisionModule(
                    zch_size=zch_size,
                    device=torch.device("cpu"),
                    eviction_policy_name=HashZchEvictionPolicyName.SINGLE_TTL_EVICTION,
                    eviction_config=HashZchEvictionConfig(
                        features=["feature"],
                    ),
                    total_num_buckets=2,
                ),
            )
        }

        embedding_configs = [
            EmbeddingConfig(
                name="t1",
                embedding_dim=8,
                num_embeddings=zch_size,
                feature_names=["f1", "f2"],
            ),
        ]

        mcc_ec = ManagedCollisionCollection(
            managed_collision_modules=mc_modules,
            embedding_configs=embedding_configs,
        )
        torch.jit.script(mcc_ec)

    def test_scriptability_lru(self) -> None:
        zch_size = 10
        mc_modules = {
            "t1": cast(
                ManagedCollisionModule,
                HashZchManagedCollisionModule(
                    zch_size=zch_size,
                    device=torch.device("cpu"),
                    total_num_buckets=2,
                    eviction_policy_name=HashZchEvictionPolicyName.LRU_EVICTION,
                    eviction_config=HashZchEvictionConfig(
                        features=["feature"],
                        single_ttl=12,
                    ),
                    deduplicate_input_ids=True,
                ),
            )
        }

        embedding_configs = [
            EmbeddingConfig(
                name="t1",
                embedding_dim=8,
                num_embeddings=zch_size,
                feature_names=["f1", "f2"],
            ),
        ]

        mcc_ec = ManagedCollisionCollection(
            managed_collision_modules=mc_modules,
            embedding_configs=embedding_configs,
        )
        torch.jit.script(mcc_ec)

    def test_deduplicate_input_ids_rejects_incompatible_configs(self) -> None:
        cases: Dict[str, Dict[str, Any]] = {
            "only LRU eviction": {
                "eviction_policy_name": None,
                "eviction_config": None,
            },
            "probabilistic opt-in": {
                "opt_in_prob": 50,
                "percent_reserved_slots": 10,
            },
            "ID frequency tracking": {"track_id_freq": True},
            "custom runtime metadata": {"write_runtime_meta_dim": 1},
        }
        for expected_message, overrides in cases.items():
            with self.subTest(expected_message=expected_message):
                constructor_args: Dict[str, Any] = {
                    "zch_size": 10,
                    "device": torch.device("cpu"),
                    "total_num_buckets": 2,
                    "eviction_policy_name": HashZchEvictionPolicyName.LRU_EVICTION,
                    "eviction_config": HashZchEvictionConfig(
                        features=[],
                        single_ttl=12,
                    ),
                    "deduplicate_input_ids": True,
                }
                constructor_args.update(overrides)
                with self.assertRaisesRegex(AssertionError, expected_message):
                    HashZchManagedCollisionModule(**constructor_args)

    def test_lru_inference_rebuild_rejects_training_restore(self) -> None:
        for deduplicate_input_ids in (False, True):
            with self.subTest(deduplicate_input_ids=deduplicate_input_ids):
                module = HashZchManagedCollisionModule(
                    zch_size=10,
                    device=torch.device("cpu"),
                    total_num_buckets=2,
                    eviction_policy_name=HashZchEvictionPolicyName.LRU_EVICTION,
                    eviction_config=HashZchEvictionConfig(
                        features=[],
                        single_ttl=12,
                    ),
                    deduplicate_input_ids=deduplicate_input_ids,
                )

                module.reset_inference_mode()
                with self.assertRaisesRegex(
                    RuntimeError, "discarded the eviction metadata"
                ):
                    module.reset_intrainer_bulk_eval_mode()
                self.assertFalse(module._is_intrainer_bulk_eval)

                rebuilt_module = module.rebuild_with_output_id_range((5, 10))

                self.assertFalse(rebuilt_module.training)
                self.assertTrue(rebuilt_module._is_inference)
                self.assertFalse(rebuilt_module._is_intrainer_bulk_eval)
                self.assertEqual(
                    deduplicate_input_ids,
                    rebuilt_module._deduplicate_input_ids,
                )
                self.assertIsNone(rebuilt_module._eviction_policy_name)
                self.assertIsNone(rebuilt_module._hash_zch_metadata)

                with self.assertRaisesRegex(
                    RuntimeError, "reset_intrainer_bulk_eval_mode"
                ):
                    rebuilt_module.reset_training_mode()
                self.assertFalse(rebuilt_module.training)
                self.assertTrue(rebuilt_module._is_inference)

    @unittest.skipIf(
        torch.cuda.device_count() < 1,
        "Not enough GPUs, this test requires at least one GPU",
    )
    def test_lru_bulk_eval_rebuild_restores_training(self) -> None:
        for deduplicate_input_ids in (False, True):
            with self.subTest(deduplicate_input_ids=deduplicate_input_ids):
                module = HashZchManagedCollisionModule(
                    zch_size=64,
                    device=torch.device("cuda"),
                    total_num_buckets=2,
                    max_probe=64,
                    eviction_policy_name=HashZchEvictionPolicyName.LRU_EVICTION,
                    eviction_config=HashZchEvictionConfig(
                        features=[],
                        single_ttl=24,
                    ),
                    deduplicate_input_ids=deduplicate_input_ids,
                )
                initial_values = torch.arange(
                    0, 64, 2, dtype=torch.int64, device="cuda"
                )
                initial = JaggedTensor(
                    values=initial_values,
                    lengths=torch.tensor([32], dtype=torch.int64, device="cuda"),
                )
                with patch("time.time", return_value=100 * 3600):
                    module.remap({"feature": initial})

                source_identities = module._hash_zch_identities[:32].clone()
                source_metadata = none_throws(module._hash_zch_metadata)[:32].clone()
                module.reset_intrainer_bulk_eval_mode()
                with patch.object(
                    HashZchManagedCollisionModule,
                    "_create_zch_buffer",
                    autospec=True,
                    side_effect=HashZchManagedCollisionModule._create_zch_buffer,
                ) as create_zch_buffer:
                    rebuilt_module = module.rebuild_with_output_id_range((0, 32))
                self.assertEqual(create_zch_buffer.call_count, 1)

                self.assertFalse(rebuilt_module.training)
                self.assertTrue(rebuilt_module._is_inference)
                self.assertTrue(rebuilt_module._is_intrainer_bulk_eval)
                self.assertIsNotNone(rebuilt_module._hash_zch_metadata)

                state_dict = rebuilt_module.state_dict()
                state_dict["_hash_zch_identities"] = source_identities
                state_dict["_hash_zch_metadata"] = source_metadata
                rebuilt_module.load_state_dict(state_dict)
                torch.testing.assert_close(
                    rebuilt_module._hash_zch_identities,
                    source_identities,
                )
                torch.testing.assert_close(
                    none_throws(rebuilt_module._hash_zch_metadata),
                    source_metadata,
                )

                identities_before = rebuilt_module._hash_zch_identities.clone()
                metadata_before = none_throws(rebuilt_module._hash_zch_metadata).clone()
                readonly_values = torch.tensor(
                    [0, 2, 0], dtype=torch.int64, device="cuda"
                )
                readonly_output = rebuilt_module.remap(
                    {
                        "feature": JaggedTensor(
                            values=readonly_values,
                            lengths=torch.tensor([3], dtype=torch.int64, device="cuda"),
                        )
                    }
                )["feature"]
                self.assertEqual(3, readonly_output.values().numel())
                torch.testing.assert_close(
                    readonly_output.values()[0], readonly_output.values()[2]
                )
                torch.testing.assert_close(
                    rebuilt_module._hash_zch_identities, identities_before
                )
                torch.testing.assert_close(
                    none_throws(rebuilt_module._hash_zch_metadata), metadata_before
                )

                rebuilt_module.reset_training_mode()
                metadata = none_throws(rebuilt_module._hash_zch_metadata)
                self.assertTrue(rebuilt_module.training)
                self.assertFalse(rebuilt_module._is_inference)
                self.assertFalse(rebuilt_module._is_intrainer_bulk_eval)
                self.assertEqual(torch.Size([32, 1]), metadata.shape)
                self.assertEqual(torch.int32, metadata.dtype)
                self.assertEqual(rebuilt_module.device, metadata.device)

                new_value = torch.tensor([1_000], dtype=torch.int64, device="cuda")
                with patch("time.time", return_value=125 * 3600):
                    output = rebuilt_module.remap(
                        {
                            "feature": JaggedTensor(
                                values=new_value,
                                lengths=torch.tensor(
                                    [1], dtype=torch.int64, device="cuda"
                                ),
                            )
                        }
                    )["feature"]
                self.assertEqual(1, output.values().numel())
                self.assertEqual(
                    1,
                    torch.count_nonzero(
                        rebuilt_module._hash_zch_identities == 1_000
                    ).item(),
                )
                evicted_indices = rebuilt_module.evict()
                self.assertIsNotNone(evicted_indices)
                self.assertEqual(1, none_throws(evicted_indices).numel())

    @unittest.skipIf(
        torch.cuda.device_count() < 1,
        "Not enough GPUs, this test requires at least one GPU",
    )
    def test_lru_deduplication_after_cpu_to_cuda_move(self) -> None:
        module = HashZchManagedCollisionModule(
            zch_size=16,
            device=torch.device("cpu"),
            total_num_buckets=1,
            max_probe=16,
            eviction_policy_name=HashZchEvictionPolicyName.LRU_EVICTION,
            eviction_config=HashZchEvictionConfig(
                features=[],
                single_ttl=24,
            ),
            deduplicate_input_ids=True,
        ).to("cuda")
        values = torch.tensor([0, 0, 2], dtype=torch.int64)
        output = module.remap(
            {
                "feature": JaggedTensor(
                    values=values,
                    lengths=torch.tensor([3], dtype=torch.int64),
                )
            }
        )["feature"]

        self.assertEqual(torch.device("cpu"), output.values().device)
        self.assertEqual(3, output.values().numel())
        torch.testing.assert_close(output.values()[0], output.values()[1])
        self.assertEqual(
            1,
            torch.count_nonzero(module._hash_zch_identities == 0).item(),
        )
        self.assertEqual(
            module.device,
            none_throws(module._hash_zch_metadata).device,
        )

    @unittest.skipIf(
        torch.cuda.device_count() < 1,
        "Not enough GPUs, this test requires at least one GPU",
    )
    def test_lru_deduplicates_mutating_inputs(self) -> None:
        module = HashZchManagedCollisionModule(
            zch_size=64,
            device=torch.device("cuda"),
            total_num_buckets=1,
            max_probe=64,
            eviction_policy_name=HashZchEvictionPolicyName.LRU_EVICTION,
            eviction_config=HashZchEvictionConfig(
                features=[],
                single_ttl=24,
            ),
            deduplicate_input_ids=True,
        )
        rebuilt_module = module.rebuild_with_output_id_range((0, 64))
        self.assertTrue(rebuilt_module._deduplicate_input_ids)

        empty = JaggedTensor(
            values=torch.empty(0, dtype=torch.int64, device="cuda"),
            lengths=torch.tensor([0], dtype=torch.int64, device="cuda"),
        )
        empty_output = module.remap({"feature": empty})["feature"]
        self.assertEqual(0, empty_output.values().numel())
        torch.testing.assert_close(empty_output.lengths(), empty.lengths())

        initial = JaggedTensor(
            values=torch.arange(64, dtype=torch.int64, device="cuda"),
            lengths=torch.tensor([64], dtype=torch.int64, device="cuda"),
        )
        with patch("time.time", return_value=100 * 3600):
            module.remap({"feature": initial})

        duplicate_values = torch.full((128,), 1_000, dtype=torch.int64, device="cuda")
        duplicate_lengths = torch.tensor([64, 64], dtype=torch.int64, device="cuda")
        duplicate_weights = torch.arange(128, dtype=torch.float32, device="cuda")
        duplicates = JaggedTensor(
            values=duplicate_values,
            lengths=duplicate_lengths,
            weights=duplicate_weights,
        )
        with patch("time.time", return_value=125 * 3600):
            output = module.remap({"feature": duplicates})["feature"]

        self.assertEqual(128, output.values().numel())
        self.assertEqual(1, torch.unique(output.values()).numel())
        torch.testing.assert_close(output.lengths(), duplicate_lengths)
        torch.testing.assert_close(output.weights(), duplicate_weights)
        self.assertEqual(
            1,
            torch.count_nonzero(module._hash_zch_identities == 1_000).item(),
        )
        evicted_indices = module.evict()
        self.assertIsNotNone(evicted_indices)
        self.assertEqual(
            1,
            none_throws(evicted_indices).numel(),
            "evictions represent unique physical slots, not input occurrences",
        )

    @unittest.skipIf(
        torch.cuda.device_count() < 1,
        "Not enough GPUs, this test requires at least one GPU",
    )
    @given(hash_size=st.sampled_from([0, 80]), keep_original_indices=st.booleans())
    @settings(max_examples=6, deadline=None)
    def test_zch_hash_train_to_inf_block_bucketize_disabled_in_oss_compatibility(
        self, hash_size: int, keep_original_indices: bool
    ) -> None:
        # rank 0
        world_size = 2
        kjt = KeyedJaggedTensor(
            keys=["f"],
            values=torch.cat(
                [
                    torch.arange(0, 20, 2, dtype=torch.int64, device="cuda"),
                    torch.arange(30, 60, 3, dtype=torch.int64, device="cuda"),
                ]
            ),
            lengths=torch.cat(
                [
                    torch.tensor([4, 6], dtype=torch.int64, device="cuda"),
                    torch.tensor([4, 6], dtype=torch.int64, device="cuda"),
                ]
            ),
        )
        block_sizes = torch.tensor(
            [(size + world_size - 1) // world_size for size in [hash_size]],
            dtype=torch.int64,
            device="cuda",
        )

        bucketized_kjt, _ = bucketize_kjt_before_all2all(
            kjt,
            num_buckets=world_size,
            block_sizes=block_sizes,
            keep_original_indices=keep_original_indices,
        )
        in1, in2 = bucketized_kjt.split([len(kjt.keys())] * world_size)
        in1 = in1.to_dict()
        in2 = in2.to_dict()
        m0 = HashZchManagedCollisionModule(
            zch_size=20,
            device=torch.device("cuda"),
            input_hash_size=hash_size,
            total_num_buckets=2,
            eviction_policy_name=HashZchEvictionPolicyName.SINGLE_TTL_EVICTION,
            eviction_config=HashZchEvictionConfig(
                features=[],
                single_ttl=10,
            ),
        )
        m1 = m0.rebuild_with_output_id_range((0, 10))
        m2 = m0.rebuild_with_output_id_range((10, 20))

        # simulate calls to each rank
        o1 = m1(in1)
        o2 = m2(in2)

        m0.reset_inference_mode()
        full_zch_identities = torch.cat(
            [
                m1.state_dict()["_hash_zch_identities"],
                m2.state_dict()["_hash_zch_identities"],
            ]
        )
        state_dict = m0.state_dict()
        state_dict["_hash_zch_identities"] = full_zch_identities
        m0.load_state_dict(state_dict)

        # now pass in original kjt
        inf_input = kjt.to_dict()
        inf_output = m0(inf_input)

        torch.allclose(
            inf_output["f"].values(), torch.cat([o1["f"].values(), o2["f"].values()])
        )

    @unittest.skipIf(
        torch.cuda.device_count() < 1,
        "Not enough GPUs, this test requires at least one GPU",
    )
    @given(hash_size=st.sampled_from([0, 80]))
    @settings(max_examples=5, deadline=None)
    def test_zch_hash_train_rescales_two_disabled_in_oss_compatibility(
        self, hash_size: int
    ) -> None:
        keep_original_indices = False
        # rank 0
        world_size = 2
        kjt = KeyedJaggedTensor(
            keys=["f"],
            values=torch.cat(
                [
                    torch.randint(
                        0,
                        hash_size if hash_size > 0 else 1000,
                        (20,),
                        dtype=torch.int64,
                        device="cuda",
                    ),
                ]
            ),
            lengths=torch.cat(
                [
                    torch.tensor([4, 6], dtype=torch.int64, device="cuda"),
                    torch.tensor([4, 6], dtype=torch.int64, device="cuda"),
                ]
            ),
        )
        block_sizes = torch.tensor(
            [(size + world_size - 1) // world_size for size in [hash_size]],
            dtype=torch.int64,
            device="cuda",
        )
        sub_block_sizes = torch.tensor(
            [(size + 2 - 1) // 2 for size in [block_sizes[0]]],
            dtype=torch.int64,
            device="cuda",
        )
        bucketized_kjt, _ = bucketize_kjt_before_all2all(
            kjt,
            num_buckets=world_size,
            block_sizes=block_sizes,
            keep_original_indices=keep_original_indices,
        )
        in1, in2 = bucketized_kjt.split([len(kjt.keys())] * world_size)

        bucketized_in1, _ = bucketize_kjt_before_all2all(
            in1,
            num_buckets=2,
            block_sizes=sub_block_sizes,
            keep_original_indices=keep_original_indices,
        )
        bucketized_in2, _ = bucketize_kjt_before_all2all(
            in2,
            num_buckets=2,
            block_sizes=sub_block_sizes,
            keep_original_indices=keep_original_indices,
        )
        in1_1, in1_2 = bucketized_in1.split([len(kjt.keys())] * 2)
        in2_1, in2_2 = bucketized_in2.split([len(kjt.keys())] * 2)

        in1_1, in1_2 = in1_1.to_dict(), in1_2.to_dict()
        in2_1, in2_2 = in2_1.to_dict(), in2_2.to_dict()

        m0 = HashZchManagedCollisionModule(
            zch_size=20,
            device=torch.device("cuda"),
            input_hash_size=hash_size,
            total_num_buckets=4,
            eviction_policy_name=HashZchEvictionPolicyName.SINGLE_TTL_EVICTION,
            eviction_config=HashZchEvictionConfig(
                features=[],
                single_ttl=10,
            ),
        )

        m1_1 = m0.rebuild_with_output_id_range((0, 5))
        m1_2 = m0.rebuild_with_output_id_range((5, 10))
        m2_1 = m0.rebuild_with_output_id_range((10, 15))
        m2_2 = m0.rebuild_with_output_id_range((15, 20))

        # simulate calls to each rank
        o1_1 = m1_1(in1_1)
        o1_2 = m1_2(in1_2)
        o2_1 = m2_1(in2_1)
        o2_2 = m2_2(in2_2)

        m0.reset_inference_mode()

        full_zch_identities = torch.cat(
            [
                m1_1.state_dict()["_hash_zch_identities"],
                m1_2.state_dict()["_hash_zch_identities"],
                m2_1.state_dict()["_hash_zch_identities"],
                m2_2.state_dict()["_hash_zch_identities"],
            ]
        )
        state_dict = m0.state_dict()
        state_dict["_hash_zch_identities"] = full_zch_identities
        m0.load_state_dict(state_dict)

        # now pass in original kjt
        inf_input = kjt.to_dict()
        inf_output = m0(inf_input)
        torch.allclose(
            inf_output["f"].values(),
            torch.cat([x["f"].values() for x in [o1_1, o1_2, o2_1, o2_2]]),
        )

    @unittest.skipIf(
        torch.cuda.device_count() < 1,
        "Not enough GPUs, this test requires at least one GPU",
    )
    @given(hash_size=st.sampled_from([0, 80]))
    @settings(max_examples=5, deadline=None)
    def test_zch_hash_train_rescales_one(self, hash_size: int) -> None:
        keep_original_indices = True
        kjt = KeyedJaggedTensor(
            keys=["f"],
            values=torch.cat(
                [
                    torch.randint(
                        0,
                        hash_size if hash_size > 0 else 1000,
                        (20,),
                        dtype=torch.int64,
                        device="cuda",
                    ),
                ]
            ),
            lengths=torch.cat(
                [
                    torch.tensor([4, 6], dtype=torch.int64, device="cuda"),
                    torch.tensor([4, 6], dtype=torch.int64, device="cuda"),
                ]
            ),
        )

        # initialize mch with 8 buckets
        m0 = HashZchManagedCollisionModule(
            zch_size=40,
            device=torch.device("cuda"),
            input_hash_size=hash_size,
            total_num_buckets=4,
            eviction_policy_name=HashZchEvictionPolicyName.SINGLE_TTL_EVICTION,
            eviction_config=HashZchEvictionConfig(
                features=[],
                single_ttl=10,
            ),
        )

        # start with world_size = 2
        world_size = 2
        block_sizes = torch.tensor(
            [(size + world_size - 1) // world_size for size in [hash_size]],
            dtype=torch.int64,
            device="cuda",
        )

        m1_1 = m0.rebuild_with_output_id_range((0, 20))
        m2_1 = m0.rebuild_with_output_id_range((20, 40))

        # shard, now world size 1!
        if hash_size > 0:
            world_size = 1
            block_sizes = torch.tensor(
                [(size + world_size - 1) // world_size for size in [hash_size]],
                dtype=torch.int64,
                device="cuda",
            )
            # simulate kjt call
            bucketized_kjt, permute = bucketize_kjt_before_all2all(
                kjt,
                num_buckets=world_size,
                block_sizes=block_sizes,
                keep_original_indices=keep_original_indices,
                output_permute=True,
            )
            in1_2 = bucketized_kjt.split([len(kjt.keys())] * world_size)[0]
        else:
            bucketized_kjt, permute = bucketize_kjt_before_all2all(
                kjt,
                num_buckets=world_size,
                block_sizes=block_sizes,
                keep_original_indices=keep_original_indices,
                output_permute=True,
            )
            kjts = bucketized_kjt.split([len(kjt.keys())] * world_size)
            # rebuild kjt
            in1_2 = KeyedJaggedTensor(
                keys=kjts[0].keys(),
                values=torch.cat([kjts[0].values(), kjts[1].values()], dim=0),
                lengths=torch.cat([kjts[0].lengths(), kjts[1].lengths()], dim=0),
            )

        m1_2 = m0.rebuild_with_output_id_range((0, 40))
        m1_zch_identities = torch.cat(
            [
                m1_1.state_dict()["_hash_zch_identities"],
                m2_1.state_dict()["_hash_zch_identities"],
            ]
        )
        m1_zch_metadata = torch.cat(
            [
                m1_1.state_dict()["_hash_zch_metadata"],
                m2_1.state_dict()["_hash_zch_metadata"],
            ]
        )
        state_dict = m1_2.state_dict()
        state_dict["_hash_zch_identities"] = m1_zch_identities
        state_dict["_hash_zch_metadata"] = m1_zch_metadata
        m1_2.load_state_dict(state_dict)
        _ = m1_2(in1_2.to_dict())

        m0.reset_inference_mode()  # just clears out training state
        full_zch_identities = torch.cat(
            [
                m1_2.state_dict()["_hash_zch_identities"],
            ]
        )
        state_dict = m0.state_dict()
        state_dict["_hash_zch_identities"] = full_zch_identities
        m0.load_state_dict(state_dict)

        m1_2.eval()
        self.assertIs(m0.training, False)

        inf_input = kjt.to_dict()

        inf_output = m0(inf_input)
        o1_2 = m1_2(in1_2.to_dict())
        self.assertTrue(
            torch.allclose(
                inf_output["f"].values(),
                torch.index_select(
                    o1_2["f"].values(),
                    dim=0,
                    index=cast(torch.Tensor, permute),
                ),
            )
        )

    @unittest.skipIf(
        torch.cuda.device_count() < 1,
        "Not enough GPUs, this test requires at least one GPU",
    )
    @given(hash_size=st.sampled_from([0, 80]))
    @settings(max_examples=5, deadline=None)
    def test_zch_hash_train_rescales_four(self, hash_size: int) -> None:
        keep_original_indices = True
        kjt = KeyedJaggedTensor(
            keys=["f"],
            values=torch.cat(
                [
                    torch.randint(
                        0,
                        hash_size if hash_size > 0 else 1000,
                        (20,),
                        dtype=torch.int64,
                        device="cuda",
                    ),
                ]
            ),
            lengths=torch.cat(
                [
                    torch.tensor([4, 6], dtype=torch.int64, device="cuda"),
                    torch.tensor([4, 6], dtype=torch.int64, device="cuda"),
                ]
            ),
        )

        # initialize mch with 8 buckets
        m0 = HashZchManagedCollisionModule(
            zch_size=40,
            device=torch.device("cuda"),
            input_hash_size=hash_size,
            total_num_buckets=4,
            eviction_policy_name=HashZchEvictionPolicyName.SINGLE_TTL_EVICTION,
            eviction_config=HashZchEvictionConfig(
                features=[],
                single_ttl=10,
            ),
        )

        # start with world_size = 4
        world_size = 4
        block_sizes = torch.tensor(
            [(size + world_size - 1) // world_size for size in [hash_size]],
            dtype=torch.int64,
            device="cuda",
        )

        m1_1 = m0.rebuild_with_output_id_range((0, 10))
        m2_1 = m0.rebuild_with_output_id_range((10, 20))
        m3_1 = m0.rebuild_with_output_id_range((20, 30))
        m4_1 = m0.rebuild_with_output_id_range((30, 40))

        # shard, now world size 2!
        # start with world_size = 4
        if hash_size > 0:
            world_size = 2
            block_sizes = torch.tensor(
                [(size + world_size - 1) // world_size for size in [hash_size]],
                dtype=torch.int64,
                device="cuda",
            )
            # simulate kjt call
            bucketized_kjt, permute = bucketize_kjt_before_all2all(
                kjt,
                num_buckets=world_size,
                block_sizes=block_sizes,
                keep_original_indices=keep_original_indices,
                output_permute=True,
            )
            in1_2, in2_2 = bucketized_kjt.split([len(kjt.keys())] * world_size)
        else:
            bucketized_kjt, permute = bucketize_kjt_before_all2all(
                kjt,
                num_buckets=world_size,
                block_sizes=block_sizes,
                keep_original_indices=keep_original_indices,
                output_permute=True,
            )
            kjts = bucketized_kjt.split([len(kjt.keys())] * world_size)
            # rebuild kjt
            in1_2 = KeyedJaggedTensor(
                keys=kjts[0].keys(),
                values=torch.cat([kjts[0].values(), kjts[1].values()], dim=0),
                lengths=torch.cat([kjts[0].lengths(), kjts[1].lengths()], dim=0),
            )
            in2_2 = KeyedJaggedTensor(
                keys=kjts[2].keys(),
                values=torch.cat([kjts[2].values(), kjts[3].values()], dim=0),
                lengths=torch.cat([kjts[2].lengths(), kjts[3].lengths()], dim=0),
            )

        m1_2 = m0.rebuild_with_output_id_range((0, 20))
        m2_2 = m0.rebuild_with_output_id_range((20, 40))
        m1_zch_identities = torch.cat(
            [
                m1_1.state_dict()["_hash_zch_identities"],
                m2_1.state_dict()["_hash_zch_identities"],
            ]
        )
        m1_zch_metadata = torch.cat(
            [
                m1_1.state_dict()["_hash_zch_metadata"],
                m2_1.state_dict()["_hash_zch_metadata"],
            ]
        )
        state_dict = m1_2.state_dict()
        state_dict["_hash_zch_identities"] = m1_zch_identities
        state_dict["_hash_zch_metadata"] = m1_zch_metadata
        m1_2.load_state_dict(state_dict)

        m2_zch_identities = torch.cat(
            [
                m3_1.state_dict()["_hash_zch_identities"],
                m4_1.state_dict()["_hash_zch_identities"],
            ]
        )
        m2_zch_metadata = torch.cat(
            [
                m3_1.state_dict()["_hash_zch_metadata"],
                m4_1.state_dict()["_hash_zch_metadata"],
            ]
        )
        state_dict = m2_2.state_dict()
        state_dict["_hash_zch_identities"] = m2_zch_identities
        state_dict["_hash_zch_metadata"] = m2_zch_metadata
        m2_2.load_state_dict(state_dict)

        _ = m1_2(in1_2.to_dict())
        _ = m2_2(in2_2.to_dict())

        m0.reset_inference_mode()  # just clears out training state
        full_zch_identities = torch.cat(
            [
                m1_2.state_dict()["_hash_zch_identities"],
                m2_2.state_dict()["_hash_zch_identities"],
            ]
        )
        state_dict = m0.state_dict()
        state_dict["_hash_zch_identities"] = full_zch_identities
        m0.load_state_dict(state_dict)

        # now set all models to eval, and run kjt
        m1_2.eval()
        m2_2.eval()
        assert m0.training is False

        inf_input = kjt.to_dict()
        inf_output = m0(inf_input)

        o1_2 = m1_2(in1_2.to_dict())
        o2_2 = m2_2(in2_2.to_dict())
        self.assertTrue(
            torch.allclose(
                inf_output["f"].values(),
                torch.index_select(
                    torch.cat([x["f"].values() for x in [o1_2, o2_2]]),
                    dim=0,
                    index=cast(torch.Tensor, permute),
                ),
            )
        )

    @unittest.skipIf(
        torch.cuda.device_count() < 1,
        "This test requires at least one GPU",
    )
    def test_output_global_offset_tensor(self) -> None:
        m = HashZchManagedCollisionModule(
            zch_size=20,
            device=torch.device("cpu"),
            total_num_buckets=4,
        )
        self.assertIsNone(m._output_global_offset_tensor)

        bucket2 = m.rebuild_with_output_id_range((5, 10))
        self.assertIsNotNone(bucket2._output_global_offset_tensor)
        torch.testing.assert_close(
            bucket2._output_global_offset_tensor,
            torch.tensor([5]),
            rtol=0,
            atol=0,
        )
        self.assertEqual(bucket2._start_bucket, 1)

        m.reset_inference_mode()
        bucket3 = m.rebuild_with_output_id_range((10, 15))
        self.assertIsNotNone(bucket3._output_global_offset_tensor)
        torch.testing.assert_close(
            bucket3._output_global_offset_tensor,
            torch.tensor([10]),
            rtol=0,
            atol=0,
        )
        self.assertEqual(bucket3._start_bucket, 2)
        self.assertEqual(
            bucket3._output_global_offset_tensor.device.type,
            "cpu",
        )

        remapped_indices = bucket3.remap(
            {
                "test": JaggedTensor(
                    values=torch.tensor(
                        [6, 10, 14, 18, 22], dtype=torch.int64, device="cpu"
                    ),
                    lengths=torch.tensor([5], dtype=torch.int64, device="cpu"),
                )
            }
        )
        self.assertTrue(
            torch.allclose(
                remapped_indices["test"].values(), torch.tensor([14, 10, 10, 11, 10])
            )
        )

        gpu_zch = HashZchManagedCollisionModule(
            zch_size=20,
            device=torch.device("cuda"),
            total_num_buckets=4,
        )
        bucket4 = gpu_zch.rebuild_with_output_id_range((15, 20))
        self.assertIsNotNone(bucket4._output_global_offset_tensor)
        self.assertEqual(bucket4._output_global_offset_tensor.device.type, "cuda")
        self.assertEqual(
            bucket4._output_global_offset_tensor, torch.tensor([15], device="cuda")
        )

        meta_zch = HashZchManagedCollisionModule(
            zch_size=20,
            device=torch.device("meta"),
            total_num_buckets=4,
        )
        meta_zch.reset_inference_mode()
        self.assertIsNone(meta_zch._output_global_offset_tensor)
        bucket5 = meta_zch.rebuild_with_output_id_range((15, 20))
        self.assertIsNotNone(bucket5._output_global_offset_tensor)
        self.assertEqual(bucket5._output_global_offset_tensor.device.type, "cpu")
        self.assertEqual(bucket5._output_global_offset_tensor, torch.tensor([15]))

    @unittest.skipIf(
        torch.cuda.device_count() < 1,
        "This test requires at least one GPU",
    )
    def test_dynamically_switch_inference_training_mode(self) -> None:
        m = HashZchManagedCollisionModule(
            zch_size=4,
            device=torch.device("cuda"),
            total_num_buckets=2,
            eviction_policy_name=HashZchEvictionPolicyName.SINGLE_TTL_EVICTION,
            eviction_config=HashZchEvictionConfig(
                features=[],
                single_ttl=10,
            ),
            max_probe=4,
        )
        jt = JaggedTensor(
            values=torch.arange(0, 4, dtype=torch.int64, device="cuda"),
            lengths=torch.tensor([4], dtype=torch.int64, device="cuda"),
        )

        with patch("time.time") as mock_time:
            mock_time.return_value = 360000  # hour 100
            m.remap({"test": jt})

        self.assertTrue(m.training)
        self.assertFalse(m._is_inference)
        # pyrefly: ignore[missing-attribute]
        self.assertEqual(m._hash_zch_metadata.shape[0], 4)
        # pyrefly: ignore[no-matching-overload]
        self.assertTrue(torch.all(m._hash_zch_metadata == 110))
        self.assertEqual(
            m._eviction_policy_name, HashZchEvictionPolicyName.SINGLE_TTL_EVICTION
        )

        m.reset_intrainer_bulk_eval_mode()
        self.assertFalse(m.training)
        self.assertTrue(m._is_inference)
        # pyrefly: ignore[unnecessary-comparison]
        self.assertTrue(m._eviction_policy_name is None)
        self.assertTrue(m._eviction_module is None)

        with patch("time.time") as mock_time:
            mock_time.return_value = 540000  # hour 150
            m.remap({"test": jt})

        # check self._hash_zch_metadata is frozen
        # pyrefly: ignore[no-matching-overload]
        self.assertTrue(torch.all(m._hash_zch_metadata == 110).item())

        m.reset_training_mode()
        self.assertTrue(m.training)
        self.assertFalse(m._is_inference)
        self.assertEqual(
            m._eviction_policy_name, HashZchEvictionPolicyName.SINGLE_TTL_EVICTION
        )
        self.assertTrue(m._eviction_module is not None)

        with patch("time.time") as mock_time:
            mock_time.return_value = 540000
            m.remap({"test": jt})
            # check self._hash_zch_metadata is updated
            # pyrefly: ignore[no-matching-overload]
            self.assertTrue(torch.all(m._hash_zch_metadata == 160).item())

        m.reset_inference_mode()
        self.assertFalse(m.training)
        self.assertTrue(m._is_inference)
        self.assertTrue(m._eviction_policy_name is None)
        self.assertTrue(m._eviction_module is None)

    # pyrefly: ignore
    @unittest.skipIf(
        torch.cuda.device_count() < 1,
        "Not enough GPUs, this test requires at least one GPU",
    )
    def test_zch_hash_disable_fallback_no_nro_features(self) -> None:
        """
        Test that when mutate_miss_lengths=False and disable_fallback=True,
        the lengths are not mutated even though missed IDs are replaced with 0.
        This is useful for EC (EmbeddingCollection) where we want to keep original lengths.
        """
        m = HashZchManagedCollisionModule(
            zch_size=10,
            device=torch.device("cuda"),
            total_num_buckets=2,
            eviction_policy_name=HashZchEvictionPolicyName.SINGLE_TTL_EVICTION,
            eviction_config=HashZchEvictionConfig(
                features=[],
                single_ttl=10,
            ),
            max_probe=4,
            start_bucket=0,
            output_segments=None,
            disable_fallback=True,
            no_bag=True,
        )
        jt = JaggedTensor(
            values=torch.arange(0, 4, dtype=torch.int64, device="cuda"),
            lengths=torch.tensor([1, 1, 1, 1], dtype=torch.int64, device="cuda"),
        )
        # Run once to insert ids
        output0 = m.remap({"test": jt}, mutate_miss_lengths=True)
        # All values should be inserted, and lengths should remain unchanged
        torch.testing.assert_close(
            output0["test"].values(),
            torch.tensor([3, 5, 4, 6], dtype=torch.int64, device="cuda:0"),
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            output0["test"].lengths(),
            torch.tensor([1, 1, 1, 1], dtype=torch.int64, device="cuda:0"),
            rtol=0,
            atol=0,
        )

        m.reset_inference_mode()
        jt = JaggedTensor(
            values=torch.tensor([9, 0, 1, 4, 6, 8], dtype=torch.int64, device="cuda"),
            lengths=torch.tensor([6], dtype=torch.int64, device="cuda"),
        )
        # Run again in inference mode: only values 0 and 1 exist in the table.
        # With mutate_miss_lengths=False and no_bag=True:
        # - Missed IDs should be replaced with 0 instead of being removed
        # - Lengths should NOT be mutated to 0 for missed IDs
        output1 = m.remap({"test": jt}, mutate_miss_lengths=False)
        # For missed IDs (9, 4, 6, 8), remapped_ids should be 0 instead of being removed
        # remapped_ids: [0, 3, 5, 0, 0, 0] (where 0 is the fallback for misses)
        torch.testing.assert_close(
            output1["test"].values(),
            torch.tensor([0, 3, 5, 0, 0, 0], dtype=torch.int64, device="cuda:0"),
            rtol=0,
            atol=0,
        )
        # Lengths should remain unchanged (all 1s, not mutated to 0 for misses)
        torch.testing.assert_close(
            output1["test"].lengths(),
            torch.tensor([6], dtype=torch.int64, device="cuda:0"),
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            output1["test"].offsets(),
            torch.tensor([0, 6], dtype=torch.int64, device="cuda:0"),
            rtol=0,
            atol=0,
        )
        jt = JaggedTensor(
            values=torch.tensor([9, 0, 1, 4, 6, 8], dtype=torch.int64, device="cuda"),
            lengths=torch.tensor([1, 1, 1, 1, 1, 1], dtype=torch.int64, device="cuda"),
        )
        output2 = m.remap({"test": jt}, mutate_miss_lengths=True)
        # For missed IDs (9, 4, 6, 8), remapped_ids should be 0 instead of being removed
        # remapped_ids: [0, 3, 5, 0, 0, 0] (where 0 is the fallback for misses)
        torch.testing.assert_close(
            output2["test"].values(),
            torch.tensor([0, 3, 5, 0, 0, 0], dtype=torch.int64, device="cuda:0"),
            rtol=0,
            atol=0,
        )
        # Lengths should be mutated to 0 for misses
        torch.testing.assert_close(
            output2["test"].lengths(),
            torch.tensor([0, 1, 1, 0, 0, 0], dtype=torch.int64, device="cuda:0"),
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            output2["test"].offsets(),
            torch.tensor([0, 0, 1, 2, 2, 2, 2], dtype=torch.int64, device="cuda:0"),
            rtol=0,
            atol=0,
        )

    # Skipping this test because it is flaky on CI. TODO: T240185573 T240185565 investigate the flakiness and re-enable the test.
    @unittest.skipIf(
        torch.cuda.device_count() < 1,
        "Not enough GPUs, this test requires at least one GPU",
    )
    def test_zch_hash_disable_fallback_disabled_in_oss_compatibility(self) -> None:
        m = HashZchManagedCollisionModule(
            zch_size=30,
            device=torch.device("cuda"),
            total_num_buckets=2,
            eviction_policy_name=HashZchEvictionPolicyName.SINGLE_TTL_EVICTION,
            eviction_config=HashZchEvictionConfig(
                features=[],
                single_ttl=10,
            ),
            max_probe=4,
            disable_fallback=True,
            start_bucket=1,
            output_segments=[0, 10, 20],
        )
        jt = JaggedTensor(
            values=torch.arange(0, 4, dtype=torch.int64, device="cuda"),
            lengths=torch.tensor([1, 1, 1, 1], dtype=torch.int64, device="cuda"),
        )
        # Run once to insert ids
        output0 = m.remap({"test": jt})
        torch.testing.assert_close(
            output0["test"].values(),
            torch.tensor([8, 15, 11], dtype=torch.int64, device="cuda:0"),
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            output0["test"].lengths(),
            torch.tensor([1, 1, 0, 1], dtype=torch.int64, device="cuda:0"),
            rtol=0,
            atol=0,
        )
        m.reset_inference_mode()
        jt = JaggedTensor(
            values=torch.tensor([9, 0, 1, 4, 6, 8], dtype=torch.int64, device="cuda"),
            lengths=torch.tensor([1, 1, 1, 1, 1, 1], dtype=torch.int64, device="cuda"),
        )
        # Run again in inference mode and only values 0 and 1 exist.
        output1 = m.remap({"test": jt})
        torch.testing.assert_close(
            output1["test"].values(),
            torch.tensor([8, 15], dtype=torch.int64, device="cuda:0"),
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            output1["test"].lengths(),
            torch.tensor([0, 1, 1, 0, 0, 0], dtype=torch.int64, device="cuda:0"),
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            output1["test"].offsets(),
            torch.tensor([0, 0, 1, 2, 2, 2, 2], dtype=torch.int64, device="cuda:0"),
            rtol=0,
            atol=0,
        )

        m = HashZchManagedCollisionModule(
            zch_size=10,
            device=torch.device("cuda"),
            total_num_buckets=2,
            eviction_policy_name=HashZchEvictionPolicyName.SINGLE_TTL_EVICTION,
            eviction_config=HashZchEvictionConfig(
                features=[],
                single_ttl=10,
            ),
            max_probe=4,
            start_bucket=0,
            output_segments=None,
            disable_fallback=True,
        )
        jt = JaggedTensor(
            values=torch.arange(0, 4, dtype=torch.int64, device="cuda"),
            lengths=torch.tensor([1, 1, 1, 1], dtype=torch.int64, device="cuda"),
        )
        # Run once to insert ids
        output0 = m.remap({"test": jt})
        torch.testing.assert_close(
            output0["test"].values(),
            torch.tensor([3, 5, 4, 6], dtype=torch.int64, device="cuda:0"),
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            output0["test"].lengths(),
            torch.tensor([1, 1, 1, 1], dtype=torch.int64, device="cuda:0"),
            rtol=0,
            atol=0,
        )
        m.reset_inference_mode()
        jt = JaggedTensor(
            values=torch.tensor([9, 0, 1, 4, 6, 8], dtype=torch.int64, device="cuda"),
            lengths=torch.tensor([1, 1, 1, 1, 1, 1], dtype=torch.int64, device="cuda"),
        )
        # Run again in inference mode and only values 0 and 1 exist.
        output1 = m.remap({"test": jt})
        torch.testing.assert_close(
            output1["test"].values(),
            torch.tensor([3, 5], dtype=torch.int64, device="cuda:0"),
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            output1["test"].lengths(),
            torch.tensor([0, 1, 1, 0, 0, 0], dtype=torch.int64, device="cuda:0"),
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            output1["test"].offsets(),
            torch.tensor([0, 0, 1, 2, 2, 2, 2], dtype=torch.int64, device="cuda:0"),
            rtol=0,
            atol=0,
        )

    @unittest.skipIf(
        torch.cuda.device_count() < 1,
        "Not enough GPUs, this test requires at least one GPU",
    )
    def test_zch_hash_zero_rows(self) -> None:
        # When disabling fallback, for missed ids we should return zero rows in output embeddings.
        mc_emb_configs = [
            EmbeddingBagConfig(
                num_embeddings=10,
                embedding_dim=3,
                name="table_0",
                data_type=DataType.FP32,
                feature_names=["table_0"],
                pooling=PoolingType.SUM,
                weight_init_max=None,
                weight_init_min=None,
                init_fn=None,
                use_virtual_table=False,
                virtual_table_eviction_policy=None,
                total_num_buckets=1,
            )
        ]
        mc_modules: Dict[str, ManagedCollisionModule] = {
            "table_0": HashZchManagedCollisionModule(
                zch_size=10,
                device=torch.device("cuda"),
                max_probe=512,
                tb_logging_frequency=100,
                name="table_0",
                total_num_buckets=1,
                eviction_config=None,
                eviction_policy_name=None,
                opt_in_prob=-1,
                percent_reserved_slots=0,
                disable_fallback=True,
            )
        }
        mcebc = ManagedCollisionEmbeddingBagCollection(
            EmbeddingBagCollection(
                device=torch.device("cuda"),
                tables=mc_emb_configs,
                is_weighted=False,
            ),
            ManagedCollisionCollection(
                managed_collision_modules=mc_modules,
                embedding_configs=mc_emb_configs,
            ),
            return_remapped_features=True,
        )
        lengths = torch.tensor(
            [1, 1, 1, 1, 1], dtype=torch.int64, device=torch.device("cuda")
        )
        values = torch.tensor(
            [3, 4, 5, 6, 8],
            dtype=torch.int64,
            device=torch.device("cuda"),
        )
        features = KeyedJaggedTensor(
            keys=["table_0"],
            values=values,
            lengths=lengths,
        )
        # Run once to insert ids
        res = mcebc.forward(features)
        # pyrefly: ignore[bad-argument-type]
        mask = torch.abs(res[0]["table_0"]) == 0
        # For each row, check if all elements are True (i.e., close to zero)
        row_mask = mask.all(dim=1)
        # Get indices of zero rows
        self.assertEqual(torch.nonzero(row_mask, as_tuple=False).squeeze().numel(), 0)
        self.assertIsNotNone(res[1])
        torch.testing.assert_close(
            res[1]["table_0"].values(),
            torch.tensor([1, 2, 8, 9, 3], dtype=torch.int64, device="cuda:0"),
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            res[1]["table_0"].lengths(),
            torch.tensor([1, 1, 1, 1, 1], dtype=torch.int64, device="cuda:0"),
            rtol=0,
            atol=0,
        )
        # pyrefly: ignore[not-callable]
        mcebc._managed_collision_collection._managed_collision_modules[
            "table_0"
        ].reset_inference_mode()
        lengths = torch.tensor(
            [1, 1, 1, 1, 1, 1], dtype=torch.int64, device=torch.device("cuda")
        )
        values = torch.tensor(
            [0, 4, 5, 1, 2, 8],
            dtype=torch.int64,
            device=torch.device("cuda"),
        )
        features = KeyedJaggedTensor(
            keys=["table_0"],
            values=values,
            lengths=lengths,
        )
        # Run once to insert ids.
        res = mcebc.forward(features)
        torch.testing.assert_close(
            # pyrefly: ignore[unsupported-operation]
            res[1]["table_0"].values(),
            torch.tensor([2, 8, 3], dtype=torch.int64, device="cuda:0"),
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            # pyrefly: ignore[unsupported-operation]
            res[1]["table_0"].lengths(),
            torch.tensor([0, 1, 1, 0, 0, 1], dtype=torch.int64, device="cuda:0"),
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            # pyrefly: ignore[unsupported-operation]
            res[1]["table_0"].offsets(),
            torch.tensor([0, 0, 1, 2, 2, 2, 3], dtype=torch.int64, device="cuda:0"),
            rtol=0,
            atol=0,
        )
        # pyrefly: ignore[bad-argument-type]
        mask = torch.abs(res[0]["table_0"]) == 0
        # For each row, check if all elements are True (i.e., close to zero)
        row_mask = mask.all(dim=1)
        # Get indices of zero rows
        torch.testing.assert_close(
            torch.tensor([0, 3, 4], device="cuda:0"),
            torch.nonzero(row_mask, as_tuple=False).squeeze(),
            rtol=0,
            atol=0,
        )

    @unittest.skipIf(
        torch.cuda.device_count() < 1,
        "Not enough GPUs, this test requires at least one GPU",
    )
    def test_zch_hash_disable_fallback_sharded_module_disabled_in_oss_compatibility(
        self,
    ) -> None:
        # Lengths should not be modified when disabling fallback in traning eval.
        m = HashZchManagedCollisionModule(
            zch_size=30,
            device=torch.device("cuda"),
            total_num_buckets=2,
            eviction_policy_name=HashZchEvictionPolicyName.SINGLE_TTL_EVICTION,
            eviction_config=HashZchEvictionConfig(
                features=[],
                single_ttl=10,
            ),
            max_probe=4,
            disable_fallback=True,
            start_bucket=1,
            end_bucket=2,
            output_segments=[0, 10, 20],
            is_inference=False,
        )
        jt = JaggedTensor(
            values=torch.arange(0, 4, dtype=torch.int64, device="cuda"),
            lengths=torch.tensor(
                [1, 1, 1, 0, 0, 0, 1, 0], dtype=torch.int64, device="cuda"
            ),
        )
        # Run once to insert ids
        output0 = m.remap({"test": jt})
        torch.testing.assert_close(
            output0["test"].values(),
            torch.tensor([8, 15, 11], dtype=torch.int64, device="cuda:0"),
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            output0["test"].lengths(),
            torch.tensor([1, 1, 0, 0, 0, 0, 1, 0], dtype=torch.int64, device="cuda:0"),
            rtol=0,
            atol=0,
        )
        m.eval()
        self.assertFalse(m.training)
        m._evicted_indices = []
        jt = JaggedTensor(
            values=torch.tensor([9, 0, 1, 4, 6, 8], dtype=torch.int64, device="cuda"),
            # Assume there are two ranks.
            lengths=torch.tensor(
                [1, 0, 1, 0, 1, 1, 1, 0, 1, 0, 0, 0],
                dtype=torch.int64,
                device="cuda",
            ),
        )
        # Run again in training eval mode and only values 0 and 1 exist.
        output = m.remap({"test": jt})
        torch.testing.assert_close(
            output["test"].values(),
            torch.tensor([8, 15], dtype=torch.int64, device="cuda:0"),
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            output["test"].lengths(),
            torch.tensor(
                [0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0],
                dtype=torch.int64,
                device="cuda:0",
            ),
            rtol=0,
            atol=0,
        )

    # pyre-ignore[56]
    @unittest.skipIf(
        torch.cuda.device_count() < 1,
        "Not enough GPUs, this test requires at least one GPU",
    )
    def test_zch_hash_disable_fallback_no_bag(self) -> None:
        """
        Test that when no_bag=True and disable_fallback=True,
        missed IDs are replaced with 0 instead of being filtered out.
        This is useful for EC (EmbeddingCollection) where we don't pool embeddings.
        """
        m = HashZchManagedCollisionModule(
            zch_size=10,
            device=torch.device("cuda"),
            total_num_buckets=2,
            eviction_policy_name=HashZchEvictionPolicyName.SINGLE_TTL_EVICTION,
            eviction_config=HashZchEvictionConfig(
                features=[],
                single_ttl=10,
            ),
            max_probe=4,
            start_bucket=0,
            output_segments=None,
            disable_fallback=True,
            no_bag=True,
        )
        jt = JaggedTensor(
            values=torch.arange(0, 4, dtype=torch.int64, device="cuda"),
            lengths=torch.tensor([1, 1, 1, 1], dtype=torch.int64, device="cuda"),
        )
        # Run once to insert ids
        output0 = m.remap({"test": jt})
        # All values should be inserted
        self.assertTrue(
            torch.equal(
                output0["test"].values(),
                torch.tensor([3, 5, 4, 6], dtype=torch.int64, device="cuda:0"),
            )
        )
        self.assertTrue(
            torch.equal(
                output0["test"].lengths(),
                torch.tensor([1, 1, 1, 1], dtype=torch.int64, device="cuda:0"),
            )
        )

        m.reset_inference_mode()
        jt = JaggedTensor(
            values=torch.tensor([9, 0, 1, 4, 6, 8], dtype=torch.int64, device="cuda"),
            lengths=torch.tensor([1, 1, 1, 1, 1, 1], dtype=torch.int64, device="cuda"),
        )
        # Run again in inference mode: only values 0 and 1 exist in the table.
        # With no_bag=True:
        # - Missed IDs should be replaced with 0 instead of being removed
        # - Lengths should still be mutated to 0 for missed IDs (since mutate_miss_lengths defaults to True)
        output1 = m.remap({"test": jt})
        # For missed IDs (9, 4, 6, 8), remapped_ids should be 0 instead of being removed
        self.assertTrue(
            torch.equal(
                output1["test"].values(),
                torch.tensor([0, 3, 5, 0, 0, 0], dtype=torch.int64, device="cuda:0"),
            )
        )
        # Lengths should be mutated to 0 for misses (default mutate_miss_lengths=True behavior)
        self.assertTrue(
            torch.equal(
                output1["test"].lengths(),
                torch.tensor([0, 1, 1, 0, 0, 0], dtype=torch.int64, device="cuda:0"),
            )
        )
        self.assertTrue(
            torch.equal(
                output1["test"].offsets(),
                torch.tensor([0, 0, 1, 2, 2, 2, 2], dtype=torch.int64, device="cuda:0"),
            )
        )

        # Run again in inference mode: only values 0 and 1 exist in the table.
        # With mutate_miss_lengths=False and no_bag=True:
        # - Missed IDs should be replaced with 0 instead of being removed
        # - Lengths should NOT be mutated to 0 for missed IDs
        jt1 = JaggedTensor(
            values=torch.tensor([9, 0, 1, 4, 6, 8], dtype=torch.int64, device="cuda"),
            lengths=torch.tensor([6], dtype=torch.int64, device="cuda"),
        )
        output1 = m.remap({"test": jt1}, mutate_miss_lengths=False)
        # For missed IDs (9, 4, 6, 8), remapped_ids should be 0 instead of being removed
        self.assertTrue(
            torch.equal(
                output1["test"].values(),
                torch.tensor([0, 3, 5, 0, 0, 0], dtype=torch.int64, device="cuda:0"),
            )
        )
        # Lengths should remain unchanged (all 1s, not mutated to 0 for misses)
        self.assertTrue(
            torch.equal(
                output1["test"].lengths(),
                torch.tensor([6], dtype=torch.int64, device="cuda:0"),
            )
        )
        self.assertTrue(
            torch.equal(
                output1["test"].offsets(),
                torch.tensor([0, 6], dtype=torch.int64, device="cuda:0"),
            )
        )

    # pyre-ignore[56]
    @unittest.skipIf(
        torch.cuda.device_count() < 1,
        "Not enough GPUs, this test requires at least one GPU",
    )
    def test_zch_hash_disable_fallback_mutate_miss_lengths_false(self) -> None:
        """
        Test that when mutate_miss_lengths=False and disable_fallback=True,
        lengths are NOT mutated even though missed IDs are handled.
        This is useful for non-NRO features in EC where we want to keep original lengths.
        """
        m = HashZchManagedCollisionModule(
            zch_size=10,
            device=torch.device("cuda"),
            total_num_buckets=2,
            eviction_policy_name=HashZchEvictionPolicyName.SINGLE_TTL_EVICTION,
            eviction_config=HashZchEvictionConfig(
                features=[],
                single_ttl=10,
            ),
            max_probe=4,
            start_bucket=0,
            output_segments=None,
            disable_fallback=True,
            no_bag=False,  # for ebc
        )
        jt0 = JaggedTensor(
            values=torch.arange(0, 4, dtype=torch.int64, device="cuda"),
            lengths=torch.tensor([1, 1, 1, 1], dtype=torch.int64, device="cuda"),
        )
        # Run once to insert ids
        output0 = m.remap({"test": jt0}, mutate_miss_lengths=False)
        # All values should be inserted, and lengths should remain unchanged
        self.assertTrue(
            torch.equal(
                output0["test"].values(),
                torch.tensor([3, 5, 4, 6], dtype=torch.int64, device="cuda:0"),
            )
        )
        self.assertTrue(
            torch.equal(
                output0["test"].lengths(),
                torch.tensor([1, 1, 1, 1], dtype=torch.int64, device="cuda:0"),
            )
        )

        m.reset_inference_mode()
        jt1 = JaggedTensor(
            values=torch.tensor([9, 0, 1, 4, 6, 8], dtype=torch.int64, device="cuda"),
            lengths=torch.tensor([6], dtype=torch.int64, device="cuda"),
        )
        # Run again in inference mode: only values 0 and 1 exist in the table.
        # With mutate_miss_lengths=False and no_bag=True:
        # - Missed IDs should be replaced with 0 instead of being removed
        # - Lengths should NOT be mutated to 0 for missed IDs
        output1 = m.remap({"test": jt1}, mutate_miss_lengths=False)
        # For missed IDs (9, 4, 6, 8), remapped_ids should be 0 instead of being removed
        self.assertTrue(
            torch.equal(
                output1["test"].values(),
                torch.tensor([3, 5], dtype=torch.int64, device="cuda:0"),
            )
        )
        # Lengths should remain unchanged (all 1s, not mutated to 0 for misses)
        self.assertTrue(
            torch.equal(
                output1["test"].lengths(),
                torch.tensor([6], dtype=torch.int64, device="cuda:0"),
            )
        )
        self.assertTrue(
            torch.equal(
                output1["test"].offsets(),
                torch.tensor([0, 6], dtype=torch.int64, device="cuda:0"),
            )
        )

    def test_is_sharded_property(self) -> None:
        # Non-sharded: full module with all buckets
        m = HashZchManagedCollisionModule(
            zch_size=20,
            device=torch.device("cpu"),
            total_num_buckets=4,
        )
        self.assertFalse(m.is_sharded)

        # Sharded via rebuild_with_output_id_range
        shard = m.rebuild_with_output_id_range((0, 5))
        self.assertTrue(shard.is_sharded)

        shard2 = m.rebuild_with_output_id_range((5, 10))
        self.assertTrue(shard2.is_sharded)

        # Full range rebuild is not sharded
        full = m.rebuild_with_output_id_range((0, 20))
        self.assertFalse(full.is_sharded)

    def test_is_sharded_with_start_bucket(self) -> None:
        # Module created directly with start_bucket (simulating a shard)
        m = HashZchManagedCollisionModule(
            zch_size=30,
            device=torch.device("cpu"),
            total_num_buckets=2,
            start_bucket=1,
            output_segments=[0, 10, 20],
        )
        self.assertTrue(m.is_sharded)

        # Module with start_bucket=0 and all buckets is not sharded
        m2 = HashZchManagedCollisionModule(
            zch_size=20,
            device=torch.device("cpu"),
            total_num_buckets=2,
            start_bucket=0,
        )
        self.assertFalse(m2.is_sharded)

    def test_reserved_indices_for_buckets(self) -> None:
        """Test getting reserved indices for each bucket over 4 ranks."""
        # table_size = 80
        # 4 ranks, so each rank holds 20 rows
        # 8 buckets, so each rank gets two buckets and each bucket holds 10 rows.
        # each bucket has size 10, and 10 percent of them are reserved so 1 row.
        m = HashZchManagedCollisionModule(
            zch_size=80,
            device=torch.device("cpu"),
            total_num_buckets=8,
            percent_reserved_slots=10.0,
            opt_in_prob=1,
        )
        # Since the buckets are all the same size, then local reserved indices
        #  are all the same, so forloop over all 4 shards.
        for shard_id_range in [(0, 20), (20, 40), (40, 60), (60, 80)]:
            m1 = m.rebuild_with_output_id_range(shard_id_range)
            reserved_indices = m1.get_indices_of_reserved_slots_per_bucket()
            torch.testing.assert_close(
                reserved_indices,
                torch.tensor([9, 19]),
                rtol=0,
                atol=0,
            )

    @unittest.skipIf(
        torch.cuda.device_count() < 1,
        "Not enough GPUs, this test requires at least one GPU",
    )
    def test_compute_lengths_from_hits(self) -> None:
        # Simple case: 4 samples, each with 1 ID, some are hits
        lengths = torch.tensor([1, 1, 1, 1], dtype=torch.int64, device="cuda")
        hit_indices = torch.tensor([True, False, True, False], device="cuda")
        result = _compute_lengths_from_hits(lengths, hit_indices)
        torch.testing.assert_close(
            result,
            torch.tensor([1, 0, 1, 0], dtype=torch.int64, device="cuda"),
            rtol=0,
            atol=0,
        )

        # Variable lengths: samples with different numbers of IDs
        lengths = torch.tensor([3, 2, 1], dtype=torch.int64, device="cuda")
        # 6 IDs total: first 3 belong to sample 0, next 2 to sample 1, last 1 to sample 2
        hit_indices = torch.tensor(
            [True, False, True, True, False, True], device="cuda"
        )
        result = _compute_lengths_from_hits(lengths, hit_indices)
        torch.testing.assert_close(
            result,
            torch.tensor([2, 1, 1], dtype=torch.int64, device="cuda"),
            rtol=0,
            atol=0,
        )

        # All hits
        lengths = torch.tensor([2, 3], dtype=torch.int64, device="cuda")
        hit_indices = torch.tensor([True, True, True, True, True], device="cuda")
        result = _compute_lengths_from_hits(lengths, hit_indices)
        torch.testing.assert_close(
            result,
            torch.tensor([2, 3], dtype=torch.int64, device="cuda"),
            rtol=0,
            atol=0,
        )

        # No hits
        lengths = torch.tensor([2, 3], dtype=torch.int64, device="cuda")
        hit_indices = torch.tensor([False, False, False, False, False], device="cuda")
        result = _compute_lengths_from_hits(lengths, hit_indices)
        torch.testing.assert_close(
            result,
            torch.tensor([0, 0], dtype=torch.int64, device="cuda"),
            rtol=0,
            atol=0,
        )

        # Sparse lengths (simulating distributed execution with zero-length samples)
        lengths = torch.tensor(
            [0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 1], dtype=torch.int64, device="cuda"
        )
        hit_indices = torch.tensor([True, False, True, True, False], device="cuda")
        result = _compute_lengths_from_hits(lengths, hit_indices)
        torch.testing.assert_close(
            result,
            torch.tensor(
                [0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 1, 0],
                dtype=torch.int64,
                device="cuda",
            ),
            rtol=0,
            atol=0,
        )

    @unittest.skipIf(
        torch.cuda.device_count() < 1,
        "Not enough GPUs, this test requires at least one GPU",
    )
    def test_mc_module_forward(self) -> None:
        embedding_configs = [
            EmbeddingConfig(
                name="t1",
                num_embeddings=100,
                embedding_dim=8,
                feature_names=["f1", "f2"],
            ),
            EmbeddingConfig(
                name="t2",
                num_embeddings=100,
                embedding_dim=8,
                feature_names=["f3", "f4"],
            ),
        ]

        mc_modules = {
            "t1": HashZchManagedCollisionModule(
                zch_size=100,
                device=torch.device("cpu"),
                total_num_buckets=1,
                eviction_policy_name=HashZchEvictionPolicyName.SINGLE_TTL_EVICTION,
                eviction_config=HashZchEvictionConfig(
                    features=[],
                    single_ttl=10,
                ),
            ),
            "t2": HashZchManagedCollisionModule(
                zch_size=100,
                device=torch.device("cpu"),
                total_num_buckets=1,
                eviction_policy_name=HashZchEvictionPolicyName.SINGLE_TTL_EVICTION,
                eviction_config=HashZchEvictionConfig(
                    features=[],
                    single_ttl=10,
                ),
            ),
        }
        for mc_module in mc_modules.values():
            mc_module.reset_inference_mode()
        mc_ebc = ManagedCollisionCollection(
            # pyrefly: ignore[bad-argument-type]
            managed_collision_modules=mc_modules,
            embedding_configs=embedding_configs,
        )
        kjt = KeyedJaggedTensor(
            keys=["f1", "f2", "f3", "f4"],
            values=torch.cat(
                [
                    torch.arange(0, 20, 2, dtype=torch.int64, device="cpu"),
                    torch.arange(30, 60, 3, dtype=torch.int64, device="cpu"),
                    torch.arange(20, 30, 2, dtype=torch.int64, device="cpu"),
                    torch.arange(0, 20, 2, dtype=torch.int64, device="cpu"),
                ]
            ),
            lengths=torch.cat(
                [
                    torch.tensor([4, 6], dtype=torch.int64, device="cpu"),
                    torch.tensor([5, 5], dtype=torch.int64, device="cpu"),
                    torch.tensor([1, 4], dtype=torch.int64, device="cpu"),
                    torch.tensor([7, 3], dtype=torch.int64, device="cpu"),
                ]
            ),
        )
        res = mc_ebc.forward(kjt)
        self.assertTrue(torch.equal(res.lengths(), kjt.lengths()))
        self.assertTrue(
            torch.equal(
                res.lengths(), torch.tensor([4, 6, 5, 5, 1, 4, 7, 3], dtype=torch.int64)
            )
        )

    @unittest.skipIf(
        torch.cuda.device_count() < 1,
        "Not enough GPUs, this test requires at least one GPU",
    )
    def test_mc_module_lookup_remapped_lengths_mask(self) -> None:
        embedding_configs = [
            EmbeddingBagConfig(
                name="t1",
                num_embeddings=100,
                embedding_dim=8,
                feature_names=["f1"],
            ),
            EmbeddingBagConfig(
                name="t2",
                num_embeddings=100,
                embedding_dim=8,
                feature_names=["f2"],
            ),
        ]

        mc_modules = {
            "t1": HashZchManagedCollisionModule(
                zch_size=100,
                device=torch.device("cpu"),
                total_num_buckets=1,
                eviction_policy_name=HashZchEvictionPolicyName.SINGLE_TTL_EVICTION,
                eviction_config=HashZchEvictionConfig(
                    features=[],
                    single_ttl=10,
                ),
                disable_fallback=False,
            ),
            "t2": HashZchManagedCollisionModule(
                zch_size=100,
                device=torch.device("cpu"),
                total_num_buckets=1,
                eviction_policy_name=HashZchEvictionPolicyName.SINGLE_TTL_EVICTION,
                eviction_config=HashZchEvictionConfig(
                    features=[],
                    single_ttl=10,
                ),
                disable_fallback=False,
            ),
        }
        for mc_module in mc_modules.values():
            mc_module.reset_inference_mode()
        kjt = KeyedJaggedTensor(
            keys=["f1", "f2"],
            values=torch.cat(
                [
                    torch.arange(0, 20, 2, dtype=torch.int64, device="cpu"),
                    torch.arange(30, 60, 3, dtype=torch.int64, device="cpu"),
                ]
            ),
            lengths=torch.cat(
                [
                    torch.ones([10], dtype=torch.int64, device="cpu"),
                    torch.ones([10], dtype=torch.int64, device="cpu"),
                ]
            ),
        )
        mc_ebc = None
        mc_ebc = ManagedCollisionEmbeddingBagCollection(
            EmbeddingBagCollection(
                device=torch.device("cuda"),
                tables=embedding_configs,
                is_weighted=False,
            ),
            ManagedCollisionCollection(
                # pyrefly: ignore[bad-argument-type]
                managed_collision_modules=mc_modules,
                embedding_configs=embedding_configs,
            ),
            return_remapped_features=True,
        )
        mask = mc_ebc.lookup_remapped_lengths_mask(kjt)
        self.assertTrue(torch.equal(mask, torch.ones(20, dtype=torch.bool)))

    @unittest.skipIf(
        torch.cuda.device_count() < 1,
        "Not enough GPUs, this test requires at least one GPU",
    )
    def test_mc_module_lookup_remapped_lengths_mask_no_fallback(self) -> None:
        embedding_configs = [
            EmbeddingBagConfig(
                name="t1",
                num_embeddings=100,
                embedding_dim=8,
                feature_names=["f1"],
            ),
            EmbeddingBagConfig(
                name="t2",
                num_embeddings=100,
                embedding_dim=8,
                feature_names=["f2"],
            ),
        ]

        mc_modules = {
            "t1": HashZchManagedCollisionModule(
                zch_size=100,
                device=torch.device("cpu"),
                total_num_buckets=1,
                eviction_policy_name=HashZchEvictionPolicyName.SINGLE_TTL_EVICTION,
                eviction_config=HashZchEvictionConfig(
                    features=[],
                    single_ttl=10,
                ),
                disable_fallback=True,
            ),
            "t2": HashZchManagedCollisionModule(
                zch_size=100,
                device=torch.device("cpu"),
                total_num_buckets=1,
                eviction_policy_name=HashZchEvictionPolicyName.SINGLE_TTL_EVICTION,
                eviction_config=HashZchEvictionConfig(
                    features=[],
                    single_ttl=10,
                ),
                disable_fallback=True,
            ),
        }
        for mc_module in mc_modules.values():
            mc_module.reset_inference_mode()
        kjt = KeyedJaggedTensor(
            keys=["f1", "f2"],
            values=torch.cat(
                [
                    torch.arange(0, 20, 2, dtype=torch.int64, device="cpu"),
                    torch.arange(30, 60, 3, dtype=torch.int64, device="cpu"),
                ]
            ),
            lengths=torch.cat(
                [
                    torch.ones([10], dtype=torch.int64, device="cpu"),
                    torch.ones([10], dtype=torch.int64, device="cpu"),
                ]
            ),
        )
        mc_ebc: Optional[ManagedCollisionEmbeddingBagCollection] = None
        mc_ebc = ManagedCollisionEmbeddingBagCollection(
            EmbeddingBagCollection(
                device=torch.device("cuda"),
                tables=embedding_configs,
                is_weighted=False,
            ),
            ManagedCollisionCollection(
                # pyrefly: ignore[bad-argument-type]
                managed_collision_modules=mc_modules,
                embedding_configs=embedding_configs,
            ),
            return_remapped_features=True,
        )
        mask = mc_ebc.lookup_remapped_lengths_mask(kjt)
        # It should be all cache miss as we initialize identity tensor as -1.
        self.assertTrue(torch.equal(mask, torch.zeros(20, dtype=torch.bool)))


class TestWriteRuntimeMeta(unittest.TestCase):
    @unittest.skipIf(
        torch.cuda.device_count() < 1,
        "Not enough GPUs, this test requires at least one GPU",
    )
    def test_write_runtime_meta_dim_initialization(self) -> None:
        m = HashZchManagedCollisionModule(
            zch_size=10,
            device=torch.device("cuda"),
            total_num_buckets=2,
            write_runtime_meta_dim=3,
        )
        self.assertIsNotNone(m._hash_zch_runtime_meta)
        self.assertEqual(m._hash_zch_runtime_meta.shape, (10, 3))
        self.assertEqual(m._hash_zch_runtime_meta.dtype, torch.int64)
        self.assertFalse(m._hash_zch_runtime_meta.requires_grad)
        # All zeros initially
        torch.testing.assert_close(
            m._hash_zch_runtime_meta,
            torch.zeros(10, 3, dtype=torch.int64, device="cuda"),
            rtol=0,
            atol=0,
        )

    def test_write_runtime_meta_dim_zero_no_init(self) -> None:
        m = HashZchManagedCollisionModule(
            zch_size=10,
            device=torch.device("cpu"),
            total_num_buckets=2,
            write_runtime_meta_dim=0,
        )
        self.assertIsNone(m._hash_zch_runtime_meta)

    def test_write_runtime_meta_dim_conflicts_with_track_id_freq(self) -> None:
        with self.assertRaises(AssertionError):
            HashZchManagedCollisionModule(
                zch_size=10,
                device=torch.device("cpu"),
                total_num_buckets=2,
                write_runtime_meta_dim=3,
                track_id_freq=True,
            )

    @unittest.skipIf(
        torch.cuda.device_count() < 1,
        "Not enough GPUs, this test requires at least one GPU",
    )
    def test_remap_with_write_weights(self) -> None:
        m = HashZchManagedCollisionModule(
            zch_size=10,
            device=torch.device("cuda"),
            total_num_buckets=2,
            write_runtime_meta_dim=2,
            eviction_policy_name=HashZchEvictionPolicyName.SINGLE_TTL_EVICTION,
            eviction_config=HashZchEvictionConfig(
                features=[],
                single_ttl=10,
            ),
            max_probe=4,
        )
        jt = JaggedTensor(
            values=torch.tensor([10, 20, 30], dtype=torch.int64, device="cuda"),
            lengths=torch.tensor([3], dtype=torch.int64, device="cuda"),
        )
        write_weights = torch.tensor(
            [[100, 200], [300, 400], [500, 600]], dtype=torch.int64, device="cuda"
        )
        output = m.remap({"test": jt}, write_weights=write_weights)
        self.assertIn("test", output)

        # Verify runtime meta was updated for the inserted IDs
        remapped_ids = output["test"].values()
        looked_up = m.lookup_custom_runtime_meta(remapped_ids)
        self.assertEqual(looked_up.shape, (3, 2))
        # The looked up values should match the write_weights (viewed as int64)
        torch.testing.assert_close(
            looked_up,
            write_weights.view(torch.int64),
            rtol=0,
            atol=0,
        )

    @unittest.skipIf(
        torch.cuda.device_count() < 1,
        "Not enough GPUs, this test requires at least one GPU",
    )
    def test_lookup_custom_runtime_meta(self) -> None:
        m = HashZchManagedCollisionModule(
            zch_size=8,
            device=torch.device("cuda"),
            total_num_buckets=2,
            write_runtime_meta_dim=1,
        )
        # Manually set runtime meta
        m._hash_zch_runtime_meta = torch.nn.Parameter(
            torch.arange(0, 8, dtype=torch.int64, device="cuda").unsqueeze(1),
            requires_grad=False,
        )
        indices = torch.tensor([0, 3, 7], dtype=torch.int64, device="cuda")
        result = m.lookup_custom_runtime_meta(indices)
        torch.testing.assert_close(
            result,
            torch.tensor([[0], [3], [7]], dtype=torch.int64, device="cuda"),
            rtol=0,
            atol=0,
        )

    @unittest.skipIf(
        torch.cuda.device_count() < 1,
        "Not enough GPUs, this test requires at least one GPU",
    )
    def test_eviction_zeroes_runtime_meta(self) -> None:
        m = HashZchManagedCollisionModule(
            zch_size=4,
            device=torch.device("cuda"),
            total_num_buckets=2,
            write_runtime_meta_dim=1,
            eviction_policy_name=HashZchEvictionPolicyName.SINGLE_TTL_EVICTION,
            eviction_config=HashZchEvictionConfig(
                features=[],
                single_ttl=1,
            ),
            max_probe=4,
        )
        # Insert IDs with write_weights
        jt = JaggedTensor(
            values=torch.tensor([10, 20], dtype=torch.int64, device="cuda"),
            lengths=torch.tensor([2], dtype=torch.int64, device="cuda"),
        )
        write_weights = torch.tensor([[99], [88]], dtype=torch.int64, device="cuda")
        output = m.remap({"test": jt}, write_weights=write_weights)
        remapped_ids = output["test"].values()

        # Verify runtime meta was set
        looked_up = m.lookup_custom_runtime_meta(remapped_ids)
        self.assertTrue(torch.all(looked_up != 0))

        # Insert new IDs to trigger eviction (TTL=1 means old entries expire)
        jt2 = JaggedTensor(
            values=torch.tensor([30, 40], dtype=torch.int64, device="cuda"),
            lengths=torch.tensor([2], dtype=torch.int64, device="cuda"),
        )
        write_weights2 = torch.tensor([[77], [66]], dtype=torch.int64, device="cuda")
        m.remap({"test": jt2}, write_weights=write_weights2)

        # Evicted slots should have their runtime_meta zeroed
        # Check that at least some slots are zero (eviction happened)
        all_meta = none_throws(m._hash_zch_runtime_meta).data
        # After eviction, any evicted slot should be zeroed
        has_zeros = torch.any(all_meta == 0)
        self.assertTrue(has_zeros)


@unittest.skipIf(
    torch.cuda.device_count() < 1,
    "Not enough GPUs, this test requires at least one GPU",
)
class TestVBEWithManagedCollision(unittest.TestCase):
    """Tests for Variable Batch Embeddings (VBE) with ManagedCollisionCollection."""

    def setUp(self) -> None:
        """Set up common test fixtures for VBE tests."""
        self.hash_sizes_table = {"product_table": 5, "user_table": 8}
        self.total_ids = {"product_table": 10, "user_table": 20}

        # Create hash modules for collision management
        self.hash_modules = {
            "user_table": HashZchManagedCollisionModule(
                zch_size=self.hash_sizes_table["user_table"],
                device=torch.device("cuda"),
                input_hash_size=self.total_ids["user_table"],
                total_num_buckets=1,
            ),
            "product_table": HashZchManagedCollisionModule(
                zch_size=self.hash_sizes_table["product_table"],
                device=torch.device("cuda"),
                input_hash_size=self.total_ids["product_table"],
                total_num_buckets=1,
            ),
        }

        # Create embedding configs
        self.embedding_configs = [
            EmbeddingBagConfig(
                name="user_table",
                embedding_dim=3,
                num_embeddings=self.hash_sizes_table["user_table"],
                feature_names=["user"],
            ),
            EmbeddingBagConfig(
                name="product_table",
                embedding_dim=2,
                num_embeddings=self.hash_sizes_table["product_table"],
                feature_names=["product"],
            ),
        ]

        # Create ManagedCollisionCollection
        self.mcc = ManagedCollisionCollection(
            # pyrefly: ignore[bad-argument-type]
            managed_collision_modules=self.hash_modules,
            embedding_configs=self.embedding_configs,
        )

        # Create test KJT with VBE (deduped values with inverse_indices)
        # User values: [[5, 6, 7], [1, 2, 3]] - 2 unique pooled groups
        # Product values: [[0, 1]] - 1 unique pooled group
        self.kjt = KeyedJaggedTensor(
            keys=["user", "product"],
            values=torch.tensor([5, 6, 7, 1, 2, 3, 0, 1]),
            lengths=torch.tensor([3, 3, 2]),
            stride_per_key_per_rank=[[2], [1]],
            inverse_indices=(["user", "product"], torch.tensor([[0, 1, 0], [0, 0, 0]])),
            # pyrefly: ignore[bad-argument-type]
        ).to("cuda")

    def test_mcc_preserves_kjt_attributes(self) -> None:
        """Test that ManagedCollisionCollection preserves all KJT attributes with VBE."""
        # Add weights to test kjt
        kjt_with_weights = KeyedJaggedTensor(
            keys=self.kjt.keys(),
            values=self.kjt.values(),
            lengths=self.kjt.lengths(),
            weights=torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]),
            stride_per_key_per_rank=self.kjt.stride_per_key_per_rank(),
            inverse_indices=self.kjt.inverse_indices(),
            # pyrefly: ignore[bad-argument-type]
        ).to("cuda")

        # Pass through MCC
        output = self.mcc.forward(kjt_with_weights)

        # Verify ID remapping on values is correct for each table
        for i, table in enumerate(["user_table", "product_table"]):
            mapping = torch.ravel(
                # pyrefly: ignore[bad-argument-type]
                self.mcc._managed_collision_modules[table]._hash_zch_identities
            )
            original_inds = kjt_with_weights.values()[
                kjt_with_weights.offset_per_key()[
                    i
                ] : kjt_with_weights.offset_per_key()[i + 1]
            ]
            remapped_inds = output.values()[
                kjt_with_weights.offset_per_key()[
                    i
                ] : kjt_with_weights.offset_per_key()[i + 1]
            ]
            torch.testing.assert_close(
                original_inds,
                mapping[remapped_inds],
                rtol=0,
                atol=0,
                msg=f"ID remapping incorrect for {table}",
            )

        # Verify all other attributes (relevant to VBE) are preserved
        torch.testing.assert_close(
            kjt_with_weights.lengths(),
            output.lengths(),
            rtol=0,
            atol=0,
            msg="Lengths should be preserved",
        )
        torch.testing.assert_close(
            kjt_with_weights.weights(),
            output.weights(),
            rtol=0,
            atol=0,
            msg="Weights should be preserved",
        )
        self.assertEqual(
            kjt_with_weights.stride(), output.stride(), "Stride should be preserved"
        )
        self.assertEqual(
            kjt_with_weights.stride_per_key(),
            output.stride_per_key(),
            "stride_per_key should be preserved",
        )
        self.assertEqual(
            kjt_with_weights.stride_per_key_per_rank(),
            output.stride_per_key_per_rank(),
            "stride_per_key_per_rank should be preserved",
        )

        # Verify inverse_indices are preserved (VBE support)
        input_inverse_indices = kjt_with_weights.inverse_indices()
        output_inverse_indices = output.inverse_indices()

        self.assertEqual(
            input_inverse_indices[0],
            output_inverse_indices[0],
            "inverse_indices keys should be preserved",
        )
        torch.testing.assert_close(
            input_inverse_indices[1],
            output_inverse_indices[1],
            rtol=0,
            atol=0,
            msg="inverse_indices tensor should be preserved",
        )

    def test_mcebc_with_vbe(self) -> None:
        """Test that MCEBC correctly handles VBE  using inverse_indices."""
        # Set up MCEBC
        ebc = EmbeddingBagCollection(
            # pyrefly: ignore[bad-argument-type]
            device="cuda",
            tables=self.embedding_configs,
        )
        mcebc = ManagedCollisionEmbeddingBagCollection(
            embedding_bag_collection=ebc,
            managed_collision_collection=self.mcc,
        )

        # Run forward pass
        actual_output, _ = mcebc(self.kjt)

        # Manually compute results on hard-coded VBE example
        tables = {
            "user_table": ebc.embedding_bags["user_table"].weight,
            "product_table": ebc.embedding_bags["product_table"].weight,
        }

        pooled_embeddings = {
            "user_table": torch.zeros((2, 3)),
            "product_table": torch.zeros((1, 2)),
        }

        i_length = 0
        for i_table, table in enumerate(["user_table", "product_table"]):
            stride_per_key = self.kjt.stride_per_key()
            mcc_table = mcebc._managed_collision_collection._managed_collision_modules[
                table
            ]
            # pyrefly: ignore[bad-argument-type]
            remapped_indices = torch.ravel(mcc_table._hash_zch_identities)

            original_inds_per_key = self.kjt.values()[
                self.kjt.offset_per_key()[i_table] : self.kjt.offset_per_key()[
                    i_table + 1
                ]
            ]

            # Process each unique pooled group
            offset_per_key_per_pool = 0
            # pyrefly: ignore[bad-assignment]
            for i_pooled in range(stride_per_key[i_table]):
                length_of_pool = self.kjt.lengths()[i_length]

                pooled_original_indices = original_inds_per_key[
                    offset_per_key_per_pool : offset_per_key_per_pool + length_of_pool
                ]

                # Get the new indices from hash-map
                new_indices = torch.tensor(
                    [
                        torch.where(remapped_indices == idx)[0].item()
                        for idx in pooled_original_indices
                    ]
                )

                # Sum embeddings for the pooled group from new_indices
                pooled_embeddings[table][i_pooled] = (
                    # pyrefly: ignore[bad-index]
                    tables[table][new_indices, :]
                    # pyrefly: ignore[no-matching-overload]
                    .sum(axis=0).to("cpu")
                )

                i_length += 1
                offset_per_key_per_pool += length_of_pool

        # Use inverse_indices to expand pooled embeddings to final output
        inverse_keys, inverse_tensor = self.kjt.inverse_indices()

        user_inverse = inverse_tensor[inverse_keys.index("user")].to("cpu")
        expected_user = pooled_embeddings["user_table"][user_inverse]

        prod_inverse = inverse_tensor[inverse_keys.index("product")].to("cpu")
        expected_prod = pooled_embeddings["product_table"][prod_inverse]

        # Verify actual output matches expected output
        torch.testing.assert_close(
            expected_user, actual_output["user"].to("cpu"), rtol=0, atol=0
        )
        torch.testing.assert_close(
            expected_prod,
            actual_output["product"].to("cpu"),
            rtol=0,
            atol=0,
        )


class TestPersistHashZchBucket(unittest.TestCase):
    def test_persist_hash_zch_bucket_default(self) -> None:
        module = HashZchManagedCollisionModule(
            zch_size=20,
            device=torch.device("cpu"),
            total_num_buckets=2,
        )
        self.assertIn("_hash_zch_bucket", module.state_dict())

    def test_persist_hash_zch_bucket_false(self) -> None:
        module = HashZchManagedCollisionModule(
            zch_size=20,
            device=torch.device("cpu"),
            total_num_buckets=2,
            persist_hash_zch_bucket=False,
        )
        # Excluded from state_dict, but still a live (queryable) buffer.
        self.assertNotIn("_hash_zch_bucket", module.state_dict())
        self.assertEqual(int(module.get_buffer("_hash_zch_bucket")[0][0].item()), 2)

    def test_make_hash_zch_buckets_non_persistent_helper(self) -> None:
        parent = torch.nn.Module()
        parent.add_module(
            "child",
            HashZchManagedCollisionModule(
                zch_size=20,
                device=torch.device("cpu"),
                total_num_buckets=2,
            ),
        )
        self.assertIn("child._hash_zch_bucket", parent.state_dict())

        count = make_hash_zch_buckets_non_persistent(parent)
        self.assertGreaterEqual(count, 1)
        self.assertNotIn("child._hash_zch_bucket", parent.state_dict())


class TestFreshRegionSplit(unittest.TestCase):
    def _build(
        self,
        zch_size: int,
        total_num_buckets: int,
        percent_fresh_region: float,
        output_segments: Optional[list[int]] = None,
        disable_fallback: bool = True,
        opt_in_prob: int = -1,
        device: str = "cpu",
    ) -> HashZchManagedCollisionModule:
        return HashZchManagedCollisionModule(
            zch_size=zch_size,
            device=torch.device(device),
            total_num_buckets=total_num_buckets,
            percent_fresh_region=percent_fresh_region,
            output_segments=output_segments,
            disable_fallback=disable_fallback,
            opt_in_prob=opt_in_prob,
        )

    def test_no_fresh_region_by_default(self) -> None:
        m = self._build(1000, 2, 0)
        self.assertIsNone(m._main_size)
        self.assertIsNone(m._fresh_size)

    def test_scripted_fresh_scores_rebind_nonresizable_storage(self) -> None:
        # Like a deserialized buffer, frombuffer storage cannot grow in place.
        metadata = torch.frombuffer(bytearray(4), dtype=torch.int32).view(1, 1)[:0]
        identities = torch.tensor([[10], [11], [12], [-1]])
        scores = torch.jit.script(_fresh_region_scores)
        scores(identities, metadata, 2, 2, torch.tensor(100))
        self.assertEqual(metadata.tolist(), [[-1], [-1], [98], [-1]])

        metadata[2] = 99
        scores(identities, metadata, 2, 2, torch.tensor(110))
        self.assertEqual(metadata[2].item(), 99)

    @unittest.skipUnless(torch.cuda.is_available(), "Requires CUDA")
    def test_fresh_clock_uses_the_input_device(self) -> None:
        module = self._build(10, 1, 20.0, device="cuda")
        values = torch.tensor([2], device="cuda")
        minute = module._current_minute(values)
        self.assertEqual(minute.device, values.device)
        self.assertEqual(minute.dtype, torch.int64)
        self.assertEqual(minute.dim(), 0)

    def test_fresh_metadata_not_on_meta(self) -> None:
        for percent_fresh_region in (0, 20.0):
            m = self._build(1000, 2, percent_fresh_region, device="meta")
            self.assertEqual(m._hash_zch_fresh_metadata.device.type, "cpu")
            self.assertEqual(m._hash_zch_fresh_metadata.shape, (0, 1))
            m = m.rebuild_with_output_id_range((500, 1000))
            self.assertEqual(m._hash_zch_fresh_metadata.device.type, "cpu")

    def test_no_fresh_region_skips_validation(self) -> None:
        # percent=0 skips the split, so an otherwise-rejected config (non-uniform
        # buckets) still constructs — backward compatible for existing callers.
        m = self._build(100, 3, 0, output_segments=[0, 34, 67, 100])
        self.assertIsNone(m._main_size)
        self.assertIsNone(m._fresh_size)

    def test_region_sizes(self) -> None:
        m = self._build(1000, 2, 20.0)  # bucket_size 500, 20% fresh
        self.assertEqual(m._main_size, 400)
        self.assertEqual(m._fresh_size, 100)

    def test_split_floors_not_rounds(self) -> None:
        m = self._build(10, 1, 39.0)  # bucket_size 10 -> 3.9 -> 3
        self.assertEqual(m._main_size, 7)
        self.assertEqual(m._fresh_size, 3)

    def test_fractional_percent(self) -> None:
        m = self._build(1000, 2, 12.5)  # bucket_size 500 -> 62.5 -> 62
        self.assertEqual(m._main_size, 438)
        self.assertEqual(m._fresh_size, 62)

    def test_sharded_module_keeps_split(self) -> None:
        shard = self._build(1000, 2, 20.0).rebuild_with_output_id_range((500, 1000))
        self.assertEqual(shard._main_size, 400)
        self.assertEqual(shard._fresh_size, 100)

    def test_percent_out_of_range_raises(self) -> None:
        with self.assertRaises(AssertionError):
            self._build(1000, 2, -1.0)
        with self.assertRaises(AssertionError):
            self._build(1000, 2, 100.0)

    def test_percent_too_small_raises(self) -> None:
        # 10% of a 4-slot bucket floors to 0 fresh slots.
        with self.assertRaises(AssertionError):
            self._build(4, 1, 10.0)

    def test_non_uniform_buckets_raises(self) -> None:
        with self.assertRaises(AssertionError):
            self._build(100, 3, 20.0, output_segments=[0, 34, 67, 100])

    def test_requires_disable_fallback(self) -> None:
        with self.assertRaises(AssertionError):
            self._build(1000, 2, 20.0, disable_fallback=False)

    def test_rejects_opt_in(self) -> None:
        with self.assertRaises(AssertionError):
            self._build(1000, 2, 20.0, opt_in_prob=0)

    def test_region_window_main(self) -> None:
        # Main: modulo -> main_size (400); base unchanged.
        m = self._build(1000, 2, 20.0)
        local_sizes, offsets = torch.tensor([500, 500]), torch.tensor([0, 500])
        region_sizes, region_offsets = m._region_window(
            local_sizes, offsets, is_fresh=False
        )
        self.assertTrue(torch.equal(region_sizes, torch.tensor([400, 400])))
        self.assertTrue(torch.equal(region_offsets, torch.tensor([0, 500])))

    def test_region_window_fresh(self) -> None:
        # Fresh: modulo -> fresh_size (100); base += main_size (400).
        m = self._build(1000, 2, 20.0)
        local_sizes, offsets = torch.tensor([500, 500]), torch.tensor([0, 500])
        region_sizes, region_offsets = m._region_window(
            local_sizes, offsets, is_fresh=True
        )
        self.assertTrue(torch.equal(region_sizes, torch.tensor([100, 100])))
        self.assertTrue(torch.equal(region_offsets, torch.tensor([400, 900])))

    def test_region_window_asserts_without_region(self) -> None:
        # Precondition: caller must gate on a configured region; without one the
        # helper asserts rather than silently no-op'ing.
        m = self._build(1000, 2, 0)  # no split configured
        local_sizes, offsets = torch.tensor([500, 500]), torch.tensor([0, 500])
        with self.assertRaises(AssertionError):
            m._region_window(local_sizes, offsets, is_fresh=False)

    @unittest.skipIf(
        torch.cuda.device_count() < 1,
        "This test requires at least one GPU",
    )
    def test_remap_insert_targets_main_region(self) -> None:
        # End-to-end insert through remap (input_mapper -> _region_window -> kernel):
        # every assigned slot must land in the Main region's within-bucket window.
        zch_size, total_num_buckets, percent = 100, 2, 20.0
        bucket_size = zch_size // total_num_buckets  # 50
        main_size = 40  # bucket_size * (1 - percent/100)
        # ids alternate buckets (x % num_buckets), so 8 ids -> 4 per bucket,
        # comfortably under the Main capacity (40/bucket) -> no misses.
        num_ids = 8
        m = self._build(
            zch_size,
            total_num_buckets,
            percent,
            device="cuda",
        )
        values = torch.arange(0, num_ids, dtype=torch.int64, device="cuda")
        feature = JaggedTensor(values=values, lengths=torch.ones_like(values))
        out = m({"f": feature})["f"].values()
        self.assertEqual(out.numel(), num_ids)
        torch.testing.assert_close(out // bucket_size, values % total_num_buckets)
        self.assertTrue(bool(torch.all(out % bucket_size < main_size)), f"{out=}")

    @unittest.skipIf(
        torch.cuda.device_count() < 1,
        "This test requires at least one GPU",
    )
    def test_full_main_region_does_not_spill_into_fresh(self) -> None:
        # Ten distinct IDs per bucket fill every available slot. Placement order
        # can vary, but a split must leave the last two slots of each bucket free.
        values = torch.arange(20, dtype=torch.int64, device="cuda")
        feature = JaggedTensor(values=values, lengths=torch.ones_like(values))
        unsplit = self._build(20, 2, 0.0, device="cuda")
        full = unsplit({"f": feature})["f"].values()
        self.assertCountEqual(full.tolist(), range(20))

        split = self._build(20, 2, 20.0, device="cuda")
        result = split({"f": feature})["f"]
        out = result.values()
        self.assertCountEqual(out.tolist(), [*range(8), *range(10, 18)])
        self.assertEqual(result.lengths().sum().item(), 16)
        self.assertTrue(
            bool(torch.all(split._hash_zch_identities.view(2, 10)[:, 8:] == -1)),
            f"{out=}",
        )

    def test_fresh_wins_read_export_preserves_probe_inputs(self) -> None:
        class Probe(torch.nn.Module):
            def __init__(self, module: HashZchManagedCollisionModule) -> None:
                super().__init__()
                self.module = module

            def forward(
                self, values: torch.Tensor, sizes: torch.Tensor, offsets: torch.Tensor
            ) -> torch.Tensor:
                return self.module._fresh_wins_read(values, sizes, offsets)

        # Use one slot per region so ID and slot numbers differ without relying
        # on a particular hash. Both probes must consume IDs, not prior slots.
        m = self._build(8, 4, 50.0)
        m._hash_zch_identities.copy_(
            torch.tensor([[0], [0], [1], [-1], [-1], [2], [-1], [-1]])
        )
        m.reset_inference_mode()
        probe = Probe(m)
        values = torch.tensor([2, 3, 1, 0, 2])
        inputs = (values, torch.full_like(values, 2), values * 2)
        expected = torch.tensor([5, -1, 2, 1, 5])
        traced = torch.fx.symbolic_trace(probe)
        exported = torch.export.export(probe, inputs, strict=True).module()
        for graph in (traced, exported):
            torch.testing.assert_close(graph(*inputs), expected)
            misses = torch.full_like(values, 3)
            torch.testing.assert_close(
                graph(misses, inputs[1], misses * 2), torch.full_like(values, -1)
            )

    def test_fresh_wins_read_prefers_fresh_over_main(self) -> None:
        # One Main and one Fresh slot per bucket: both, Main only, Fresh only,
        # neither. Seed the table because the public CPU kernel is read-only.
        m = self._build(8, 4, 50.0)
        identities = torch.tensor([[0], [0], [1], [-1], [-1], [2], [-1], [-1]])
        m._hash_zch_identities.copy_(identities)
        values = torch.tensor([2, 3, 1, 0, 2])
        feature = JaggedTensor(values=values, lengths=torch.ones_like(values))
        suffix = m.remap({"f_readonly": feature})["f_readonly"]
        m.reset_inference_mode()
        scripted = torch.jit.script(m)
        for result in (suffix, m({"f": feature})["f"], scripted({"f": feature})["f"]):
            self.assertEqual(result.values().tolist(), [5, 2, 1, 5])
            self.assertEqual(result.lengths().tolist(), [1, 0, 1, 1, 1])
        torch.testing.assert_close(m._hash_zch_identities, identities)

    def _assert_remap_dispatch(
        self, feature_name: str, expect_fresh_wins: bool
    ) -> None:
        # Read-only region enabled requests routes remap() to _fresh_wins_read;
        # any other feature uses the insert kernel. Both are
        # mocked so the test asserts which branch ran, not its result.
        m = self._build(20, 2, 20.0)
        values = torch.tensor([1, 2], dtype=torch.int64)
        lengths = torch.tensor([1, 1], dtype=torch.int64)
        remapped = torch.tensor([0, 1], dtype=torch.int64)
        with patch.object(m, "_fresh_wins_read", return_value=remapped) as fresh_wins:
            with patch.object(
                m, "_zero_collision_hash", return_value=(remapped, None)
            ) as kernel:
                m.remap({feature_name: JaggedTensor(values=values, lengths=lengths)})
        if expect_fresh_wins:
            fresh_wins.assert_called_once()
            kernel.assert_not_called()
        else:
            fresh_wins.assert_not_called()
            kernel.assert_called_once()

    def test_remap_read_dispatches_to_fresh_wins(self) -> None:
        self._assert_remap_dispatch("f_readonly", expect_fresh_wins=True)

    def test_remap_write_does_not_use_fresh_wins(self) -> None:
        self._assert_remap_dispatch("f", expect_fresh_wins=False)

    def _write_fresh_region(
        self, m: HashZchManagedCollisionModule, values: torch.Tensor
    ) -> None:
        # Inserts only target Main, so write Fresh by running the kernel on each
        # bucket's Fresh window, as streaming writers do.
        mapped, local_sizes, offsets = m.input_mapper(values=values, output_offset=None)
        fresh_sizes, fresh_offsets = m._region_window(
            local_sizes, offsets, is_fresh=True
        )
        m._zero_collision_hash(
            input=mapped,
            identities=m._hash_zch_identities,
            max_probe=m._max_probe,
            circular_probe=True,
            exp_hours=-1,
            readonly=False,
            local_sizes=fresh_sizes,
            offsets=fresh_offsets,
            metadata=None,
            output_on_uvm=False,
            disable_fallback=True,
            _modulo_identity_DPRECATED=False,
            input_metadata=None,
            eviction_threshold=-1,
            eviction_policy=0,
            opt_in_prob=-1,
            num_reserved_slots=m.get_reserved_slots_per_bucket(),
            opt_in_rands=None,
            runtime_meta=None,
        )

    def _assert_readonly_region(
        self,
        values: torch.Tensor,
        write_main: bool,
        write_fresh: bool,
        expect_fresh: bool,
    ) -> None:
        # E2E via the real kernel: populate the region(s), then assert each id
        # resolves into its expected window (Fresh slots >= main_size, else Main).
        zch_size, total_num_buckets, percent = 100, 2, 20.0
        bucket_size = zch_size // total_num_buckets
        main_size = 40
        m = self._build(zch_size, total_num_buckets, percent, device="cuda")
        feature = JaggedTensor(values=values, lengths=torch.ones_like(values))
        if write_fresh:
            self._write_fresh_region(m, values)
        if write_main:
            # A publish-time lookup/insert must own a Main slot even if the ID
            # already exists in Fresh. Only readers prefer the streaming copy.
            main = m.remap({"f": feature})["f"].values()
            self.assertEqual(main.numel(), values.numel())
            self.assertTrue(bool(torch.all(main % bucket_size < main_size)))
        out = m.remap({"f_readonly": feature})["f_readonly"].values()
        self.assertEqual(int(out.numel()), int(values.numel()), f"{out=}")
        slot_in_bucket = out % bucket_size
        if expect_fresh:
            self.assertTrue(
                bool(torch.all(slot_in_bucket >= main_size)),
                f"expected Fresh slots: {out=}",
            )
        else:
            self.assertTrue(
                bool(torch.all(slot_in_bucket < main_size)),
                f"expected Main slots: {out=}",
            )

    @unittest.skipIf(
        torch.cuda.device_count() < 1,
        "This test requires at least one GPU",
    )
    def test_fresh_wins_read_returns_fresh_slot(self) -> None:
        # An id written to BOTH regions resolves to its Fresh slot.
        self._assert_readonly_region(
            torch.tensor([0, 1], dtype=torch.int64, device="cuda"),
            write_main=True,
            write_fresh=True,
            expect_fresh=True,
        )

    @unittest.skipIf(
        torch.cuda.device_count() < 1,
        "This test requires at least one GPU",
    )
    def test_fresh_wins_read_falls_back_to_main_on_fresh_miss(self) -> None:
        # With Fresh empty the result must match a Main-only read.
        self._assert_readonly_region(
            torch.tensor([0, 1], dtype=torch.int64, device="cuda"),
            write_main=True,
            write_fresh=False,
            expect_fresh=False,
        )
