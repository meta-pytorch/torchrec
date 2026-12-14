#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


import itertools
import unittest
from typing import Any, cast, Dict, List
from unittest.mock import MagicMock, patch

import torch
import torchrec.distributed.quant_embedding_kernel as qek
from torch.distributed._shard.metadata import ShardMetadata
from torch.distributed._shard.sharded_tensor.metadata import ShardedTensorMetadata
from torchrec.distributed.embedding_types import (
    EmbeddingComputeKernel,
    GroupedEmbeddingConfig,
    ShardedEmbeddingTable,
)
from torchrec.distributed.fused_params import (
    FUSED_PARAM_ENABLE_FS_2D_ASYNC_ALLGATHER,
    fused_param_enable_fs_2d_async_allgather,
    FUSED_PARAM_IS_DEVICE_RO,
    FUSED_PARAM_NOBAG_MAX_BAG_LEN,
    fused_param_nobag_max_bag_len,
    FUSED_PARAM_USE_CPU_KJT_FOR_FX_TRACING,
    is_fused_param_device_ro,
    is_fused_param_use_cpu_kjt_for_fx_tracing,
    tbe_fused_params,
)
from torchrec.modules.embedding_configs import DataType, PoolingType
from torchrec.sparse.jagged_tensor import KeyedJaggedTensor

try:
    from fbgemm_gpu.tbe.cache.kv_zch_gpu_bucket_wise_embedding import (
        KVZCHGPUBucketWiseEmbeddingInference,
    )

    HAS_KV_ZCH_GPU_BUCKET_WISE = True
except ImportError:
    # Released fbgemm_gpu builds may predate this TBE.
    HAS_KV_ZCH_GPU_BUCKET_WISE = False


class QuantizeWeightTest(unittest.TestCase):
    def test_unsupported_dtype_error_names_the_dtype(self) -> None:
        state_dict = {"weight": torch.zeros(4, 8, dtype=torch.bfloat16)}

        with self.assertRaisesRegex(Exception, r"Unsupported dtype: torch\.bfloat16"):
            qek._quantize_weight(state_dict, DataType.INT8)


class _CpuKJTUnwrapModule(torch.nn.Module):
    def __init__(self, *, use_fx_helper: bool) -> None:
        super().__init__()
        self._use_fx_helper = use_fx_helper

    def forward(
        self, features: KeyedJaggedTensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        if self._use_fx_helper:
            return qek._unwrap_kjt_for_cpu_fx(features, weighted=False)
        return qek._unwrap_kjt_for_cpu(features, weighted=False)


class QuantEmbeddingKernelFxTest(unittest.TestCase):
    def test_cpu_kjt_fx_helper_is_opt_in(self) -> None:
        default_graph = torch.fx.symbolic_trace(
            _CpuKJTUnwrapModule(use_fx_helper=False)
        )
        default_call_targets = [
            node.target
            for node in default_graph.graph.nodes
            if node.op == "call_function"
        ]
        self.assertNotIn(qek._unwrap_kjt_for_cpu, default_call_targets)
        self.assertNotIn(qek._unwrap_kjt_for_cpu_fx, default_call_targets)

        graph_module = torch.fx.symbolic_trace(_CpuKJTUnwrapModule(use_fx_helper=True))

        cpu_unwrap_nodes = [
            node
            for node in graph_module.graph.nodes
            if node.op == "call_function" and node.target is qek._unwrap_kjt_for_cpu_fx
        ]
        self.assertEqual(len(cpu_unwrap_nodes), 1)

        fake_mode = torch._subclasses.FakeTensorMode(allow_non_fake_inputs=True)
        fake_values = fake_mode.from_tensor(torch.tensor([1, 2], dtype=torch.int64))
        fake_offsets = fake_mode.from_tensor(torch.tensor([0, 2], dtype=torch.int32))
        features = KeyedJaggedTensor(
            keys=["feature"],
            values=fake_values,
            offsets=fake_offsets,
        )

        values, offsets, weights = graph_module(features)

        self.assertIsInstance(values, torch._subclasses.FakeTensor)
        self.assertIsInstance(offsets, torch._subclasses.FakeTensor)
        self.assertEqual(values.dtype, torch.int64)
        self.assertEqual(offsets.dtype, torch.int64)
        self.assertIsNone(weights)

    def test_cpu_kjt_fx_fused_param_is_internal_to_torchrec(self) -> None:
        fused_params: Dict[str, Any] = {
            FUSED_PARAM_USE_CPU_KJT_FOR_FX_TRACING: True,
            "output_dtype": object(),
        }

        self.assertTrue(is_fused_param_use_cpu_kjt_for_fx_tracing(fused_params))
        self.assertFalse(is_fused_param_use_cpu_kjt_for_fx_tracing({}))
        filtered_params = tbe_fused_params(fused_params)
        self.assertIsNotNone(filtered_params)
        self.assertNotIn(FUSED_PARAM_USE_CPU_KJT_FOR_FX_TRACING, filtered_params)
        self.assertIn("output_dtype", filtered_params)


class QuantBatchedEmbeddingBagDeviceRoTest(unittest.TestCase):
    def _make_bag(
        self,
        *,
        is_device_ro: bool,
        lengths_to_tbe: bool = False,
        runtime_device: str = "cuda",
        use_cpu_kjt_for_fx_tracing: bool = False,
    ) -> qek.QuantBatchedEmbeddingBag:
        bag = qek.QuantBatchedEmbeddingBag.__new__(qek.QuantBatchedEmbeddingBag)
        bag._runtime_device = torch.device(runtime_device)
        bag.lengths_to_tbe = lengths_to_tbe
        bag._is_device_ro = is_device_ro
        bag._use_cpu_kjt_for_fx_tracing = use_cpu_kjt_for_fx_tracing
        bag._config = MagicMock(is_weighted=False)
        bag._is_virtual_table = False
        bag._is_kv_zch_gpu_bucket_wise = False
        return bag

    def test_cpu_forward_uses_unwrapped_helper_by_default(self) -> None:
        bag = self._make_bag(is_device_ro=False, runtime_device="cpu")
        output = torch.tensor([1.0])
        indices = torch.tensor([1])
        offsets = torch.tensor([0, 1])
        bag._emb_module_forward = MagicMock(return_value=output)
        features = cast(KeyedJaggedTensor, object())

        with patch.object(
            qek, "_unwrap_kjt_for_cpu", return_value=(indices, offsets, None)
        ) as mock_unwrapped, patch.object(
            qek, "_unwrap_kjt_for_cpu_fx", return_value=(indices, offsets, None)
        ) as mock_fx_wrapped:
            result = bag.forward(features)

        self.assertIs(result, output)
        mock_unwrapped.assert_called_once_with(features, False)
        mock_fx_wrapped.assert_not_called()

    def test_cpu_forward_uses_fx_helper_when_enabled(self) -> None:
        bag = self._make_bag(
            is_device_ro=False,
            runtime_device="cpu",
            use_cpu_kjt_for_fx_tracing=True,
        )
        output = torch.tensor([1.0])
        indices = torch.tensor([1])
        offsets = torch.tensor([0, 1])
        bag._emb_module_forward = MagicMock(return_value=output)
        features = cast(KeyedJaggedTensor, object())

        with patch.object(
            qek, "_unwrap_kjt_for_cpu", return_value=(indices, offsets, None)
        ) as mock_unwrapped, patch.object(
            qek, "_unwrap_kjt_for_cpu_fx", return_value=(indices, offsets, None)
        ) as mock_fx_wrapped:
            result = bag.forward(features)

        self.assertIs(result, output)
        mock_fx_wrapped.assert_called_once_with(features, False)
        mock_unwrapped.assert_not_called()

    def test_cpu_device_ro_forward_preserves_ro_fx_boundary(self) -> None:
        features = KeyedJaggedTensor(
            keys=["feature"],
            values=torch.tensor([1, 2], dtype=torch.int64),
            offsets=torch.tensor([0, 2], dtype=torch.int32),
        )
        for use_fx_helper in (False, True):
            with self.subTest(use_fx_helper=use_fx_helper):
                bag = self._make_bag(
                    is_device_ro=True,
                    runtime_device="cpu",
                    use_cpu_kjt_for_fx_tracing=use_fx_helper,
                )
                bag._emb_module_forward = (
                    lambda indices, lengths_or_offsets, weights: indices
                )
                graph_module = torch.fx.symbolic_trace(
                    lambda inputs: bag.forward(inputs)  # noqa: B023
                )
                call_targets = {
                    node.target
                    for node in graph_module.graph.nodes
                    if node.op == "call_function"
                }

                self.assertIn(qek._unwrap_ro_kjt_for_cpu, call_targets)
                self.assertNotIn(qek._unwrap_kjt_for_cpu_fx, call_targets)
                self.assertTrue(torch.equal(graph_module(features), features.values()))

    def test_forward_uses_ro_unwrap_for_cuda_devicero(self) -> None:
        bag = self._make_bag(is_device_ro=True)
        output = torch.tensor([3.0])
        indices = torch.tensor([1])
        offsets = torch.tensor([0, 1])
        emb_forward = MagicMock(return_value=output)
        bag._emb_module_forward = emb_forward
        features = cast(KeyedJaggedTensor, object())

        with patch.object(
            qek, "_unwrap_ro_kjt", return_value=(indices, offsets, None)
        ) as mock_ro_unwrap, patch.object(
            qek, "_unwrap_kjt", return_value=(indices, offsets, None)
        ) as mock_regular_unwrap:
            result = bag.forward(features)

        self.assertIs(result, output)
        mock_ro_unwrap.assert_called_once_with(features)
        mock_regular_unwrap.assert_not_called()
        emb_forward.assert_called_once_with(indices, offsets, None)

    def test_forward_uses_regular_unwrap_for_cuda_non_devicero(self) -> None:
        bag = self._make_bag(is_device_ro=False)
        output = torch.tensor([5.0])
        indices = torch.tensor([2])
        offsets = torch.tensor([0, 1])
        emb_forward = MagicMock(return_value=output)
        bag._emb_module_forward = emb_forward
        features = cast(KeyedJaggedTensor, object())

        with patch.object(
            qek, "_unwrap_ro_kjt", return_value=(indices, offsets, None)
        ) as mock_ro_unwrap, patch.object(
            qek, "_unwrap_kjt", return_value=(indices, offsets, None)
        ) as mock_regular_unwrap:
            result = bag.forward(features)

        self.assertIs(result, output)
        mock_regular_unwrap.assert_called_once_with(features)
        mock_ro_unwrap.assert_not_called()
        emb_forward.assert_called_once_with(indices, offsets, None)

    def test_lengths_to_tbe_uses_lengths_unwrap_for_devicero(self) -> None:
        bag = self._make_bag(is_device_ro=True, lengths_to_tbe=True)
        output = torch.tensor([7.0])
        indices = torch.tensor([4])
        lengths = torch.tensor([1])
        emb_forward = MagicMock(return_value=output)
        bag._emb_module_forward = emb_forward
        features = cast(KeyedJaggedTensor, object())

        with patch.object(
            qek, "_unwrap_kjt_lengths", return_value=(indices, lengths, None)
        ) as mock_lengths_unwrap, patch.object(
            qek, "_unwrap_ro_kjt", return_value=(indices, lengths, None)
        ) as mock_ro_unwrap:
            result = bag.forward(features)

        self.assertIs(result, output)
        mock_lengths_unwrap.assert_called_once_with(features)
        mock_ro_unwrap.assert_not_called()
        emb_forward.assert_called_once_with(indices, lengths, None)

    def test_device_ro_fused_param_is_internal_to_torchrec(self) -> None:
        fused_params: Dict[str, Any] = {
            FUSED_PARAM_IS_DEVICE_RO: True,
            "output_dtype": object(),
        }

        self.assertTrue(is_fused_param_device_ro(fused_params))
        self.assertFalse(is_fused_param_device_ro({}))
        filtered_params = tbe_fused_params(fused_params)
        self.assertIsNotNone(filtered_params)
        self.assertNotIn(FUSED_PARAM_IS_DEVICE_RO, filtered_params)
        self.assertIn("output_dtype", filtered_params)

    def test_fs_2d_async_allgather_fused_param_is_internal_to_torchrec(self) -> None:
        fused_params: Dict[str, Any] = {
            FUSED_PARAM_ENABLE_FS_2D_ASYNC_ALLGATHER: True,
            "output_dtype": object(),
        }

        self.assertFalse(fused_param_enable_fs_2d_async_allgather(None))
        self.assertFalse(fused_param_enable_fs_2d_async_allgather({}))
        self.assertFalse(
            fused_param_enable_fs_2d_async_allgather(
                {FUSED_PARAM_ENABLE_FS_2D_ASYNC_ALLGATHER: False}
            )
        )
        self.assertFalse(
            fused_param_enable_fs_2d_async_allgather(
                {FUSED_PARAM_ENABLE_FS_2D_ASYNC_ALLGATHER: "shared_arch"}
            )
        )
        self.assertFalse(
            fused_param_enable_fs_2d_async_allgather(
                {FUSED_PARAM_ENABLE_FS_2D_ASYNC_ALLGATHER: 1}
            )
        )
        self.assertTrue(fused_param_enable_fs_2d_async_allgather(fused_params))
        filtered_params = tbe_fused_params(fused_params)
        self.assertIsNotNone(filtered_params)
        self.assertNotIn(FUSED_PARAM_ENABLE_FS_2D_ASYNC_ALLGATHER, filtered_params)
        self.assertIn("output_dtype", filtered_params)


class KVZCHVirtualTableUnwrapTest(unittest.TestCase):
    """KV-ZCH virtual table ids span int64 and must reach the KV TBE unchanged."""

    def _kjt(self) -> KeyedJaggedTensor:
        return KeyedJaggedTensor(
            keys=["cu"],
            values=torch.tensor([5, 2**33 + 7, 562949951477760 + 3], dtype=torch.int64),
            lengths=torch.tensor([1, 2], dtype=torch.int64),
        )

    def test_only_the_kv_unwrap_keeps_int64_ids(self) -> None:
        kjt = self._kjt()
        indices, offsets, _ = qek._unwrap_kv_kjt(kjt)
        self.assertEqual(indices.dtype, torch.int64)
        self.assertEqual(offsets.dtype, torch.int64)
        self.assertTrue(torch.equal(indices, kjt.values()))
        indices, offsets, _ = qek._unwrap_kjt(kjt)
        self.assertEqual(indices.dtype, torch.int32)
        self.assertEqual(offsets.dtype, torch.int32)

    def test_cuda_sequence_forward_passes_virtual_table_ids_unchanged(self) -> None:
        emb = qek.QuantBatchedEmbedding.__new__(qek.QuantBatchedEmbedding)
        emb._runtime_device = torch.device("cuda")
        emb._is_virtual_table = True
        emb._is_kv_zch_gpu_bucket_wise = True
        emb._emb_module_registered = True
        tbe = MagicMock(return_value=torch.tensor([1.0]))
        emb._emb_module = tbe
        kjt = self._kjt()

        emb.forward(kjt)

        sent = tbe.call_args.kwargs["indices"]
        self.assertEqual(sent.dtype, torch.int64)
        self.assertTrue(torch.equal(sent, kjt.values()))

    def test_undeclared_cuda_virtual_table_keeps_trunk_unwrap(self) -> None:
        emb = qek.QuantBatchedEmbedding.__new__(qek.QuantBatchedEmbedding)
        emb._runtime_device = torch.device("cuda")
        emb._is_virtual_table = True
        emb._is_kv_zch_gpu_bucket_wise = False
        emb._emb_module_registered = True
        tbe = MagicMock(return_value=torch.tensor([1.0]))
        emb._emb_module = tbe
        emb.forward(self._kjt())
        self.assertEqual(tbe.call_args.kwargs["indices"].dtype, torch.int32)

    def test_declared_cpu_virtual_table_uses_the_kv_unwrap(self) -> None:
        emb = qek.QuantBatchedEmbedding.__new__(qek.QuantBatchedEmbedding)
        emb._runtime_device = torch.device("cpu")
        emb._is_virtual_table = True
        emb._is_kv_zch_gpu_bucket_wise = True
        emb._emb_module_registered = True
        tbe = MagicMock(return_value=torch.tensor([1.0]))
        emb._emb_module = tbe
        kjt = self._kjt()
        emb.forward(kjt)
        self.assertTrue(torch.equal(tbe.call_args.kwargs["indices"], kjt.values()))

    @unittest.skipIf(
        not HAS_KV_ZCH_GPU_BUCKET_WISE,
        "fbgemm_gpu has no KVZCHGPUBucketWiseEmbeddingInference",
    )
    def test_tbe_class_selection_uses_the_table_declaration(self) -> None:
        def config(declared: bool, virtual: bool = True) -> GroupedEmbeddingConfig:
            shard = ShardMetadata(
                shard_offsets=[0, 0], shard_sizes=[16, 8], placement="rank:0/cpu"
            )
            table = ShardedEmbeddingTable(
                num_embeddings=16,
                embedding_dim=8,
                name="cu",
                feature_names=["cu"],
                data_type=DataType.INT8,
                pooling=PoolingType.NONE,
                compute_kernel=EmbeddingComputeKernel.QUANT,
                local_rows=16,
                local_cols=8,
                local_metadata=shard,
                global_metadata=ShardedTensorMetadata([shard], torch.Size([16, 8])),
                use_virtual_table=virtual,
                kv_zch_gpu_bucket_wise=declared,
            )
            return GroupedEmbeddingConfig(
                data_type=DataType.INT8,
                pooling=PoolingType.NONE,
                is_weighted=False,
                has_feature_processor=False,
                compute_kernel=EmbeddingComputeKernel.QUANT,
                embedding_tables=[table],
            )

        with patch.dict(
            vars(torch.classes.fbgemm),
            {"DramKVEmbeddingInferenceWrapper": MagicMock()},
        ):
            ordinary = qek.QuantBatchedEmbedding(
                config(False), device=torch.device("cpu"), shard_index=0
            )
            declared = qek.QuantBatchedEmbedding(
                config(True), device=torch.device("cpu"), shard_index=0
            )
        self.assertIs(type(ordinary.emb_module), qek.KVEmbeddingInference)
        self.assertIs(type(declared.emb_module), KVZCHGPUBucketWiseEmbeddingInference)
        with self.assertRaisesRegex(
            ValueError, "must be declared on every virtual table"
        ):
            qek.QuantBatchedEmbedding(
                config(True, virtual=False), device=torch.device("cpu"), shard_index=0
            )


class NobagBagSplitTest(unittest.TestCase):
    def _offsets(self, lengths: List[int]) -> torch.Tensor:
        return torch.tensor(
            [0] + list(itertools.accumulate(lengths)), dtype=torch.int32
        )

    def _bags(self, indices: torch.Tensor, offsets: torch.Tensor) -> List[torch.Tensor]:
        return [
            indices[int(offsets[i]) : int(offsets[i + 1])]
            for i in range(offsets.numel() - 1)
        ]

    def test_cap_is_off_unless_fused_params_set_it(self) -> None:
        self.assertEqual(0, fused_param_nobag_max_bag_len(None))
        self.assertEqual(0, fused_param_nobag_max_bag_len({}))
        self.assertEqual(0, fused_param_nobag_max_bag_len({"output_dtype": object()}))
        self.assertEqual(
            0, fused_param_nobag_max_bag_len({FUSED_PARAM_NOBAG_MAX_BAG_LEN: 0})
        )
        self.assertEqual(
            128, fused_param_nobag_max_bag_len({FUSED_PARAM_NOBAG_MAX_BAG_LEN: 128})
        )

    def test_cap_fused_param_is_internal_to_torchrec(self) -> None:
        fused_params: Dict[str, Any] = {
            FUSED_PARAM_NOBAG_MAX_BAG_LEN: 128,
            "output_dtype": object(),
        }

        filtered_params = tbe_fused_params(fused_params)

        self.assertIsNotNone(filtered_params)
        self.assertNotIn(FUSED_PARAM_NOBAG_MAX_BAG_LEN, filtered_params)
        self.assertIn("output_dtype", filtered_params)
        # The caller's dict is not changed, so the cap still reaches the kernel.
        self.assertIn(FUSED_PARAM_NOBAG_MAX_BAG_LEN, fused_params)

    def test_cpu_runtime_keeps_the_cap_off(self) -> None:
        shard = ShardMetadata(
            shard_offsets=[0, 0], shard_sizes=[16, 8], placement="rank:0/cpu"
        )
        table = ShardedEmbeddingTable(
            num_embeddings=16,
            embedding_dim=8,
            name="cu",
            feature_names=["cu"],
            data_type=DataType.INT8,
            pooling=PoolingType.NONE,
            compute_kernel=EmbeddingComputeKernel.QUANT,
            local_rows=16,
            local_cols=8,
            local_metadata=shard,
            global_metadata=ShardedTensorMetadata([shard], torch.Size([16, 8])),
        )
        config = GroupedEmbeddingConfig(
            data_type=DataType.INT8,
            pooling=PoolingType.NONE,
            is_weighted=False,
            has_feature_processor=False,
            compute_kernel=EmbeddingComputeKernel.QUANT,
            embedding_tables=[table],
        )

        module = qek.QuantBatchedEmbedding(
            config,
            fused_params={FUSED_PARAM_NOBAG_MAX_BAG_LEN: 128},
            device=torch.device("cpu"),
            shard_index=0,
        )

        self.assertEqual(0, module._nobag_max_bag_len)

    def test_offsets_are_unchanged_when_there_are_enough_bags(self) -> None:
        # 2 features x 4 bags and 8 indices: ceil(8 / 4) = 2 <= 4 bags per feature.
        offsets = self._offsets([1] * 8)
        indices = torch.arange(8, dtype=torch.int32)

        result = qek._split_long_nobag_bags(indices, offsets, 2, 4)

        self.assertIs(offsets, result)

    def test_malformed_offsets_are_left_alone(self) -> None:
        # 3 bags cannot be shared by 2 features, and 0 features has no bags.
        offsets = self._offsets([300, 0, 5])
        indices = torch.arange(305, dtype=torch.int32)

        self.assertIs(offsets, qek._split_long_nobag_bags(indices, offsets, 2, 128))
        self.assertIs(offsets, qek._split_long_nobag_bags(indices, offsets, 0, 128))

    def test_split_keeps_feature_ranges_dtype_and_row_order(self) -> None:
        # 3 features x 2 bags: one long bag, one empty feature, one short feature.
        offsets = self._offsets([300, 0, 0, 0, 1, 1])
        indices = torch.arange(302, dtype=torch.int32)

        result = qek._split_long_nobag_bags(indices, offsets, 3, 128)

        # ceil(302 / 128) = 3 bags per feature, 9 bags in total.
        self.assertEqual(10, result.numel())
        self.assertEqual(torch.int32, result.dtype)
        self.assertEqual([0, 300, 300, 302], result[::3].tolist())
        self.assertEqual(offsets[::2].tolist(), result[::3].tolist())
        bag_lengths = (result[1:] - result[:-1]).tolist()
        self.assertTrue(all(0 <= length <= 128 for length in bag_lengths))
        self.assertTrue(torch.equal(indices, torch.cat(self._bags(indices, result))))

    def test_unwrap_kjt_splits_only_with_a_positive_cap(self) -> None:
        kjt = KeyedJaggedTensor.from_lengths_sync(
            keys=["f0", "f1"],
            values=torch.arange(300),
            lengths=torch.tensor([300, 0, 0, 0]),
        )

        indices, offsets, _ = qek._unwrap_kjt(kjt)
        _, zero_cap_offsets, _ = qek._unwrap_kjt(kjt, 0)
        capped_indices, capped_offsets, _ = qek._unwrap_kjt(kjt, 128)

        self.assertEqual([0, 300, 300, 300, 300], offsets.tolist())
        self.assertEqual(offsets.tolist(), zero_cap_offsets.tolist())
        self.assertTrue(torch.equal(indices, capped_indices))
        self.assertEqual(torch.int32, capped_offsets.dtype)
        # ceil(300 / 128) = 3 bags per feature.
        self.assertEqual(7, capped_offsets.numel())
        self.assertEqual([0, 300, 300], capped_offsets[::3].tolist())
