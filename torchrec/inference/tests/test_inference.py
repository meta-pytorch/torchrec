#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

# @nolint

import unittest
from argparse import Namespace
from typing import Any, cast, Dict, List

import torch
from fbgemm_gpu.split_embedding_configs import SparseType
from torchrec import PoolingType
from torchrec.datasets.criteo import DEFAULT_CAT_NAMES, DEFAULT_INT_NAMES
from torchrec.datasets.utils import Batch
from torchrec.distributed.fused_params import (
    FUSED_PARAM_LENGTHS_TO_OFFSETS_LOOKUP,
    FUSED_PARAM_REGISTER_TBE_BOOL,
)
from torchrec.distributed.global_settings import set_propogate_device
from torchrec.distributed.planner.partitioners import MemoryBalancedPartitioner
from torchrec.distributed.quant_embeddingbag import QuantEmbeddingBagCollectionSharder
from torchrec.distributed.test_utils.test_model import (
    ModelInput,
    TestOverArchRegroupModule,
    TestSparseNN,
)
from torchrec.distributed.types import EmbeddingModuleShardingPlan, ModuleSharder

from torchrec.inference.dlrm_predict import (
    create_training_batch,
    DLRMModelConfig,
    DLRMPredictFactory,
)
from torchrec.inference.modules import (
    assign_weights_to_tbe,
    DEFAULT_FUSED_PARAMS,
    DEFAULT_SHARDERS,
    get_table_to_weights_from_tbe,
    quantize_inference_model,
    set_pruning_data,
    shard_quant_model,
)
from torchrec.modules.embedding_configs import EmbeddingBagConfig
from torchrec.modules.embedding_modules import EmbeddingBagCollection
from torchrec.sparse.jagged_tensor import KeyedJaggedTensor


class InferenceTest(unittest.TestCase):
    def setUp(self) -> None:
        num_features = 4
        num_weighted_features = 2

        self.tables = [
            EmbeddingBagConfig(
                num_embeddings=(i + 1) * 10,
                embedding_dim=(i + 1) * 4,
                name="table_" + str(i),
                feature_names=["feature_" + str(i)],
            )
            for i in range(num_features)
        ]
        self.weighted_tables = [
            EmbeddingBagConfig(
                num_embeddings=(i + 1) * 10,
                embedding_dim=(i + 1) * 4,
                name="weighted_table_" + str(i),
                feature_names=["weighted_feature_" + str(i)],
            )
            for i in range(num_weighted_features)
        ]

    def test_dlrm_inference_package(self) -> None:
        args = Namespace()
        args.batch_size = 10
        args.num_embedding_features = 26
        args.num_dense_features = len(DEFAULT_INT_NAMES)
        args.dense_arch_layer_sizes = "512,256,64"
        args.over_arch_layer_sizes = "512,512,256,1"
        args.sparse_feature_names = ",".join(DEFAULT_CAT_NAMES)
        args.num_embeddings = 100_000
        args.num_embeddings_per_feature = ",".join(
            [str(args.num_embeddings)] * args.num_embedding_features
        )

        batch = create_training_batch(args)

        model_config = DLRMModelConfig(
            dense_arch_layer_sizes=list(
                map(int, args.dense_arch_layer_sizes.split(","))
            ),
            dense_in_features=args.num_dense_features,
            embedding_dim=64,
            id_list_features_keys=args.sparse_feature_names.split(","),
            num_embeddings_per_feature=list(
                map(int, args.num_embeddings_per_feature.split(","))
            ),
            num_embeddings=args.num_embeddings,
            over_arch_layer_sizes=list(map(int, args.over_arch_layer_sizes.split(","))),
            sample_input=batch,
        )

        # Create torchscript model for inference
        DLRMPredictFactory(model_config).create_predict_module(
            world_size=1, device="cpu"
        )

    def test_dlrm_predict_handles_out_of_range_ids(self) -> None:
        keys = ["f1", "f2"]
        num_embeddings = 10
        sample = Batch(
            dense_features=torch.rand(2, 4),
            sparse_features=KeyedJaggedTensor(
                keys=keys,
                lengths=torch.tensor([1, 1, 1, 1]),
                values=torch.tensor([1, 2, 3, 4]),
            ),
            labels=torch.zeros(2),
        )
        model_config = DLRMModelConfig(
            dense_arch_layer_sizes=[8],
            dense_in_features=4,
            embedding_dim=8,
            id_list_features_keys=keys,
            num_embeddings_per_feature=[num_embeddings] * len(keys),
            num_embeddings=num_embeddings,
            over_arch_layer_sizes=[8, 1],
            sample_input=sample,
        )
        module = DLRMPredictFactory(model_config).create_predict_module(
            world_size=1, device="cpu"
        )

        def predict(lengths: List[int], values: List[int]) -> torch.Tensor:
            return module(
                {
                    "float_features": sample.dense_features,
                    "id_list_features.lengths": torch.tensor(lengths),
                    "id_list_features.values": torch.tensor(values),
                }
            )["default"]

        # Out-of-range ids are looked up as row 0 instead of reading past the
        # end of the table.
        expected = predict([1, 1, 1, 1], [0, 0, 0, 0])
        for bad_id in [num_embeddings, -2]:
            with self.subTest(bad_id=bad_id):
                torch.testing.assert_close(
                    predict([1, 1, 1, 1], [bad_id, 0, 0, 0]), expected
                )

        # Lengths that claim more ids than were sent must not read past the
        # values buffer.
        predictions = predict([2, 2, 2, 2], [0, 0, 0, 0])
        self.assertTrue(torch.isfinite(predictions).all())

    def test_regroup_module_inference(self) -> None:
        set_propogate_device(True)
        model = TestSparseNN(
            tables=self.tables,
            weighted_tables=self.weighted_tables,
            num_float_features=10,
            dense_device=torch.device("cpu"),
            sparse_device=torch.device("cpu"),
            over_arch_clazz=TestOverArchRegroupModule,
        )

        model.eval()
        _, local_batch = ModelInput.generate(
            batch_size=16,
            world_size=1,
            num_float_features=10,
            tables=self.tables,
            weighted_tables=self.weighted_tables,
        )

        with torch.inference_mode():
            output = model(local_batch[0])

            # Quantize the model and collect quantized weights
            quantized_model = quantize_inference_model(model)
            quantized_output = quantized_model(local_batch[0])
            table_to_weight = get_table_to_weights_from_tbe(quantized_model)

            # Shard the model, all weights are initialized back to 0, so have to reassign weights
            sharded_quant_model, _ = shard_quant_model(
                quantized_model,
                world_size=2,
                compute_device="cpu",
                sharding_device="cpu",
            )
            assign_weights_to_tbe(quantized_model, table_to_weight)

            sharded_quant_output = sharded_quant_model(local_batch[0])

            torch.testing.assert_close(output, quantized_output, rtol=1e-05, atol=1e-4)
            torch.testing.assert_close(
                output, sharded_quant_output, rtol=1e-05, atol=1e-4
            )

    def test_set_pruning_data(self) -> None:
        model = TestSparseNN(
            tables=self.tables,
            weighted_tables=self.weighted_tables,
            num_float_features=10,
            dense_device=torch.device("cpu"),
            sparse_device=torch.device("cpu"),
            over_arch_clazz=TestOverArchRegroupModule,
        )

        pruning_dict = {}

        for table in self.tables:
            pruning_dict[table.name] = table.num_embeddings - 1

        set_pruning_data(model, pruning_dict)
        quantized_model = quantize_inference_model(model)

        # Check EBC configs and TBE for correct shapes
        for module in quantized_model.modules():
            if isinstance(module, EmbeddingBagCollection):
                for config in module.embedding_bag_configs():
                    if config.name in pruning_dict:
                        self.assertEqual(
                            config.num_embeddings_post_pruning,
                            pruning_dict[config.name],
                        )
            elif module.__class__.__name__ == "IntNBitTableBatchedEmbeddingBagsCodegen":
                # pyrefly: ignore [bad-argument-type, not-iterable]
                for i, spec in enumerate(module.embedding_specs):
                    if spec[0] in pruning_dict:
                        self.assertEqual(
                            # pyrefly: ignore[not-callable]
                            module.split_embedding_weights()[i][0].size(0),
                            pruning_dict[spec[0]],
                        )
                        self.assertEqual(
                            spec[1],
                            pruning_dict[spec[0]],
                        )

    def test_quantize_per_table_dtype(self) -> None:
        max_feature_lengths = {}

        # First two tables as FPEBC
        max_feature_lengths[self.tables[0].name] = 100
        max_feature_lengths[self.tables[1].name] = 100

        model = TestSparseNN(
            tables=self.tables,
            weighted_tables=self.weighted_tables,
            num_float_features=10,
            dense_device=torch.device("cpu"),
            sparse_device=torch.device("cpu"),
            over_arch_clazz=TestOverArchRegroupModule,
            max_feature_lengths=max_feature_lengths,
        )

        per_table_dtype = {}

        for table in self.tables + self.weighted_tables:
            # quint4x2 different than int8, which is default
            per_table_dtype[table.name] = torch.quint4x2

        quantized_model = quantize_inference_model(
            model, per_table_weight_dtype=per_table_dtype
        )

        num_tbes = 0
        # Check EBC configs and TBE for correct shapes
        for module in quantized_model.modules():
            if module.__class__.__name__ == "IntNBitTableBatchedEmbeddingBagsCodegen":
                num_tbes += 1
                # pyrefly: ignore [bad-argument-type, not-iterable]
                for i, spec in enumerate(module.embedding_specs):
                    self.assertEqual(spec[3], SparseType.INT4)

        # 3 TBES (1 FPEBC, 2 EBCs (1 weighted, 1 unweighted))

        self.assertEqual(num_tbes, 3)

    def test_sharded_quantized_tbe_count(self) -> None:
        set_propogate_device(True)

        model = TestSparseNN(
            tables=self.tables,
            weighted_tables=self.weighted_tables,
            num_float_features=10,
            dense_device=torch.device("cpu"),
            sparse_device=torch.device("cpu"),
            over_arch_clazz=TestOverArchRegroupModule,
        )

        per_table_weight_dtypes = {}

        for table in self.tables + self.weighted_tables:
            # quint4x2 different than int8, which is default
            per_table_weight_dtypes[table.name] = (
                torch.quint4x2 if table.name == "table_0" else torch.quint8
            )

        model.eval()
        _, local_batch = ModelInput.generate(
            batch_size=16,
            world_size=1,
            num_float_features=10,
            tables=self.tables,
            weighted_tables=self.weighted_tables,
        )

        # with torch.inference_mode(): # TODO: Why does inference mode fail when using different quant data types
        output = model(local_batch[0])

        # Quantize the model and collect quantized weights
        quantized_model = quantize_inference_model(
            model, per_table_weight_dtype=per_table_weight_dtypes
        )
        quantized_output = quantized_model(local_batch[0])
        table_to_weight = get_table_to_weights_from_tbe(quantized_model)

        # Shard the model, all weights are initialized back to 0, so have to reassign weights
        sharded_quant_model, _ = shard_quant_model(
            quantized_model,
            world_size=1,
            compute_device="cpu",
            sharding_device="cpu",
        )
        assign_weights_to_tbe(quantized_model, table_to_weight)
        sharded_quant_output = sharded_quant_model(local_batch[0])

        # When world_size = 1, we should have 1 TBE per sharded, quantized ebc
        # pyrefly: ignore[missing-attribute]
        self.assertEqual(len(sharded_quant_model.sparse.ebc.tbes), 1)
        # pyrefly: ignore[missing-attribute]
        self.assertEqual(len(sharded_quant_model.sparse.weighted_ebc.tbes), 1)

        # Check the weights are close
        torch.testing.assert_close(output, quantized_output, rtol=1e-05, atol=1e-3)
        torch.testing.assert_close(output, sharded_quant_output, rtol=1e-05, atol=1e-3)

        # Check the sizes are correct
        expected_num_embeddings = {}

        for table in self.tables:
            expected_num_embeddings[table.name] = table.num_embeddings

        for module in quantized_model.modules():
            if module.__class__.__name__ == "IntNBitTableBatchedEmbeddingBagsCodegen":
                # pyrefly: ignore [bad-argument-type, not-iterable]
                for i, spec in enumerate(module.embedding_specs):
                    if spec[0] in expected_num_embeddings:
                        # We only expect the first table to be quantized to int4 due to test set up
                        if spec[0] == "table_0":
                            self.assertEqual(spec[3], SparseType.INT4)
                        else:
                            self.assertEqual(spec[3], SparseType.INT8)

                        # Check sizes are equal
                        self.assertEqual(
                            # pyrefly: ignore[not-callable]
                            module.split_embedding_weights()[i][0].size(0),
                            expected_num_embeddings[spec[0]],
                        )
                        self.assertEqual(
                            spec[1],
                            expected_num_embeddings[spec[0]],
                        )

    def _rows_per_rank(
        self,
        tables: List[EmbeddingBagConfig],
        partitioner: MemoryBalancedPartitioner | None,
    ) -> List[int]:
        model = TestSparseNN(
            tables=tables,
            weighted_tables=[],
            num_float_features=10,
            dense_device=torch.device("cpu"),
            sparse_device=torch.device("cpu"),
        )
        model.eval()
        # A cuda compute device puts table storage in HBM, which is what
        # MemoryBalancedPartitioner balances; the explicit cap keeps planning
        # independent of the test host's GPUs.
        _, plan = shard_quant_model(
            quantize_inference_model(model),
            world_size=2,
            compute_device="cuda",
            sharding_device="meta",
            device_memory_size=1024 * 1024 * 1024,
            partitioner=partitioner,
        )
        num_embeddings = {table.name: table.num_embeddings for table in tables}
        rows_per_rank = [0, 0]
        for module_plan in plan.plan.values():
            table_plan = cast(EmbeddingModuleShardingPlan, module_plan)
            for table_name, parameter_sharding in table_plan.items():
                ranks = parameter_sharding.ranks
                assert ranks is not None
                (rank,) = ranks
                rows_per_rank[rank] += num_embeddings[table_name]
        return rows_per_rank

    def test_shard_quant_model_memory_balanced_partitioner(self) -> None:
        # Equal dims give every table the same lookup cost, so the default
        # partitioner balances table counts and ignores rows; the two large
        # tables can land on one rank. The partitioner searches in 10 MB steps,
        # so the large tables must differ from the small ones by more than that.
        large, small = 1_000_000, 10
        tables = [
            EmbeddingBagConfig(
                num_embeddings=large if i in (0, 2) else small,
                embedding_dim=16,
                name=f"table_{i}",
                feature_names=[f"feature_{i}"],
            )
            for i in range(8)
        ]

        default_rows = self._rows_per_rank(tables, partitioner=None)
        balanced_rows = self._rows_per_rank(
            tables, partitioner=MemoryBalancedPartitioner()
        )

        self.assertEqual(sum(balanced_rows), sum(default_rows))
        self.assertEqual(sorted(balanced_rows), [large + 3 * small] * 2)
        self.assertLessEqual(max(balanced_rows), max(default_rows))

    def test_sharded_quantized_lengths_to_tbe(self) -> None:
        set_propogate_device(True)

        fused_params: Dict[str, Any] = {FUSED_PARAM_LENGTHS_TO_OFFSETS_LOOKUP: True}
        sharders: List[ModuleSharder[torch.nn.Module]] = [
            cast(
                ModuleSharder[torch.nn.Module],
                QuantEmbeddingBagCollectionSharder(fused_params=fused_params),
            ),
        ]

        model = TestSparseNN(
            tables=self.tables,
            weighted_tables=self.weighted_tables,
            num_float_features=10,
            dense_device=torch.device("cpu"),
            sparse_device=torch.device("cpu"),
            over_arch_clazz=TestOverArchRegroupModule,
        )

        model.eval()
        _, local_batch = ModelInput.generate(
            batch_size=16,
            world_size=1,
            num_float_features=10,
            tables=self.tables,
            weighted_tables=self.weighted_tables,
        )

        # with torch.inference_mode(): # TODO: Why does inference mode fail when using different quant data types
        output = model(local_batch[0])

        # Quantize the model and collect quantized weights
        quantized_model = quantize_inference_model(model)
        quantized_output = quantized_model(local_batch[0])
        table_to_weight = get_table_to_weights_from_tbe(quantized_model)

        # Shard the model, all weights are initialized back to 0, so have to reassign weights
        sharded_quant_model, _ = shard_quant_model(
            quantized_model,
            world_size=1,
            compute_device="cpu",
            sharding_device="cpu",
            sharders=sharders,
        )
        assign_weights_to_tbe(quantized_model, table_to_weight)
        sharded_quant_output = sharded_quant_model(local_batch[0])

        # When world_size = 1, we should have 1 TBE per sharded, quantized ebc
        # pyrefly: ignore[missing-attribute]
        self.assertEqual(len(sharded_quant_model.sparse.ebc.tbes), 1)
        # pyrefly: ignore[missing-attribute]
        self.assertEqual(len(sharded_quant_model.sparse.weighted_ebc.tbes), 1)

        # Check the weights are close
        torch.testing.assert_close(output, quantized_output, rtol=1e-05, atol=1e-3)
        torch.testing.assert_close(output, sharded_quant_output, rtol=1e-05, atol=1e-3)

    def test_quantized_tbe_count_different_pooling(self) -> None:
        set_propogate_device(True)

        self.tables[0].pooling = PoolingType.MEAN
        model = TestSparseNN(
            tables=self.tables,
            weighted_tables=self.weighted_tables,
            num_float_features=10,
            dense_device=torch.device("cpu"),
            sparse_device=torch.device("cpu"),
            over_arch_clazz=TestOverArchRegroupModule,
        )

        model.eval()
        _, local_batch = ModelInput.generate(
            batch_size=16,
            world_size=1,
            num_float_features=10,
            tables=self.tables,
            weighted_tables=self.weighted_tables,
        )

        model(local_batch[0])

        # Quantize the model and collect quantized weights
        quantized_model = quantize_inference_model(model)
        # We should have 2 TBEs for unweighted ebc as the 2 tables here have different pooling types
        # pyrefly: ignore[missing-attribute]
        self.assertEqual(len(quantized_model.sparse.ebc.tbes), 2)
        # pyrefly: ignore[missing-attribute]
        self.assertEqual(len(quantized_model.sparse.weighted_ebc.tbes), 1)
        # Changing this back
        self.tables[0].pooling = PoolingType.SUM

    def test_fused_params_overwrite(self) -> None:
        orig_value = DEFAULT_FUSED_PARAMS[FUSED_PARAM_REGISTER_TBE_BOOL]

        sharders = DEFAULT_SHARDERS
        ebc_sharder = sharders[0]
        # pyrefly: ignore[missing-attribute]
        ebc_fused_params = ebc_sharder.fused_params
        ebc_fused_params[FUSED_PARAM_REGISTER_TBE_BOOL] = -1

        ec_sharder = sharders[1]
        # pyrefly: ignore[missing-attribute]
        ec_fused_params = ec_sharder.fused_params

        # Make sure that overwrite of ebc_fused_params is not reflected in ec_fused_params
        self.assertEqual(ec_fused_params[FUSED_PARAM_REGISTER_TBE_BOOL], orig_value)

        # change it back to the original value because it modifies the global variable
        # otherwise it will affect other tests
        ebc_fused_params[FUSED_PARAM_REGISTER_TBE_BOOL] = orig_value
