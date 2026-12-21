# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import unittest
from unittest.mock import MagicMock, patch

import torch
import triton
from generative_recommenders.ops.triton import triton_layer_norm as tln


class TritonLayerNormConfigTest(unittest.TestCase):
    def test_ln_rows_bucket_threshold(self) -> None:
        with patch.dict(os.environ, {"GR_LN_ROWS_BUCKET": "0"}, clear=False):
            self.assertEqual(tln._ln_rows_bucket(0), 0)
            self.assertEqual(tln._ln_rows_bucket(tln._LN_LARGE_ROWS), 0)
            self.assertEqual(tln._ln_rows_bucket(tln._LN_LARGE_ROWS * 4), 0)

        with patch.dict(os.environ, {"GR_LN_ROWS_BUCKET": "1"}, clear=False):
            self.assertEqual(tln._ln_rows_bucket(0), 0)
            self.assertEqual(tln._ln_rows_bucket(tln._LN_LARGE_ROWS - 1), 0)
            self.assertEqual(
                tln._ln_rows_bucket(tln._LN_LARGE_ROWS), tln._LN_LARGE_ROWS
            )
            self.assertEqual(
                tln._ln_rows_bucket(tln._LN_LARGE_ROWS + 123), tln._LN_LARGE_ROWS
            )

    def test_prune_spilling_configs_sm100_vs_sm90(self) -> None:
        small = triton.Config({"BLOCK_N": 4}, num_warps=4)  # 4*1024/(4*32) = 32 <= 128
        spilling = triton.Config(
            {"BLOCK_N": 16}, num_warps=1
        )  # 16*4096/(1*32) = 2048 > 128
        configs = [small, spilling]

        fake_cuda = MagicMock(spec=torch.Tensor)
        fake_cuda.is_cuda = True
        fake_cuda.device = torch.device("cpu")
        fake_cuda.dtype = torch.bfloat16

        with (
            patch.object(torch.version, "hip", None),
            patch.object(torch.cuda, "get_device_capability", return_value=(10, 0)),
        ):
            kept_sm100 = tln._prune_spilling_layer_norm_configs(
                configs, {"X": fake_cuda, "BLOCK_D": 4096}
            )
            # small: 4*4096/(4*32) = 128 <= 128 (kept); spilling: 2048 > 128 (pruned)
            self.assertEqual(kept_sm100, [small])

        with (
            patch.object(torch.version, "hip", None),
            patch.object(torch.cuda, "get_device_capability", return_value=(9, 0)),
        ):
            kept_sm90 = tln._prune_spilling_layer_norm_configs(
                configs, {"X": fake_cuda, "BLOCK_D": 4096}
            )
            self.assertEqual(kept_sm90, configs)
