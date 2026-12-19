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

#!/usr/bin/env python3

# pyre-strict

import unittest
from typing import Optional
from unittest.mock import patch

import torch
from generative_recommenders.common import gpu_unavailable, HammerKernel
from generative_recommenders.ops.mm import addmm
from generative_recommenders.ops.triton import triton_addmm as triton_addmm_module
from hypothesis import given, settings, strategies as st, Verbosity


class MMlTest(unittest.TestCase):
    @unittest.skipIf(*gpu_unavailable)
    # pyre-ignore[56]
    @given(
        M=st.integers(min_value=100, max_value=300),
        N=st.integers(min_value=100, max_value=300),
        K=st.sampled_from([128, 256]),
        broadcast=st.booleans(),
        dtype=st.sampled_from(
            [torch.float32, torch.bfloat16, torch.float16]
            if torch.cuda.get_device_capability(torch.device("cuda"))[0] >= 8
            else [torch.float32]
        ),
    )
    @settings(
        verbosity=Verbosity.verbose,
        max_examples=20,
        deadline=None,
    )
    def test_addmm(
        self,
        M: int,
        N: int,
        K: int,
        broadcast: bool,
        dtype: torch.dtype,
    ) -> None:
        self._test_addmm(
            M=M,
            N=N,
            K=K,
            broadcast=broadcast,
            dtype=dtype,
            kernel_type=HammerKernel.TRITON,
        )

    @unittest.skipIf(*gpu_unavailable)
    # pyre-ignore[56]
    @given(
        M=st.integers(min_value=100, max_value=300),
        N=st.sampled_from([16, 48, 128, 144, 256]),
        K=st.sampled_from([16, 48, 128, 144, 256]),
        broadcast=st.booleans(),
        dtype=st.sampled_from(
            [torch.float32, torch.bfloat16, torch.float16]
            if torch.cuda.get_device_capability(torch.device("cuda"))[0] >= 8
            else [torch.float32]
        ),
    )
    @settings(
        verbosity=Verbosity.verbose,
        max_examples=20,
        deadline=None,
    )
    def test_addmm_tma(
        self,
        M: int,
        N: int,
        K: int,
        broadcast: bool,
        dtype: torch.dtype,
    ) -> None:
        self._test_addmm(
            M=M,
            N=N,
            K=K,
            broadcast=broadcast,
            dtype=dtype,
            kernel_type=HammerKernel.TRITON,
        )

    def _test_addmm(
        self,
        M: int,
        N: int,
        K: int,
        broadcast: bool,
        dtype: torch.dtype,
        kernel_type: HammerKernel,
        atol: Optional[float] = None,
        rtol: Optional[float] = None,
    ) -> None:
        # to enable more deterministic results.
        torch.manual_seed(0)

        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.matmul.allow_tf32 = False

        x: torch.Tensor = torch.rand((M, K), dtype=dtype, device="cuda").requires_grad_(
            True
        )
        w: torch.Tensor = torch.rand((K, N), dtype=dtype, device="cuda").requires_grad_(
            True
        )

        if broadcast:
            y: torch.Tensor = torch.rand(
                (N), dtype=dtype, device="cuda"
            ).requires_grad_(True)
        else:
            y: torch.Tensor = torch.rand(
                (M, N), dtype=dtype, device="cuda"
            ).requires_grad_(True)

        ref_z = addmm(y, x, w, kernel=HammerKernel.PYTORCH)
        dz = torch.randn_like(ref_z) * 0.1
        ref_z.backward(dz)
        # pyre-ignore[16]
        ref_dx, x.grad = x.grad.detach().clone(), None
        # pyrefly: ignore [missing-attribute]
        ref_dw, w.grad = w.grad.detach().clone(), None
        # pyrefly: ignore [missing-attribute]
        ref_dy, y.grad = y.grad.detach().clone(), None

        x = x.detach().clone().requires_grad_(True)
        w = w.detach().clone().requires_grad_(True)
        y = y.detach().clone().requires_grad_(True)
        real_z = addmm(y, x, w, kernel=kernel_type)

        torch.testing.assert_close(ref_z, real_z, atol=atol, rtol=rtol)

        # triton cc doesn't support backward
        if kernel_type != HammerKernel.TRITON_CC:
            real_z.backward(dz)
            # pyrefly: ignore [missing-attribute]
            real_dx, x.grad = x.grad.detach().clone(), None
            # pyrefly: ignore [missing-attribute]
            real_dw, w.grad = w.grad.detach().clone(), None
            # pyrefly: ignore [missing-attribute]
            real_dy, y.grad = y.grad.detach().clone(), None

            torch.testing.assert_close(ref_dx, real_dx, atol=atol, rtol=rtol)
            torch.testing.assert_close(ref_dw, real_dw, atol=atol, rtol=rtol)
            torch.testing.assert_close(ref_dy, real_dy, atol=atol, rtol=rtol)

    @unittest.skipIf(*gpu_unavailable)
    @unittest.skipIf(
        triton_addmm_module.tlx_ops_addmm is None
        or not torch.cuda.is_available()
        or torch.cuda.get_device_capability(torch.device("cuda")) != (8, 0),
        "needs an A100 and a Triton with triton.tlx.ops",
    )
    def test_addmm_tlx_sm80(self) -> None:
        probe = torch.zeros((128, 128), dtype=torch.bfloat16, device="cuda")
        try:
            triton_addmm_module.tlx_ops_addmm(probe[0], probe, probe)
        except triton_addmm_module.TLXInvalidInput:
            raise
        except (triton_addmm_module.TLXUnsupportedOp, ValueError):
            self.skipTest("this Triton's triton.tlx.ops has no sm80 addmm")
        # (M, N, K, 1-D bias, served by the TLX kernel)
        cases = [
            (1000, 1024, 512, True, True),
            (777, 2048, 384, True, True),
            (5000, 1024, 256, True, True),
            (1000, 512, 1536, False, False),
            (1000, 1024, 64, True, False),
        ]
        for M, N, K, bias_1d, uses_tlx in cases:
            torch.manual_seed(M + N + K)
            x = torch.randn((M, K), dtype=torch.bfloat16, device="cuda")
            w = torch.randn((K, N), dtype=torch.bfloat16, device="cuda")
            y = torch.randn(
                (N,) if bias_1d else (M, N), dtype=torch.bfloat16, device="cuda"
            )
            z = torch.empty((M, N), dtype=torch.bfloat16, device="cuda")
            self.assertEqual(triton_addmm_module._tlx_addmm_sm80(x, w, y, z), uses_tlx)
            with patch.object(triton_addmm_module, "tlx_ops_addmm", None):
                ref = triton_addmm_module.triton_addmm_fwd(x, w, y)
            torch.testing.assert_close(
                triton_addmm_module.triton_addmm_fwd(x, w, y), ref
            )
            if uses_tlx:
                torch.testing.assert_close(z, ref)
        # Only the unknown-architecture ValueError disables TLX for the device.
        x = torch.randn((128, 128), dtype=torch.bfloat16, device="cuda")
        args = (x, x, x[0], torch.empty_like(x))
        unsupported = triton_addmm_module._TLX_ADDMM_UNSUPPORTED
        try:
            with patch.object(
                triton_addmm_module,
                "tlx_ops_addmm",
                side_effect=ValueError("some other failure"),
            ):
                self.assertFalse(triton_addmm_module._tlx_addmm_sm80(*args))
            self.assertNotIn(x.device, unsupported)
            with patch.object(
                triton_addmm_module,
                "tlx_ops_addmm",
                side_effect=ValueError("unrecognized CUDA compute capability (8, 0)"),
            ):
                self.assertFalse(triton_addmm_module._tlx_addmm_sm80(*args))
            self.assertIn(x.device, unsupported)
        finally:
            unsupported.discard(x.device)
