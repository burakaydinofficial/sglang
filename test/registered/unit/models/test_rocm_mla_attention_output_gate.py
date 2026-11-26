"""The attention output gate on the ROCm MLA paths.

A gate reaches the attention core as the trailing argument after its prepared
state, as on the CUDA path: emitted by the prepare for a model owning the
``prepare_attention_output_gate`` hook, or appended by the model itself. The
core must apply it right before ``o_proj`` on every return: in the absorb core
that means skipping the fused flatten quant for a quantized ``o_proj``, since a
gate cannot apply to an already-quantized input.
"""

import ast
import inspect
import textwrap
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.models.deepseek_common.attention_forward_methods import (
    forward_mha,
    forward_mla_rocm,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

_HEADS, _KV_LORA_RANK, _ROPE_DIM, _V_HEAD_DIM, _TOKENS = 2, 8, 4, 6, 3


class _RecordingOProj:
    """An o_proj that records its input and returns it; block-FP8 when asked."""

    def __init__(self, inputs, block_fp8=False):
        self.inputs = inputs
        if block_fp8:
            # What _is_block_scale_fp8 keys on: fp8 weights, a 2-D multi-column scale.
            self.weight = torch.empty(4, 4, dtype=torch.float8_e4m3fn)
            self.weight_scale = torch.ones(4, 2)
        else:
            self.weight = torch.empty(0, dtype=torch.bfloat16)

    def __call__(self, x):
        self.inputs.append(x)
        return x, None


def _gated(attn_out, gate):
    return attn_out * gate


class TestRocmAbsorbOutputGate(CustomTestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.q_nope = torch.randn(_TOKENS, _HEADS, _KV_LORA_RANK, dtype=torch.bfloat16)
        self.q_pe = torch.randn(_TOKENS, _HEADS, _ROPE_DIM, dtype=torch.bfloat16)
        self.k_nope = torch.randn(_TOKENS, 1, _KV_LORA_RANK, dtype=torch.bfloat16)
        self.k_pe = torch.randn(_TOKENS, 1, _ROPE_DIM, dtype=torch.bfloat16)
        self.w_vc = torch.randn(
            _HEADS, _KV_LORA_RANK, _V_HEAD_DIM, dtype=torch.bfloat16
        )
        self.gate = torch.rand(_TOKENS, _HEADS * _V_HEAD_DIM, dtype=torch.bfloat16)
        # What o_proj receives without a gate: q_nope (the stub attention's output)
        # absorbed by w_vc, flattened to (tokens, heads * v_head_dim).
        self.v_out = torch.bmm(self.q_nope.transpose(0, 1), self.w_vc).transpose(0, 1)
        self.v_out = self.v_out.flatten(1, 2)
        self.o_proj_inputs = []
        # The V absorb's two BF16 layouts: the piecewise-graph torch.bmm returns its
        # own tensor; otherwise it writes a (batch, heads, dim) buffer.
        self._patch("is_in_tc_piecewise_cuda_graph", return_value=True)
        self._patch(
            "get_exec",
            return_value=SimpleNamespace(
                kernel=SimpleNamespace(enable_amd_monokernel=False)
            ),
        )

    def _patch(self, name, **kwargs):
        patcher = mock.patch.object(forward_mla_rocm, name, **kwargs)
        mocked = patcher.start()
        self.addCleanup(patcher.stop)
        return mocked

    def _attn(self, block_fp8=False, **overrides):
        """An attention module on the plain ROCm absorb branch (no aiter, no DCP)."""
        attn = SimpleNamespace(
            current_attention_backend="aiter",
            dcp_size=1,
            num_local_heads=_HEADS,
            kv_lora_rank=_KV_LORA_RANK,
            use_deep_gemm_bmm=False,
            w_vc=self.w_vc,
            w_kc=self.w_vc,
            w_scale=1.0,
            kv_b_proj=SimpleNamespace(set_lora=False),
            next_skip_topk=None,
            o_proj=_RecordingOProj(self.o_proj_inputs, block_fp8),
            _skip_rope_for_aiter_fused_mla=lambda: False,
            _fuse_rope_for_gfx1250_mla=lambda forward_batch: False,
            is_dcp_mla_decode_phase=lambda forward_batch: False,
            attn_mqa=lambda q, k, v, forward_batch, **kw: q[..., :_KV_LORA_RANK],
            apply_attention_output_gate=_gated,
        )
        for key, value in overrides.items():
            setattr(attn, key, value)
        return attn

    def _core(self, attn, *gate):
        forward_mla_rocm.DeepseekMLARocmForwardMixin.forward_absorb_rocm_core(
            attn,
            self.q_pe,
            self.k_pe,
            self.q_nope,
            self.k_nope,
            None,  # forward_batch
            None,  # zero_allocator
            None,  # positions
            None,  # topk_indices
            None,  # llama_4_scaling
            None,  # q_nope_unabsorbed
            *gate,
        )
        self.assertEqual(len(self.o_proj_inputs), 1)
        return self.o_proj_inputs[0]

    def test_gate_applies_to_the_o_proj_input(self):
        out = self._core(self._attn(), self.gate)
        torch.testing.assert_close(out, self.v_out * self.gate)

    def test_gate_applies_through_the_apply_gated_fallback(self):
        # A model without the hook gates through its own _apply_gated (Bailing's),
        # in both granularities: one gate per head, or one per output element.
        from sglang.srt.models.bailing_moe_v3 import DsV3MLA

        head_gate = torch.rand(_TOKENS, _HEADS, dtype=torch.bfloat16)
        per_head = self.v_out.view(_TOKENS, _HEADS, _V_HEAD_DIM) * head_gate[:, :, None]
        for granularity, gate, want in (
            ("head_wise", head_gate, per_head.flatten(1, 2)),
            ("element_wise", self.gate, self.v_out * self.gate),
        ):
            with self.subTest(granularity=granularity):
                self.o_proj_inputs.clear()
                attn = self._attn(
                    gated_attention_proj_granularity_type=granularity,
                    v_head_dim=_V_HEAD_DIM,
                )
                del attn.apply_attention_output_gate
                attn._apply_gated = DsV3MLA._apply_gated.__get__(attn)
                torch.testing.assert_close(self._core(attn, gate), want)

    def test_without_a_gate_the_o_proj_input_is_unchanged(self):
        for gate in ((), (None,)):
            with self.subTest(gate=gate):
                self.o_proj_inputs.clear()
                torch.testing.assert_close(self._core(self._attn(), *gate), self.v_out)

    def test_a_quantized_o_proj_gets_the_gated_bf16_output(self):
        # Without a gate the fused flatten quant feeds a block-FP8 o_proj; with one,
        # o_proj gets the gated BF16 output and quantizes it itself.
        quantized = object()
        quant = self._patch(
            "fused_flatten_fp8_group_quant", create=True, return_value=quantized
        )
        self._patch("emit_transposed_bpreshuffle_scale", return_value=False)
        self.assertIs(self._core(self._attn(block_fp8=True)), quantized)
        quant.assert_called_once()
        quant.reset_mock()
        self.o_proj_inputs.clear()
        out = self._core(self._attn(block_fp8=True), self.gate)
        torch.testing.assert_close(out, self.v_out * self.gate)
        quant.assert_not_called()

    def test_gate_applies_on_the_dcp_project_before_merge_return(self):
        lse = torch.zeros(_TOKENS, _HEADS)
        self._patch("get_in_autotune_dummy_run", return_value=False)
        self._patch("is_mla_dcp_lse_base_on_e", return_value=False)
        self._patch(
            "get_parallel",
            return_value=SimpleNamespace(dcp_comm_backend="a2a", dcp_group=None),
        )
        # A single DCP rank: the merge of the V-projected partials is the identity.
        self._patch(
            "dcp_a2a_lse_reduce",
            side_effect=lambda partials, lse, group, **kw: partials,
        )
        attn = self._attn(
            current_attention_backend="fa3",
            _skip_rope_for_dsa_tilelang_fused=lambda: False,
            _fuse_rope_for_trtllm_mla=lambda forward_batch: False,
            is_dcp_mla_decode_phase=lambda forward_batch: True,
            attn_mqa_for_dcp_decode=lambda q, k, v, fb, **kw: (q, lse),
            _dcp_project_before_merge=lambda: True,
            _dcp_project_partials=lambda x: torch.bmm(
                x.transpose(0, 1), self.w_vc
            ).transpose(0, 1),
        )
        out = self._core(attn, self.gate)
        torch.testing.assert_close(out, self.v_out * self.gate)

    def test_v_absorb_returns_bf16_for_a_quantized_o_proj_when_asked(self):
        attn = self._attn(block_fp8=True)
        for piecewise in (True, False):
            with self.subTest(piecewise=piecewise):
                forward_mla_rocm.is_in_tc_piecewise_cuda_graph.return_value = piecewise
                out = forward_mla_rocm.rocm_absorb_v_bmm(
                    attn, self.q_nope, fuse_o_proj_quant=False
                )
                self.assertEqual(out.dtype, torch.bfloat16)
                torch.testing.assert_close(out, self.v_out)


class TestRocmChunkedPrefixOutputGate(CustomTestCase):
    def test_gate_applies_on_the_fused_prefix_return(self):
        torch.manual_seed(0)
        attn_out = torch.randn(_TOKENS, _HEADS, _V_HEAD_DIM)
        gate = torch.rand(_TOKENS, _HEADS * _V_HEAD_DIM)
        inputs = []
        attn = SimpleNamespace(
            num_local_heads=_HEADS,
            v_head_dim=_V_HEAD_DIM,
            o_proj=_RecordingOProj(inputs),
            _fused_prefix_extend_attn_mha=lambda q, k, v, fb: attn_out,
            _apply_gated=_gated,
        )
        # A batch with a cached prefix whose chunk metadata already exists.
        batch = SimpleNamespace(extend_prefix_lens_cpu=[4], num_prefix_chunks=1)
        backend = SimpleNamespace(prepare_chunked_prefill_qkv=None)
        with (
            mock.patch.object(
                forward_mha, "resolve_attn_backend", return_value=backend
            ),
            mock.patch.object(
                forward_mha, "use_fused_prefix_extend", return_value=True
            ),
        ):
            forward_mha.DeepseekMHAForwardMixin.forward_normal_chunked_kv_core(
                attn, None, None, None, batch, gate
            )
        self.assertEqual(len(inputs), 1)
        torch.testing.assert_close(inputs[0], attn_out.flatten(1, 2) * gate)


class TestRocmPrepareCoreContract(CustomTestCase):
    """forward_core calls the core with the prepare's tuple, positionally."""

    _DIVERGED = (
        "forward_absorb_rocm_prepare's state and forward_absorb_rocm_core's "
        "parameters diverged: update both, and the models that append a gate"
    )

    @staticmethod
    def _prepare_state_slots():
        # The prepare's state tuple, read from its source: the last tuple it returns.
        source = inspect.getsource(forward_mla_rocm.DeepseekMLARocmForwardMixin)
        prepare = next(
            node
            for node in ast.walk(ast.parse(textwrap.dedent(source)))
            if isinstance(node, ast.FunctionDef)
            and node.name == "forward_absorb_rocm_prepare"
        )
        returns = [
            node.value
            for node in ast.walk(prepare)
            if isinstance(node, ast.Return) and isinstance(node.value, ast.Tuple)
        ]
        elts = returns[-1].elts
        plain = sum(not isinstance(e, ast.Starred) for e in elts)
        return plain, len(elts) - plain

    def test_the_gate_slot_follows_the_prepared_state(self):
        plain, starred = self._prepare_state_slots()
        params = list(
            inspect.signature(
                forward_mla_rocm.DeepseekMLARocmForwardMixin.forward_absorb_rocm_core
            ).parameters
        )[1:]
        # The plain slots fill the core's parameters up to the gate, which is last;
        # the one starred slot is the gate, emitted for models owning the hook.
        self.assertEqual(params.index("attention_output_gate"), plain, self._DIVERGED)
        self.assertEqual(params[-1], "attention_output_gate", self._DIVERGED)
        self.assertEqual(starred, 1, self._DIVERGED)

    def test_one_appended_gate_binds_and_a_second_one_is_refused(self):
        core = forward_mla_rocm.DeepseekMLARocmForwardMixin.forward_absorb_rocm_core
        state = [object() for _ in range(self._prepare_state_slots()[0])]
        gate = object()
        bound = inspect.signature(core).bind(None, *state, gate)
        self.assertIs(bound.arguments["attention_output_gate"], gate, self._DIVERGED)
        with self.assertRaises(TypeError):
            inspect.signature(core).bind(None, *state, gate, gate)


class TestSelfAppendedGateOnAnEmptyBatch(CustomTestCase):
    def test_an_empty_batch_skips_the_gate_append(self):
        # forward_prepare's empty-batch state has no inner state to append a gate to.
        from sglang.srt.models.bailing_moe_v3 import DsV3MLA
        from sglang.srt.models.deepseek_v2 import DeepseekV2AttentionMLA

        hidden_states = torch.empty(0, 4)
        attn = SimpleNamespace(
            forward_prepare=lambda **kw: (hidden_states, None, None, None),
            _forward_gated=lambda x: torch.empty(0, 2),
        )
        attn.forward_core = DeepseekV2AttentionMLA.forward_core.__get__(attn)
        out = DsV3MLA.forward(attn, None, hidden_states, None, None)
        self.assertIs(out, hidden_states)


class TestErnieGateBookkeepingOnRocm(CustomTestCase):
    """The hook model projects its gate in q_b_proj_forward and swaps it into the
    prepared state; on ROCm the absorb prepare must consume it exactly once."""

    def test_the_rocm_prepare_swaps_in_the_projected_gate_once(self):
        from sglang.srt.models.ernie55 import Ernie5_5MlaAttention

        placeholder, gate = object(), object()
        attn = object.__new__(Ernie5_5MlaAttention)
        attn.__dict__["_gate"] = gate
        with mock.patch.object(
            forward_mla_rocm.DeepseekMLARocmForwardMixin,
            "forward_absorb_rocm_prepare",
            return_value=("state", placeholder),
        ):
            self.assertEqual(attn.forward_absorb_rocm_prepare(), ("state", gate))
            self.assertIsNone(attn.__dict__["_gate"])
            with self.assertRaisesRegex(RuntimeError, "was not projected"):
                attn.forward_absorb_rocm_prepare()


if __name__ == "__main__":
    unittest.main()
