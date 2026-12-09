"""CPU-only tests for MiniMax H3 / H3 Image AdaLN LoRA basis porting and stack loading."""
from __future__ import annotations

import logging
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn

KEYSTONE_ROOT = Path(__file__).resolve().parent.parent
COMFY_ROOT = KEYSTONE_ROOT / "engine" / "comfyui"
if str(KEYSTONE_ROOT) not in sys.path:
    sys.path.insert(0, str(KEYSTONE_ROOT))
if str(COMFY_ROOT) not in sys.path:
    sys.path.insert(0, str(COMFY_ROOT))

from keystone_nodes.loras import keymap
from keystone_nodes.loras.adaln import (
    AdalnContext,
    fit_basis,
    fit_table_to_table,
    mark_stack_adaln,
    port_adaln_pairs,
    port_attached_patches,
    sidecar_basis,
    upstream_adaln_fix_warning,
)
from keystone_nodes.loras.apply import apply_stack
from keystone_nodes.loras.sidecars import (
    STASH_ATTR,
    attach,
    collect,
    is_h3_base,
    peel,
    wrap_load_model_weights,
)


class _WarnConfig:
    def __init__(self, unet_config=None, sidecars=None):
        self.unet_config = unet_config or {"image_model": "minimax_h3"}
        if sidecars is not None:
            self.adaln_sidecars = sidecars
        self.accessed = []

    def __getattr__(self, name):
        self.accessed.append(name)
        raise AssertionError(f"model_config.__getattr__({name!r}) must not be called")


def test_fit_basis_and_table_to_table_recovery():
    torch.manual_seed(0)
    g, k, d = 32, 4, 16
    table = torch.randn(g, k)
    v = torch.randn(d, k)
    c = torch.randn(d)
    grid = c.unsqueeze(0) + table @ v.T
    v2, c2, residual = fit_basis(table, grid)
    assert residual < 1e-5
    assert torch.allclose(v2, v, atol=1e-4)
    assert torch.allclose(c2, c, atol=1e-4)

    # Curve-to-curve affine recovery
    m_true = torch.randn(k, k)
    a_true = torch.randn(k)
    src_table = a_true.unsqueeze(0) + table @ m_true.T
    m_fit, a_fit, res2 = fit_table_to_table(src_table, table)
    assert res2 < 1e-5
    assert torch.allclose(m_fit, m_true, atol=1e-4)
    assert torch.allclose(a_fit, a_true, atol=1e-4)


def test_sidecars_peel_collect_and_h3_detection():
    basis = torch.randn(8, 3)
    mean = torch.randn(8)
    sd = {
        "diffusion_model.adaln_basis": basis,
        "diffusion_model.adaln_mean": mean,
        "diffusion_model.adaln_t_table": torch.randn(16, 3),
        "diffusion_model.blocks.0.weight": torch.randn(2, 2),
        "adaln_basis_non_tensor": "ignore",
    }
    got = peel(sd, "diffusion_model.")
    assert torch.equal(got["adaln_basis"], basis)
    assert torch.equal(got["adaln_mean"], mean)
    assert "diffusion_model.adaln_t_table" in sd
    assert "diffusion_model.adaln_basis" not in sd

    # Non-tensor ignored
    sd2 = {"adaln_basis": "bad", "silu_t_emb_grid": torch.randn(4, 8)}
    got2 = peel(sd2)
    assert list(got2) == ["silu_t_emb_grid"]
    assert "adaln_basis" in sd2

    # H3 and H3Image detection without triggering __getattr__
    class MiniMaxH3:
        def __init__(self, img_model="minimax_h3"):
            self.model_config = _WarnConfig({"image_model": img_model})
            self.diffusion_model = SimpleNamespace()
            self.current_patcher = None
            self.captured = []

        def load_model_weights(self, state_dict, unet_prefix="", assign=False):
            self.captured.extend(k[len(unet_prefix):] for k in state_dict if k.startswith(unet_prefix))
            return self

    class MiniMaxH3Image(MiniMaxH3):
        def __init__(self):
            super().__init__("minimax_h3_image")

    assert is_h3_base(MiniMaxH3())
    assert is_h3_base(MiniMaxH3Image())
    flux_like = SimpleNamespace(model_config=_WarnConfig({"image_model": "flux"}), diffusion_model=SimpleNamespace())
    krea_like = SimpleNamespace(model_config=_WarnConfig({"image_model": "krea2"}), diffusion_model=SimpleNamespace())
    assert not is_h3_base(flux_like)
    assert not is_h3_base(krea_like)
    assert flux_like.model_config.accessed == []

    # Idempotent hook wrapping and collect()
    wrap_load_model_weights(MiniMaxH3)
    wrap_load_model_weights(MiniMaxH3)
    m = MiniMaxH3()
    m_sd = {"adaln_basis": basis, "adaln_mean": mean, "blocks.0.weight": torch.randn(2, 2)}
    m.load_model_weights(m_sd, unet_prefix="")
    assert m.captured == ["blocks.0.weight"]
    assert "adaln_basis" not in m_sd
    collected = collect(SimpleNamespace(model=m, get_attachment=lambda k: None), m.diffusion_model)
    assert torch.equal(collected["adaln_basis"], basis)
    assert torch.equal(collected["adaln_mean"], mean)
    assert m.model_config.accessed == []


def test_port_adaln_pairs_dense_to_curve_and_reverse_math():
    torch.manual_seed(1)
    g, k, d, r, out_dim = 24, 4, 12, 3, 18
    table = torch.randn(g, k)
    v = torch.randn(d, k)
    c = torch.randn(d)
    s_grid = c.unsqueeze(0) + table @ v.T  # [g, d]

    w_dense = torch.randn(out_dim, d)
    b_dense = torch.randn(out_dim)
    w_curve = w_dense @ v
    b_curve = b_dense + w_dense @ c

    a = torch.randn(r, d)
    b = torch.randn(out_dim, r)
    alpha = torch.tensor(6.0)
    strength = 0.75
    existing_diff_b = torch.randn(out_dim)

    # 1. Dense -> Curve with non-unit alpha and pre-existing .diff_b
    ctx_curve = AdalnContext(k, table, sidecars={"adaln_basis": v, "adaln_mean": c})
    sd = {
        "diffusion_model.blocks.0.adaln_proj.linear.lora_A.weight": a,
        "diffusion_model.blocks.0.adaln_proj.linear.lora_B.weight": b,
        "diffusion_model.blocks.0.adaln_proj.linear.alpha": alpha,
        "diffusion_model.blocks.0.adaln_proj.linear.diff_b": existing_diff_b,
    }
    ported, stats = port_adaln_pairs(sd, ctx_curve)
    assert stats["ported"] == 1
    a_p = ported["diffusion_model.blocks.0.adaln_proj.linear.lora_A.weight"]
    b_p = ported["diffusion_model.blocks.0.adaln_proj.linear.lora_B.weight"]
    diff_b = ported["diffusion_model.blocks.0.adaln_proj.linear.diff_b"]
    assert tuple(a_p.shape) == (r, k)

    scale = float(alpha.item()) / r
    y_dense = s_grid @ (w_dense + strength * scale * (b @ a)).T + b_dense + strength * existing_diff_b
    y_curve = table @ (w_curve + strength * scale * (b_p @ a_p)).T + b_curve + strength * diff_b
    assert torch.allclose(y_curve, y_dense, atol=1e-4)

    # 2. Curve -> Dense reverse port via pinv(V)
    te_mock = SimpleNamespace(
        freq_dim=256,
        proj_in=SimpleNamespace(weight=torch.randn(8, 256), bias=torch.randn(8)),
        proj_out=SimpleNamespace(weight=torch.randn(d, 8), bias=torch.randn(d)),
    )
    ctx_dense = AdalnContext(d, table=None, sidecars={"adaln_basis": v, "adaln_mean": c}, time_embedder=te_mock)
    a_c = torch.randn(r, k)
    b_c = torch.randn(out_dim, r)
    sd_rev = {
        "diffusion_model.blocks.0.adaln_proj.linear.lora_down.weight": a_c,
        "diffusion_model.blocks.0.adaln_proj.linear.lora_up.weight": b_c,
        "diffusion_model.blocks.0.adaln_proj.linear.alpha": alpha,
    }
    ported_rev, stats_rev = port_adaln_pairs(sd_rev, ctx_dense)
    assert stats_rev["ported"] == 1
    a_d = ported_rev["diffusion_model.blocks.0.adaln_proj.linear.lora_A.weight"]
    b_d = ported_rev["diffusion_model.blocks.0.adaln_proj.linear.lora_B.weight"]
    diff_b_d = ported_rev["diffusion_model.blocks.0.adaln_proj.linear.diff_b"]
    assert tuple(a_d.shape) == (r, d)
    y_curve_src = table @ (w_curve + strength * scale * (b_c @ a_c)).T + b_curve
    y_dense_rev = s_grid @ (w_dense + strength * scale * (b_d @ a_d)).T + b_dense + strength * diff_b_d
    assert torch.allclose(y_dense_rev, y_curve_src, atol=1e-4)

    # 3. Curve -> Curve rebasing via source_table
    rot = torch.randn(k, k)
    shift = torch.randn(k)
    src_table = shift.unsqueeze(0) + table @ rot.T
    # A_src @ src_table(t) + b_src == A_src @ rot @ table(t) + A_src @ shift
    sd_c2c = {
        "diffusion_model.blocks.0.adaln_proj.linear.lora_A.default.weight": a_c,
        "diffusion_model.blocks.0.adaln_proj.linear.lora_B.default.weight": b_c,
    }
    ported_c2c, stats_c2c = port_adaln_pairs(sd_c2c, ctx_curve, source_table=src_table)
    assert stats_c2c["rebased"] == 1
    a_r = ported_c2c["diffusion_model.blocks.0.adaln_proj.linear.lora_A.weight"]
    b_r = ported_c2c["diffusion_model.blocks.0.adaln_proj.linear.lora_B.weight"]
    diff_b_r = ported_c2c["diffusion_model.blocks.0.adaln_proj.linear.diff_b"]
    y_src = src_table @ (b_c @ a_c).T
    y_tgt = table @ (b_r @ a_r).T + diff_b_r
    assert torch.allclose(y_tgt, y_src, atol=1e-4)

    # 4. Strip mode and missing-basis drop
    out_strip, st_strip = port_adaln_pairs(sd, ctx_curve, mode="strip")
    assert st_strip["skipped"] == 1
    assert "diffusion_model.blocks.0.adaln_proj.linear.lora_A.weight" not in out_strip

    ctx_no_basis = AdalnContext(k, table, grid_path="", sidecars=None)
    out_nob, st_nob = port_adaln_pairs(sd, ctx_no_basis, mode="auto")
    assert st_nob["skipped"] == 1
    assert "diffusion_model.blocks.0.adaln_proj.linear.lora_A.weight" not in out_nob


def test_port_attached_patches_and_upstream_warning():
    torch.manual_seed(2)
    g, k, d, r, out = 16, 3, 8, 2, 6
    table = torch.randn(g, k)
    v = torch.randn(d, k)
    c = torch.randn(d)
    ctx = AdalnContext(k, table, sidecars={"adaln_basis": v, "adaln_mean": c})

    class _Adapter:
        def __init__(self, weights):
            self.weights = weights

    class _Patcher:
        def __init__(self, patches, sd):
            self.patches = {pk: list(pv) for pk, pv in patches.items()}
            self._sd = sd
            self.patches_uuid = None
            self.model_options = {}

        def clone(self):
            p = _Patcher(self.patches, self._sd)
            p.model_options = dict(self.model_options)
            return p

        def model_state_dict(self):
            return self._sd

        def add_patches(self, patches, strength):
            for pk, pv in patches.items():
                self.patches.setdefault(pk, []).append((strength, pv, 1.0, None, None))
            return list(patches)

    key = "diffusion_model.blocks.0.adaln_proj.linear.weight"
    bias_key = "diffusion_model.blocks.0.adaln_proj.linear.bias"
    a = torch.randn(r, d)
    b = torch.randn(out, r)
    sd = {key: torch.randn(out, k), bias_key: torch.randn(out)}
    patcher = _Patcher({key: [(0.5, _Adapter((b, a, None, None, None, None)), 1.0, None, None)]}, sd)
    out_p, stats = port_attached_patches(patcher, ctx)
    assert stats["ported"] == 1
    assert stats["keys"] == 1
    rebuilt = out_p.patches[key][-1][1]
    assert tuple(rebuilt.weights[1].shape) == (r, k)
    assert bias_key in out_p.patches
    assert torch.allclose(rebuilt.weights[1].float(), a @ v, atol=1e-4)

    # Strip mode
    out_strip, st_strip = port_attached_patches(patcher, ctx, mode="strip")
    assert st_strip["stripped"] == 1
    assert key not in out_strip.patches

    # LocON skip
    locon = _Adapter((b, a, None, torch.randn(r, r), None, None))
    _, st_locon = port_attached_patches(_Patcher({key: [(1.0, locon, 1.0, None, None)]}, sd), ctx)
    assert st_locon["ported"] == 0
    assert st_locon["unportable"] == 1

    # Upstream warning + mark
    up_patches = {}
    for i in range(10):
        up_patches[f"diffusion_model.blocks.{i}.adaln_proj.linear.weight"] = [(1.0, ("diff", (torch.randn(6, 3),)), 1.0, None, None)]
        up_patches[f"diffusion_model.blocks.{i}.adaln_proj.linear.bias"] = [(1.0, ("diff", (torch.randn(6),)), 1.0, None, None)]
    up_patcher = _Patcher(up_patches, {})
    note = upstream_adaln_fix_warning(up_patcher)
    assert "post-hoc AdaLN fix" in note
    mark_stack_adaln(up_patcher)
    assert upstream_adaln_fix_warning(up_patcher) == ""


def test_keymap_normalize_for_h3():
    model_keys = [
        "diffusion_model.blocks.0.attn.qkv_proj.weight",
        "diffusion_model.blocks.0.adaln_proj.linear.weight",
        "diffusion_model.final_layer.video_out.weight",
    ]
    index = keymap.build_module_index(model_keys)
    sd = {
        "lora_unet_blocks_0_attn_qkv_proj.lora_down.weight": torch.randn(2, 4),
        "lora_unet__blocks_0_adaln_proj_linear.lora_down.weight": torch.randn(2, 8),
        "lycoris_blocks_0_adaln_proj_linear.lora_up.weight": torch.randn(6, 2),
        "transformer.blocks.0.attn.qkv_proj.A": torch.randn(2, 4),
        "base_model.model.final_layer.video_out.B": torch.randn(4, 2),
        "blocks.0.adaln_proj.linear.alpha": torch.tensor(2.0),
        "adaln_t_table": torch.randn(8, 3),
        "lora_te_encoder_layers_0_mlp.lora_down.weight": torch.randn(2, 4),
    }
    norm, count = keymap.normalize_for_h3(sd, index)
    assert count == 3
    assert "diffusion_model.blocks.0.attn.qkv_proj.lora_down.weight" in norm
    assert "diffusion_model.blocks.0.adaln_proj.linear.lora_down.weight" in norm
    assert "diffusion_model.blocks.0.adaln_proj.linear.lora_up.weight" in norm
    assert "diffusion_model.blocks.0.attn.qkv_proj.lora_A.weight" in norm
    assert "diffusion_model.final_layer.video_out.lora_B.weight" in norm
    assert "diffusion_model.blocks.0.adaln_proj.linear.alpha" in norm
    assert "adaln_t_table" in norm
    assert "lora_te_encoder_layers_0_mlp.lora_down.weight" in norm


def test_apply_stack_end_to_end_curve_h3_no_lora_errors(tmp_path: Path):
    import comfy.model_patcher
    from safetensors.torch import save_file

    torch.manual_seed(3)
    g, k, d, r, out_dim = 16, 3, 10, 2, 12
    table = torch.randn(g, k)
    v = torch.randn(d, k)
    c = torch.randn(d)
    s_grid = c.unsqueeze(0) + table @ v.T

    w_dense = torch.randn(out_dim, d)
    b_dense = torch.randn(out_dim)
    w_curve = w_dense @ v
    b_curve = b_dense + w_dense @ c

    class _AdalnProj(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(k, out_dim, bias=True)
            with torch.no_grad():
                self.linear.weight.copy_(w_curve)
                self.linear.bias.copy_(b_curve)

    class _Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.adaln_proj = _AdalnProj()

    class _MiniMaxH3Diff(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("adaln_t_table", table.clone())
            self.blocks = nn.ModuleList([_Block()])

    class MiniMaxH3(nn.Module):
        def __init__(self):
            super().__init__()
            self.diffusion_model = _MiniMaxH3Diff()
            self.model_config = SimpleNamespace(unet_config={"image_model": "minimax_h3"})

        def model_dtype(self):
            return torch.float32

    base = MiniMaxH3()
    attach(base, {"adaln_basis": v, "adaln_mean": c})
    patcher = comfy.model_patcher.ModelPatcher(base, load_device=torch.device("cpu"), offload_device=torch.device("cpu"))

    # Save a Kohya-named dense H3 LoRA
    a = torch.randn(r, d)
    b = torch.randn(out_dim, r)
    alpha = torch.tensor(4.0)
    lora_path = tmp_path / "dense_h3.safetensors"
    save_file(
        {
            "lora_unet_blocks_0_adaln_proj_linear.lora_down.weight": a,
            "lora_unet_blocks_0_adaln_proj_linear.lora_up.weight": b,
            "lora_unet_blocks_0_adaln_proj_linear.alpha": alpha,
        },
        str(lora_path),
    )

    class _CaptureErrors(logging.Handler):
        def __init__(self):
            super().__init__(level=logging.ERROR)
            self.records = []

        def emit(self, record):
            self.records.append(record.getMessage())

    err_handler = _CaptureErrors()
    root_logger = logging.getLogger()
    root_logger.addHandler(err_handler)
    try:
        for mode in ("auto", "branch"):
            patched, report = apply_stack(
                patcher,
                [{"name": "dense_h3.safetensors", "path": str(lora_path), "strength": 0.5}],
                mode=mode,
            )
            txt = report.text()
            assert "adaLN ported x1" in txt
            # Materialize all patches to ensure zero ERROR lora logs
            patched.patch_model(device_to=torch.device("cpu"))
            with torch.no_grad():
                y_patched = patched.model.diffusion_model.blocks[0].adaln_proj.linear(table)
            patched.unpatch_model(device_to=torch.device("cpu"))
            scale = 0.5 * (float(alpha.item()) / r)
            y_expected = s_grid @ (w_dense + scale * (b @ a)).T + b_dense
            assert torch.allclose(y_patched, y_expected, atol=1e-4)

        # Without sidecars / basis: must drop cleanly with zero ERROR logs
        base_no_sidecar = MiniMaxH3()
        patcher_no_sidecar = comfy.model_patcher.ModelPatcher(
            base_no_sidecar, load_device=torch.device("cpu"), offload_device=torch.device("cpu")
        )
        patched2, report2 = apply_stack(
            patcher_no_sidecar,
            [{"name": "dense_h3.safetensors", "path": str(lora_path), "strength": 0.5}],
            mode="auto",
        )
        assert "adaLN dropped x1" in report2.text()
        patched2.patch_model(device_to=torch.device("cpu"))
        patched2.unpatch_model(device_to=torch.device("cpu"))

        assert err_handler.records == [], f"Unexpected ERROR logs: {err_handler.records}"
    finally:
        root_logger.removeHandler(err_handler)
