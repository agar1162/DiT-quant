"""DiT phase graphs restricted to ops atlascc supports (v2 boundaries), captured with atlas-torchao's own machinery.

atlascc-20261128 refused atlas-torchao's hoisted DiT phases (policy_fx_capture_phases.py):
  step      its independent reference has no handler for aten.chunk (the adaLN 6-way split)
  modulate  build refuses the f32 exp / sin / cos of the sinusoidal timestep embedding (time_mlp[0]); the graph also
            uses repeat, repeat_interleave and stack, which atlascc's reference does not list
The v2 boundaries compute the same values with listed ops only:
  step_v2      modulation.split(hidden, dim=1) instead of .chunk(6, dim=1): the same six slices
  modulate_v2  takes time_emb = time_mlp[0](scheduler timesteps) [S, 256] as an input, precomputed on the host by
               the model's own SinusoidalPosEmb (it depends only on the fixed timesteps: a constant table, as SmolVLA's
               host time embedding); rows built with unsqueeze / expand / reshape and the layers joined with cat
Before capturing, every capture case is run through the original boundary and the v2 boundary and the outputs must be
bit-identical (torch.equal); otherwise nothing is written.

Each phase directory gets what atlas-torchao's per-phase bundles have (fx/, export/ hard links, loop_manifest.json),
then the caller runs verify_bundle.py / make_bundle_manifest.py and atlascc deploy. The loop manifest is copied with
the modulate inputs and the host time-embedding table recorded (host_time_embedding.npy + sha256).

usage (dit env, PYTHONPATH=<atlas-torchao>/src):
  capture_phases.py {modulate,step} --export-dir EXPORT --single-step-bundle SSB --loop-manifest LM --out DIR
"""
import argparse
import contextlib
import copy
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # repo root (holds the dit package)
from dit import config  # noqa: E402
config.setup_paths(atlas=True)
AT = config.ATLAS_TORCHAO / "src"
import exporter.fx_export as fx_export  # noqa: E402
import exporter.load_quantized as load_quantized  # noqa: E402
import exporter.quant_export as quant_export  # noqa: E402
import policy_fx_capture_phases as cap  # noqa: E402


# ---------------------------------------------------------------- v2 boundaries
def block_with_modulation_v2(block, x, modulation):
    """cap.block_with_modulation with split(hidden) for chunk(6): the same slices, in the same order."""
    from lerobot.policies.multi_task_dit.modeling_multi_task_dit import modulate

    hidden = modulation.shape[1] // 6
    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = modulation.split(hidden, dim=1)
    attn_input = modulate(block.norm1(x), shift_msa.unsqueeze(1), scale_msa.unsqueeze(1))
    if block.use_rope:
        attn_out = block.attn(attn_input)
    else:
        attn_out, _ = block.multihead_attn(attn_input, attn_input, attn_input)
    x = x + gate_msa.unsqueeze(1) * attn_out
    mlp_input = modulate(block.norm2(x), shift_mlp.unsqueeze(1), scale_mlp.unsqueeze(1))
    mlp_out = block.mlp(mlp_input)
    return x + gate_mlp.unsqueeze(1) * mlp_out


class DiTStepHoistedV2(torch.nn.Module):
    """cap.DiTStepHoisted with block_with_modulation_v2."""

    def __init__(self, policy):
        super().__init__()
        self.model = policy

    def forward(self, noisy_actions, modulation):
        npred = self.model.noise_predictor
        _, seq_len, _ = noisy_actions.shape
        hidden_seq = npred.input_proj(noisy_actions)
        if npred.pos_embedding is not None:
            hidden_seq = hidden_seq + npred.pos_embedding[:, :seq_len, :]
        for i, block in enumerate(npred.transformer_blocks):
            hidden_seq = block_with_modulation_v2(block, hidden_seq, modulation[i])
        return npred.output_proj(hidden_seq)


def host_time_embedding(policy, timesteps):
    """time_mlp[0] (SinusoidalPosEmb) of the scheduler timesteps: [S, 256] float32, the model's own module, on CPU."""
    pos_emb = policy.noise_predictor.time_mlp[0]
    if type(pos_emb).__name__ != "SinusoidalPosEmb":
        raise TypeError(f"time_mlp[0] is {type(pos_emb).__name__}, expected SinusoidalPosEmb")
    with torch.no_grad():
        return pos_emb(timesteps.cpu()).contiguous()


class DiTModulateV2(torch.nn.Module):
    """(conditioning_vec [B, C], time_emb [S, 256]) -> modulation [num_layers, S, B, 6 * hidden]; cap.DiTModulate's rows
    with time_mlp[0] precomputed on the host and repeat / repeat_interleave / stack replaced by expand / reshape / cat."""

    def __init__(self, policy, steps_per_call):
        super().__init__()
        self.model = policy
        self.steps_per_call = int(steps_per_call)

    def rows(self, conditioning_vec, time_emb):
        npred = self.model.noise_predictor
        n, batch = time_emb.shape[0], conditioning_vec.shape[0]
        # repeat_interleave(batch) of the timestep rows and repeat(n, 1) of the conditioning rows: row i * B + b
        t_rows = time_emb.unsqueeze(1).expand(n, batch, time_emb.shape[1]).reshape(n * batch, time_emb.shape[1])
        cond_rows = conditioning_vec.unsqueeze(0).expand(n, batch, conditioning_vec.shape[1]).reshape(
            n * batch, conditioning_vec.shape[1])
        t_feat = t_rows
        for layer in list(npred.time_mlp)[1:]:      # time_mlp without its SinusoidalPosEmb
            t_feat = layer(t_feat)
        # torch.cat promotes mixed BF16 / F32 operands to F32 implicitly; atlascc's reference admits cat of one dtype
        # only, so the promotion is written out: exact widening of the narrower operand(s) to the promoted dtype.
        common = torch.promote_types(t_feat.dtype, cond_rows.dtype)
        cond_features = torch.cat([t_feat.to(common), cond_rows.to(common)], dim=-1)
        return torch.cat([block.adaLN_modulation(cond_features).unsqueeze(0) for block in npred.transformer_blocks],
                         dim=0)

    def forward(self, conditioning_vec, time_emb):
        k = self.steps_per_call
        parts = [self.rows(conditioning_vec, time_emb[i:i + k]) for i in range(0, time_emb.shape[0], k)]
        rows = torch.cat(parts, dim=1) if len(parts) > 1 else parts[0]
        return rows.reshape(rows.shape[0], time_emb.shape[0], conditioning_vec.shape[0], rows.shape[-1])


def _text_model(policy):
    clip_text = policy.observation_encoder.text_encoder.text_encoder        # CLIPTextEncoder -> CLIPTextModel
    return clip_text.text_model if hasattr(clip_text, "text_model") else clip_text


def host_encode_inputs(policy, state, images, input_ids, attention_mask):
    """The host half of encode_v2, using the model's own code: (state, images_pre, input_ids, text_mask, eos_index).
      images_pre  ObservationEncoder._apply_preprocessing of the (b s n) image stack: Resize(antialias) + CenterCrop
                  in eval mode (the 512 -> 256 -> 224 path), reshaped back to [b, s, n, c, 224, 224]
      text_mask   transformers' create_causal_mask(config, inputs_embeds, attention_mask) of CLIPTextTransformer.forward
      eos_index   the pooled position CLIPTextTransformer.forward selects (its own argmax rule), int64 [b]"""
    import einops
    from transformers.masking_utils import create_causal_mask

    enc = policy.observation_encoder
    b, s = state.shape[:2]
    imgs = images.unsqueeze(1) if images.dim() == 5 else images
    n = imgs.shape[2]
    flat = einops.rearrange(imgs, "b s n c h w -> (b s n) c h w")
    with torch.no_grad():
        pre = enc._apply_preprocessing(flat)
        images_pre = einops.rearrange(pre, "(b s n) c h w -> b s n c h w", b=b, s=s, n=n).contiguous()
        tm = _text_model(policy)
        ids = input_ids.view(-1, input_ids.shape[-1])
        emb = tm.embeddings(input_ids=ids)
        text_mask = create_causal_mask(config=tm.config, inputs_embeds=emb, attention_mask=attention_mask,
                                       past_key_values=None)
        if tm.eos_token_id == 2:
            eos_index = ids.to(dtype=torch.int).argmax(dim=-1)
        else:
            eos_index = (ids.to(dtype=torch.int) == tm.eos_token_id).int().argmax(dim=-1)
        # atlascc admits gathers only at compile-time-constant indices: the token lookup (indices = the instruction's
        # token ids) and the EOS selection (index = eos_index) are run-time gathers. The host does the token lookup
        # (a pure table read of the checkpoint's token_embedding, exact) and passes a one-hot EOS row instead of an
        # index; the graph selects with a multiply by one / zero and a sum, which reproduces the selected row exactly.
        token_embeds = tm.embeddings.token_embedding(ids)
        eos_onehot = torch.nn.functional.one_hot(eos_index.to(torch.int64), ids.shape[-1]).to(emb.dtype)
    return state, images_pre, token_embeds, text_mask, eos_onehot


HOST_PATCH_EMBED = False   # --host-patch-embed: the CLIP patch-embedding Conv2d runs on the host (opt-in)


def _check_positions(embeddings):
    """CLIP's position_ids buffer must be exactly 0, 1, ..., N-1 for _positions' slice to equal the lookup (checked once,
    eagerly, when the boundary is built; a data-dependent check cannot be traced)."""
    ids = embeddings.position_ids.reshape(-1).cpu()
    if not torch.equal(ids, torch.arange(ids.numel())):
        raise ValueError("CLIP position_ids are not 0..N-1; the slice form would differ")


def _positions(embeddings, emb_len):
    """position_embedding(position_ids[:, :emb_len]) for CLIP's constant position_ids = 0, 1, ..., emb_len - 1: the
    first emb_len rows of the table, in order. atlascc-20261128 admits embedding_lookup only on another policy path;
    a slice of the weight is the same values without a gather (_check_positions verified the ids)."""
    return embeddings.position_embedding.weight[:emb_len].unsqueeze(0)


def host_patch_embed(policy, images_pre):
    """CLIPVisionEmbeddings' patch step on the host: the checkpoint's own patch_embedding Conv2d (kept BF16 by the
    export's keep_bf16:rule=input_conv; its policy status is `host`), then flatten(2).transpose(1, 2), exactly as
    CLIPVisionEmbeddings.forward computes patch_embeds. atlascc-20261128 declares no convolution operation at all."""
    import einops
    vm = policy.observation_encoder.vision_encoder.model
    vm = getattr(vm, "vision_model", vm)
    b, s, n = images_pre.shape[:3]
    flat = einops.rearrange(images_pre, "b s n c h w -> (b s n) c h w")
    with torch.no_grad():
        conv = vm.embeddings.patch_embedding
        patches = conv(flat.to(dtype=conv.weight.dtype))
        return patches.flatten(2).transpose(1, 2).contiguous()      # [(b s n), 196, 768]


class DiTEncodeV2(torch.nn.Module):
    """(state, images_pre, input_ids, text_mask, eos_index) -> conditioning_vec: ObservationEncoder.encode with the image
    resize / crop, the causal text mask and the EOS argmax supplied by the host (host_encode_inputs); the CLIP towers,
    embeddings, projection and the feature concatenation are unchanged and stay in the graph. With HOST_PATCH_EMBED the
    second input is the host's patch embeddings [(b s n), 196, 768] instead of the images."""

    def __init__(self, policy):
        super().__init__()
        self.model = policy
        enc = policy.observation_encoder
        vm = getattr(enc.vision_encoder.model, "vision_model", enc.vision_encoder.model)
        _check_positions(vm.embeddings)
        _check_positions(_text_model(policy).embeddings)

    def forward(self, state, images_pre, token_embeds, text_mask, eos_onehot):
        import einops

        enc = self.model.observation_encoder
        if enc.config.use_separate_rgb_encoder_per_camera:
            raise NotImplementedError("encode_v2 covers the shared vision encoder only")
        b, s = state.shape[:2]
        feats = [state]
        # CLIPVisionEncoder.forward = CLIPVisionModel(...).last_hidden_state[:, 0]. CLIPVisionModel also computes
        # post_layernorm(last_hidden_state[:, 0]) as pooler_output, which the DiT never reads; atlascc's capture drops
        # that dead branch and then refuses the missing correspondence. The live path is called directly instead.
        vm = enc.vision_encoder.model
        vm = getattr(vm, "vision_model", vm)
        if HOST_PATCH_EMBED:
            patch_embeds = images_pre                         # [(b s n), 196, 768] from host_patch_embed
            n = patch_embeds.shape[0] // (b * s)
            e = vm.embeddings
            class_embeds = e.class_embedding.expand(patch_embeds.shape[0], 1, -1)
            emb = torch.cat([class_embeds, patch_embeds], dim=1) + _positions(e, emb_len=patch_embeds.shape[1] + 1)
        else:
            n = images_pre.shape[2]
            emb = vm.embeddings(einops.rearrange(images_pre, "b s n c h w -> (b s n) c h w"))
        hidden = vm.pre_layrnorm(emb)
        cls = vm.encoder(inputs_embeds=hidden).last_hidden_state[:, 0]
        visual = cls.reshape(cls.shape[0], cls.shape[1], 1, 1).flatten(start_dim=1)
        feats.append(einops.rearrange(visual, "(b s n) f -> b s (n f)", b=b, s=s, n=n))
        tm = _text_model(self.model)
        seq = token_embeds.shape[1]
        # CLIPTextEmbeddings.forward with the token lookup done on the host: inputs_embeds + position_embedding
        hidden = token_embeds + _positions(tm.embeddings, emb_len=seq)
        hidden = tm.encoder(inputs_embeds=hidden, attention_mask=text_mask, is_causal=True).last_hidden_state
        hidden = tm.final_layer_norm(hidden)
        # pooled = hidden[b, eos_index[b]] as sum_i hidden[:, i] * onehot[:, i], unrolled into constant-index selects,
        # elementwise multiplies and adds (atlascc refused both the run-time gather and a linalg.reduce sum); with one
        # 1 and zeros elsewhere every product is exact and adding the zero products leaves the selected row unchanged
        pooled = None
        for i in range(seq):
            term = hidden[:, i, :] * eos_onehot[:, i:i + 1]
            pooled = term if pooled is None else pooled + term
        text = enc.text_encoder.projection(pooled)
        feats.append(text.unsqueeze(1).expand(-1, s, -1))
        return torch.cat(feats, dim=-1).flatten(start_dim=1)


# ---------------------------------------------------------------- encode split per image (atlascc's 1M-instruction bound)
def _mlp_bounds(n_tok, chunks, layer_idx, distinct):
    """Token-chunk bounds of one layer's MLP. distinct: two chunks whose sizes differ in every layer (n//2 - i and the
    rest), so no two layers' QuickGELU `1.702 *` splats share a shape. atlascc merges identical F32 splat constants
    across layers, and its reference then refuses every later layer's multiply ("selected promoted scalar arithmetic
    edges differ from source operands"). The MLP is per token, so any bounds give the same values."""
    if distinct:
        cut = n_tok // 2 - layer_idx
        assert 0 < cut < n_tok
        return [0, cut, n_tok]
    return [(i * n_tok) // chunks for i in range(chunks)] + [n_tok]


# Per-layer fold of the vision QuickGELU: [1, n, 3072] viewed as [1, n * f, 3072 / f] (last dim a multiple of 32).
_VISION_GELU_FOLDS = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 96)


def _quick_gelu_mlp(mlp, x, fold):
    """CLIPMLP (fc1, QuickGELU x * sigmoid(1.702 x), fc2) with the activation on a reshaped view [1, n * fold, d / fold].
    The activation is pointwise, so the view changes no value; it gives each layer's `1.702 *` splat its own shape
    (atlascc merges identical splats across layers and its reference then refuses the later layers)."""
    y = mlp.fc1(x)
    shape = y.shape
    v = y.reshape(shape[0], shape[1] * fold, shape[2] // fold)
    v = v * torch.sigmoid(1.702 * v)
    return mlp.fc2(v.reshape(shape))


class DiTEncodeVision(torch.nn.Module):
    """One image: patch_embeds [1, 196, 768] (host_patch_embed) -> its CLS feature [1, 768]. The CLIP vision tower
    treats the images of a batch independently, so 4 calls of this equal the batched tower row for row."""

    def __init__(self, policy):
        super().__init__()
        self.model = policy
        vm = getattr(policy.observation_encoder.vision_encoder.model, "vision_model",
                     policy.observation_encoder.vision_encoder.model)
        _check_positions(vm.embeddings)

    mlp_row_chunks = 1     # >1: each layer's MLP runs on that many contiguous token chunks (atlascc's 1M-instruction bound)
    distinct_chunks = False  # True: 2 chunks with a different size in every layer (_mlp_bounds)

    def forward(self, patch_embeds):
        vm = self.model.observation_encoder.vision_encoder.model
        vm = getattr(vm, "vision_model", vm)
        e = vm.embeddings
        class_embeds = e.class_embedding.expand(patch_embeds.shape[0], 1, -1)
        emb = torch.cat([class_embeds, patch_embeds], dim=1) + _positions(e, emb_len=patch_embeds.shape[1] + 1)
        h = vm.pre_layrnorm(emb)
        if self.mlp_row_chunks == 1 and not self.distinct_chunks:
            return vm.encoder(inputs_embeds=h).last_hidden_state[:, 0]
        # CLIPEncoderLayer.forward with the MLP applied to token chunks: the MLP is per token (Linear, activation,
        # Linear), so chunking rows changes no value as long as each Linear's activation quantization is per row;
        # the bit-identical check against the original encode decides.
        n_tok = int(h.shape[1])       # static Python ints (traceable chunk bounds)
        for li, layer in enumerate(vm.encoder.layers):
            # vision: equal chunks (uneven row counts change CPU matmul rounding); distinct shapes come from the fold
            bounds = _mlp_bounds(n_tok, max(self.mlp_row_chunks, 1), li, False)
            residual = h
            a, _ = layer.self_attn(hidden_states=layer.layer_norm1(h), attention_mask=None)
            h = residual + a
            residual = h
            x = layer.layer_norm2(h)
            if self.distinct_chunks:
                m = torch.cat([_quick_gelu_mlp(layer.mlp, x[:, bounds[i]:bounds[i + 1]], _VISION_GELU_FOLDS[li])
                               for i in range(len(bounds) - 1)], dim=1)
            else:
                m = torch.cat([layer.mlp(x[:, bounds[i]:bounds[i + 1]]) for i in range(len(bounds) - 1)], dim=1)
            h = residual + m
        return h[:, 0]


class DiTEncodeText(torch.nn.Module):
    """(token_embeds, text_mask, eos_onehot) -> the projected text feature [1, hidden]; DiTEncodeV2's text half."""

    def __init__(self, policy):
        super().__init__()
        self.model = policy
        _check_positions(_text_model(policy).embeddings)

    gelu_clamp = None    # float: quick_gelu's sigmoid input clamped below at 1.702 * gelu_clamp (VPU operand domain)
    distinct_chunks = False  # True: each layer's MLP on 2 token chunks of a different size per layer (_mlp_bounds)
    gelu_promoted = False    # True: QuickGELU's x * sigmoid(1.702 x) multiply in F32, rounded once (no clamp)

    def forward(self, token_embeds, text_mask, eos_onehot):
        tm = _text_model(self.model)
        seq = token_embeds.shape[1]
        hidden = token_embeds + _positions(tm.embeddings, emb_len=seq)
        if self.gelu_clamp is None and not self.distinct_chunks and not self.gelu_promoted:
            hidden = tm.encoder(inputs_embeds=hidden, attention_mask=text_mask, is_causal=True).last_hidden_state
        else:
            # CLIPEncoderLayer.forward with QuickGELU as x * sigmoid(1.702 * max(x, c)): atlascc places the multiply on
            # the VPU, whose operands must lie in the admitted BF16 code domain (0 or 0x2000..0x5f00); sigmoid of
            # 1.702 * x for x below about -25.6 falls under 0x2000. Clamping the sigmoid's input keeps it in domain;
            # those products are ~1e-17 instead of ~1e-20, below what the next FP8 activation quantization keeps.
            # The equivalence check against the original encode decides whether the output is unchanged.
            def mlp(layer, x):
                x = layer.mlp.fc1(x)
                if self.gelu_promoted:
                    # x * s with s = sigmoid(1.702 x) taken in F32 and rounded once to BF16: the BF16 x BF16 product is
                    # exact in F32, so this is bit-identical to the BF16 multiply. atlascc lowers it as widen (any
                    # BF16 pattern) + host F32 multiply + narrow, so the tiny s values (below the VPU's admitted
                    # 0x2000 operand domain when 1.702 x < about -43) never become VPU operands. No clamp.
                    x = (x * torch.sigmoid(1.702 * x).float()).to(torch.bfloat16)
                elif self.gelu_clamp is None:
                    x = x * torch.sigmoid(1.702 * x)
                else:
                    x = x * torch.sigmoid(1.702 * torch.clamp(x, min=self.gelu_clamp))
                return layer.mlp.fc2(x)

            n_tok = int(hidden.shape[1])
            for li, layer in enumerate(tm.encoder.layers):
                residual = hidden
                a, _ = layer.self_attn(hidden_states=layer.layer_norm1(hidden), attention_mask=text_mask,
                                       is_causal=True)
                hidden = residual + a
                residual = hidden
                x = layer.layer_norm2(hidden)
                if self.distinct_chunks:
                    b = _mlp_bounds(n_tok, 2, li, True)
                    m = torch.cat([mlp(layer, x[:, b[i]:b[i + 1]]) for i in range(len(b) - 1)], dim=1)
                else:
                    m = mlp(layer, x)
                hidden = residual + m
        hidden = tm.final_layer_norm(hidden)
        pooled = None
        for i in range(seq):
            term = hidden[:, i, :] * eos_onehot[:, i:i + 1]
            pooled = term if pooled is None else pooled + term
        return self.model.observation_encoder.text_encoder.projection(pooled)


def host_combine(state, cls_features, text_feature):
    """ObservationEncoder.encode's concatenation on the host: [state, the (b s n) CLS features as b s (n f), the text
    feature repeated over s] along the last axis, flattened. Pure copies and torch.cat's dtype promotion (exact)."""
    import einops
    b, s = state.shape[:2]
    n = cls_features.shape[0] // (b * s)
    img = einops.rearrange(cls_features, "(b s n) f -> b s (n f)", b=b, s=s, n=n)
    text = text_feature.unsqueeze(1).expand(-1, s, -1)
    return torch.cat([state, img, text], dim=-1).flatten(start_dim=1)


def split_encode(policy, state, images, input_ids, attention_mask, vision=None, text=None):
    """conditioning_vec via the split phases: host preprocessing + patch conv, `vision` once per image, `text` once,
    host_combine. `vision` / `text` default to the eager boundaries (the chip executor's phases are passed in)."""
    vision = vision or DiTEncodeVision(policy).eval()
    text = text or DiTEncodeText(policy).eval()
    st, images_pre, token_embeds, text_mask, eos_onehot = host_encode_inputs(policy, state, images, input_ids,
                                                                            attention_mask)
    patches = host_patch_embed(policy, images_pre)
    with torch.no_grad():
        cls = torch.cat([vision(patches[i:i + 1]) for i in range(patches.shape[0])], dim=0)
        tf = text(token_embeds, text_mask, eos_onehot)
    return host_combine(st, cls, tf)


# ---------------------------------------------------------------- driver
@contextlib.contextmanager
def rowwise_linear():
    """torch.nn.functional.linear computed one row at a time (a separate 1 x K @ K x N call per row, so every row's
    summation is the same however the rows are grouped). Used only inside the equivalence check (--rowwise-check)."""
    F = torch.nn.functional
    original = F.linear

    def linear(x, w, b=None):
        # one call per output row (M = 1): torch.matmul would fold [.., 1, K] @ [K, N] back into one M x K GEMM
        xf = x.reshape(-1, x.shape[-1])
        y = torch.cat([original(xf[i:i + 1], w) for i in range(xf.shape[0])]).reshape(*x.shape[:-1], w.shape[0])
        return y + b if b is not None else y

    F.linear = linear
    try:
        yield
    finally:
        F.linear = original


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("phase", choices=("encode", "encode_vision", "encode_text", "modulate", "step"))
    ap.add_argument("--export-dir", required=True)
    ap.add_argument("--single-step-bundle", required=True)
    ap.add_argument("--loop-manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--rowwise-check", action="store_true",
                    help="run the split-vs-original equivalence check with every F.linear computed one output row at "
                         "a time (both sides): the CPU BLAS's row-count-dependent summation order can then not differ "
                         "between a split and an unsplit layer, so only a real arithmetic difference fails the check. "
                         "The captured graphs are unaffected.")
    ap.add_argument("--check-only", action="store_true", help="run the equivalence check, capture nothing")
    ap.add_argument("--text-gelu-promoted", action="store_true",
                    help="text QuickGELU multiply as BF16 x F32 rounded once (exact; replaces --text-gelu-clamp)")
    ap.add_argument("--distinct-mlp-chunks", action="store_true",
                    help="vision and text MLPs on 2 token chunks whose sizes differ per layer (atlascc splat merging)")
    ap.add_argument("--vision-mlp-chunks", type=int, default=1,
                    help="encode_vision: run each layer's MLP on this many token chunks (atlascc instruction bound)")
    ap.add_argument("--text-gelu-clamp", type=float, default=None,
                    help="encode_text: QuickGELU sigmoid input clamped at 1.702 * this (VPU operand domain), e.g. -25")
    ap.add_argument("--host-patch-embed", action="store_true",
                    help="encode: the CLIP patch-embedding Conv2d on the host (atlascc has no convolution)")
    a = ap.parse_args(argv)
    global HOST_PATCH_EMBED
    HOST_PATCH_EMBED = a.host_patch_embed
    DiTEncodeVision.mlp_row_chunks = a.vision_mlp_chunks
    DiTEncodeText.gelu_clamp = a.text_gelu_clamp
    DiTEncodeVision.distinct_chunks = DiTEncodeText.distinct_chunks = a.distinct_mlp_chunks
    DiTEncodeText.gelu_promoted = a.text_gelu_promoted
    export_dir, out, lm_path = Path(a.export_dir), Path(a.out), Path(a.loop_manifest)
    if out.exists() and not a.check_only:
        raise SystemExit(f"output exists, refusing to overwrite: {out}")
    _, policy_json, manifest = load_quantized.read_export(export_dir)
    policy, cfg = cap.load_dit(export_dir, a.device)
    policy.eval()
    lm = json.loads(lm_path.read_text())
    if "modulate" not in lm["graphs"]:
        raise SystemExit("the loop manifest has no modulate graph (hoisted layout required)")
    full_cases, _ = cap.fixture_cases(a.single_step_bundle, a.device)
    k = int(lm["graphs"]["modulate"]["steps_per_call"])
    ts = cap.manifest_timesteps(lm)
    time_emb = host_time_embedding(policy, ts).to(a.device)

    # original and v2 cases / boundaries
    orig_cases = cap.phase_cases("encode" if a.phase.startswith("encode") else a.phase, policy, full_cases, lm)
    if a.phase in ("encode_vision", "encode_text"):
        # the split is checked as a whole: host preprocessing + patch conv + 4 x vision + text + host_combine against
        # the original encode boundary, on every case
        enc0 = cap.DiTEncode(policy).eval()
        with torch.no_grad(), (rowwise_linear() if a.rowwise_check else contextlib.nullcontext()):
            for i, c in enumerate(orig_cases):
                o, v = enc0(*c), split_encode(policy, *c)
                same = o.shape == v.shape and o.dtype == v.dtype and torch.equal(o, v)
                print(f"equivalence case {i}: original encode {tuple(o.shape)} {o.dtype} vs split (host + 4 x vision + "
                      f"text + host_combine) {tuple(v.shape)} {v.dtype}: {'bit-identical' if same else 'DIFFERENT'}",
                      flush=True)
                if not same:
                    raise SystemExit(f"split encode differs from the original boundary on case {i}; nothing written")
        if a.check_only:
            return 0
        prepared = [host_encode_inputs(policy, *c) for c in orig_cases]
        if a.phase == "encode_vision":
            v2 = DiTEncodeVision(policy).eval()
            # one image per capture case (the first image of each case: distinct inputs)
            v2_cases = [(host_patch_embed(policy, p[1])[0:1].contiguous(),) for p in prepared]
        else:
            v2 = DiTEncodeText(policy).eval()
            v2_cases = [(p[2], p[3], p[4]) for p in prepared]
        orig = None
    elif a.phase == "encode":
        orig, v2 = cap.DiTEncode(policy).eval(), DiTEncodeV2(policy).eval()
        v2_cases = [host_encode_inputs(policy, *c) for c in orig_cases]
        if HOST_PATCH_EMBED:
            v2_cases = [(c[0], host_patch_embed(policy, c[1])) + tuple(c[2:]) for c in v2_cases]
    elif a.phase == "modulate":
        cap.check_hoist_rules(policy_json, lm["graphs"]["modulate"]["hoisted_sites"], k)
        orig, v2 = cap.DiTModulate(policy, k).eval(), DiTModulateV2(policy, k).eval()
        v2_cases = [(cond, time_emb.clone()) for cond, _ in orig_cases]
    else:
        orig, v2 = cap.DiTStepHoisted(policy).eval(), DiTStepHoistedV2(policy).eval()
        v2_cases = orig_cases
    with torch.no_grad():
        for i, (oc, vc) in enumerate(zip(orig_cases, v2_cases) if orig is not None else []):
            o, v = orig(*oc), v2(*vc)
            same = o.shape == v.shape and o.dtype == v.dtype and torch.equal(o, v)
            print(f"equivalence case {i}: original {tuple(o.shape)} {o.dtype} vs v2 {tuple(v.shape)} {v.dtype}: "
                  f"{'bit-identical' if same else 'DIFFERENT'}", flush=True)
            if not same:
                raise SystemExit(f"v2 {a.phase} differs from the original boundary on case {i}; nothing written")
    if a.check_only:
        return 0

    out.mkdir(parents=True)
    lm2 = copy.deepcopy(lm)
    lm2["v2_boundaries"] = {
        "driver": str(Path(__file__).resolve()), "driver_sha256": sha(Path(__file__).resolve()),
        "step": "modulation.split(hidden, dim=1) for chunk(6, dim=1)",
        "modulate": "input time_emb = time_mlp[0](scheduler.timesteps) [S, 256] float32 precomputed on the host "
                    "(host_time_embedding.npy); repeat / repeat_interleave / stack -> expand / reshape / cat",
        "equivalence": "bit-identical to policy_fx_capture_phases.DiTModulate / DiTStepHoisted on every capture case"}
    lm2["v2_boundaries"]["encode"] = (
        "inputs (state, images_pre, token_embeds, text_mask, eos_onehot): the host runs the encoder's own image "
        "Resize + CenterCrop, the token-embedding lookup, transformers' create_causal_mask and the EOS argmax as a "
        "one-hot row (host_encode_inputs); the graph selects the EOS row by multiply + sum")
    if a.phase == "encode":
        c0 = v2_cases[0]
        lm2["graphs"]["encode"]["inputs"] = {
            name: {"shape": list(t.shape), "dtype": str(t.dtype).removeprefix("torch.")}
            for name, t in zip(("state", "images_pre", "token_embeds", "text_mask", "eos_onehot"), c0)}
        lm2["graphs"]["encode"]["host_preprocessing"] = lm2["v2_boundaries"]["encode"]
    if a.phase in ("encode_vision", "encode_text"):
        names = ("patch_embeds",) if a.phase == "encode_vision" else ("token_embeds", "text_mask", "eos_onehot")
        lm2["graphs"][a.phase] = {
            "calls_per_action_chunk": 4 if a.phase == "encode_vision" else 1,
            "inputs": {n_: {"shape": list(t.shape), "dtype": str(t.dtype).removeprefix("torch.")}
                       for n_, t in zip(names, v2_cases[0])},
            "replaces": "encode (split: atlascc's physical instruction bound refused the 4-image batched encode)",
            "host": "host_encode_inputs + host_patch_embed before; host_combine after (capture_phases.py)",
            "equivalence": "host + 4 x encode_vision + encode_text + host_combine is bit-identical to the original "
                           "encode boundary on every capture case"}
    np.save(out / "host_time_embedding.npy", time_emb.cpu().float().numpy())   # exact: every bf16 value is an f32 value
    lm2["graphs"]["modulate"]["inputs"] = {
        "conditioning_vec": lm["graphs"]["modulate"]["inputs"]["conditioning_vec"],
        "time_emb": {"shape": list(time_emb.shape), "dtype": str(time_emb.dtype).removeprefix("torch."),
                     "values": "host_time_embedding.npy (stored as float32, cast back to the dtype above) = "
                               "time_mlp[0](scheduler.timesteps), constant per checkpoint",
                     "sha256": sha(out / "host_time_embedding.npy")}}
    (out / "loop_manifest.json").write_text(json.dumps(lm2, indent=2))
    fx_export.link_export(export_dir, out / "export")
    import dataclasses
    report = fx_export.capture_fx(
        v2, v2_cases, out / "fx", policy=policy_json, strict=True, native_fp8="uint8",
        provenance={"export_dir": str(export_dir.resolve()),
                    "export_manifest_sha256": quant_export.sha256_file(export_dir / "manifest.json"),
                    "export_provenance": manifest.get("provenance", {}), "export_recipe": manifest.get("recipe", {}),
                    "architecture_locator": (manifest.get("model") or {}).get("id"),
                    "boundary": f"dit_{a.phase}_v2", "phase": a.phase, "boundary_driver": str(Path(__file__).resolve()),
                    "boundary_driver_sha256": sha(Path(__file__).resolve()),
                    "boundary_note": "per-phase boundary, v2 (atlascc-supported ops); the host owns the denoising loop",
                    "layout": lm.get("layout", "hoisted"),
                    "loop_manifest": {"file": "../loop_manifest.json", "copy_in_bundle_dir": "loop_manifest.json",
                                      "sha256": sha(out / "loop_manifest.json"),
                                      "denoising_steps": lm["denoising_steps"],
                                      "calls_per_action_chunk": lm2["graphs"][a.phase]["calls_per_action_chunk"]},
                    "boundary_inputs": list(lm2["graphs"][a.phase]["inputs"]),
                    "capture_cases_from": str(Path(a.single_step_bundle) / "fx" / "fixtures.safetensors"),
                    "config_sha256": hashlib.sha256(json.dumps(dataclasses.asdict(cfg), sort_keys=True, default=str)
                                                    .encode()).hexdigest(),
                    "capture_source": fx_export._capture_source(), "seed": 0})
    print(json.dumps(report, indent=2)[:3000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
