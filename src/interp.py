"""interp.py — Q4-Q6: port and analyze YOUR A-5 Q1 DecoderLM.

Q4  port the DecoderLM into TransformerLens, verify logit parity, compare checkpoints.
Q5  attention-head analysis: previous-token and induction scores, single-head ablation.
Q6  residual stream: logit lens and an exact direct-logit-attribution decomposition.

Conventions: X is a batch of doubled passages (B, 2P+1); the model input is X[:, :-1]
(length 2P), and input position q predicts token X[:, q+1].
"""
import math
import torch.nn as nn
import torch
import torch.nn.functional as F
from transformer_lens import HookedTransformer, HookedTransformerConfig
from transformer_lens import utils as tl_utils
from tl_analysis_support import install_analysis_support
from tl_analysis_support import logit_lens as _shared_logit_lens
from tl_analysis_support import decompose_correct_logit as _shared_decompose_correct_logit
from tl_analysis_support import summarize_dla as _shared_summarize_dla


def _z_name(layer: int) -> str:
    return tl_utils.get_act_name("z", layer)


def _pattern(cache, layer: int) -> torch.Tensor:
    return cache[f"blocks.{layer}.attn.hook_pattern"]


def _copy(dst: torch.Tensor, src: torch.Tensor):
    assert dst.shape == src.shape, f"shape mismatch {tuple(dst.shape)} vs {tuple(src.shape)}"
    dst.copy_(src.detach().to(dst.dtype).to(dst.device))


def _ffn_parts(block):
    lins = [m for m in block.ffn.modules() if isinstance(m, nn.Linear)]
    assert len(lins) == 2, "expected a 2-layer MLP (Linear -> act -> Linear)"
    act = "gelu"
    for m in block.ffn.modules():
        if isinstance(m, nn.ReLU):
            act = "relu"
        elif isinstance(m, nn.GELU) and getattr(m, "approximate", "none") == "tanh":
            act = "gelu_new"
    return lins[0], lins[1], act


def _native_attn_multiplier(attn) -> float:
    for name in ("attention_scale", "scale", "attn_scale", "softmax_scale", "scaling"):
        val = getattr(attn, name, None)
        if isinstance(val, (int, float)) or (torch.is_tensor(val) and val.numel() == 1):
            return float(val)
    return 1.0 / math.sqrt(attn.d_head)


# =========================================================================== Q4
def to_hooked(lm):
    """Return an actual TransformerLens HookedTransformer with copied A-5 Q1 weights. TODO."""
    lm = lm.eval()
    cfg = lm.cfg
    blk0 = lm.blocks[0]
    attn0 = blk0.attn
    H, KV, dh = attn0.n_heads, attn0.n_kv_heads, attn0.d_head
    d_model = lm.tok_emb.weight.shape[1]
    d_vocab = lm.tok_emb.weight.shape[0]
    use_rope = bool(getattr(attn0, "use_rope", getattr(cfg, "pos_emb_type", "sinusoidal") == "rope"))
    norm_first = bool(getattr(cfg, "norm_first", True))
    lin1, _, act_fn = _ffn_parts(blk0)
    device = lm.tok_emb.weight.device

    tl_kwargs = dict(
        d_model=d_model, d_head=dh, n_layers=len(lm.blocks), n_ctx=cfg.max_seq_len,
        n_heads=H, n_key_value_heads=KV,
        d_mlp=lin1.out_features, d_vocab=d_vocab, d_vocab_out=d_vocab,
        act_fn=act_fn, normalization_type="LN", eps=blk0.ln1.eps,
        attn_scale=1.0 / _native_attn_multiplier(attn0),
        default_prepend_bos=False, use_attn_result=True,
        device=str(device), dtype=torch.float32,
    )
    if use_rope:
        tl_kwargs.update(positional_embedding_type="rotary", rotary_dim=dh, rotary_base=10000,
                         rotary_adjacent_pairs=False)
    else:
        tl_kwargs.update(positional_embedding_type="standard")
    hm = HookedTransformer(HookedTransformerConfig(**tl_kwargs))

    def bias_or_zero(lin, shape):
        return lin.bias.detach() if getattr(lin, "bias", None) is not None else torch.zeros(shape)

    with torch.no_grad():
        _copy(hm.embed.W_E, lm.tok_emb.weight)
        if not use_rope:
            pe = getattr(lm, "pos_emb", None)
            pe = pe.weight if isinstance(pe, nn.Module) else pe
            assert pe is not None, "no positional table found on the native model"
            _copy(hm.pos_embed.W_pos, pe[: cfg.max_seq_len])

        for l, blk in enumerate(lm.blocks):
            a, ta = blk.attn, hm.blocks[l].attn
            _copy(ta.W_Q, a.q_proj.weight.view(H, dh, d_model).transpose(1, 2))
            WK = ta._W_K if hasattr(ta, "_W_K") else ta.W_K
            WV = ta._W_V if hasattr(ta, "_W_V") else ta.W_V
            _copy(WK, a.k_proj.weight.view(KV, dh, d_model).transpose(1, 2))
            _copy(WV, a.v_proj.weight.view(KV, dh, d_model).transpose(1, 2))
            _copy(ta.W_O, a.out_proj.weight.T.reshape(H, dh, d_model))
            _copy(ta.b_Q, bias_or_zero(a.q_proj, (H * dh,)).view(H, dh))
            bK = ta._b_K if hasattr(ta, "_b_K") else ta.b_K
            bV = ta._b_V if hasattr(ta, "_b_V") else ta.b_V
            _copy(bK, bias_or_zero(a.k_proj, (KV * dh,)).view(KV, dh))
            _copy(bV, bias_or_zero(a.v_proj, (KV * dh,)).view(KV, dh))
            _copy(ta.b_O, bias_or_zero(a.out_proj, (d_model,)))
            for nat, tl in ((blk.ln1, hm.blocks[l].ln1), (blk.ln2, hm.blocks[l].ln2)):
                _copy(tl.w, nat.weight)
                _copy(tl.b, nat.bias if nat.bias is not None else torch.zeros(d_model))
            f1, f2, _ = _ffn_parts(blk)
            m = hm.blocks[l].mlp
            _copy(m.W_in, f1.weight.T); _copy(m.b_in, bias_or_zero(f1, (f1.out_features,)))
            _copy(m.W_out, f2.weight.T); _copy(m.b_out, bias_or_zero(f2, (d_model,)))

        _copy(hm.ln_final.w, lm.ln_f.weight)
        _copy(hm.ln_final.b, lm.ln_f.bias if lm.ln_f.bias is not None else torch.zeros(d_model))
        head = getattr(lm, "head", None)
        W_U = head.weight if head is not None else lm.tok_emb.weight
        _copy(hm.unembed.W_U, W_U.T)
        _copy(hm.unembed.b_U, head.bias if (head is not None and head.bias is not None)
              else torch.zeros(d_vocab))

    out = install_analysis_support(hm, norm_first=norm_first)
    hm = out if isinstance(out, HookedTransformer) else hm
    return hm.eval()


def logits_match(logits_a, logits_b, atol=1e-3) -> bool:
    """True iff the two logit tensors agree elementwise within atol."""
    # TODO
    if logits_a.shape != logits_b.shape:
        return False
    diff = (logits_a.detach().float() - logits_b.detach().float()).abs()
    return bool(torch.isfinite(diff).all() and diff.max().item() <= atol)


@torch.no_grad()
def logits_and_cache(hm, X):
    """Run the hooked model on X[:, :-1] with run_with_cache; return (logits, cache)."""
    # TODO
    logits, cache = hm.run_with_cache(X[:, :-1])
    return logits, cache


@torch.no_grad()
def attention_entropy(cache, n_layers: int) -> torch.Tensor:
    """Mean entropy (nats) of each head's attention rows, averaged over the batch and over
    query positions >= 1. Clamp probabilities at 1e-12 before the log. Returns (L, H)."""
    # TODO
    rows = []
    for l in range(n_layers):
        p = _pattern(cache, l).float()
        ent = -(p * p.clamp(min=1e-12).log()).sum(-1)
        rows.append(ent[:, :, 1:].mean(dim=(0, 2)))
    return torch.stack(rows).cpu()


# =========================================================================== Q5
@torch.no_grad()
def previous_token_scores(cache, n_layers: int) -> torch.Tensor:
    """Mean attention from query q to key q-1, over all q >= 1 and the batch. Returns (L, H)."""
    # TODO
    rows = []
    for l in range(n_layers):
        d = _pattern(cache, l).diagonal(offset=-1, dim1=-2, dim2=-1)
        rows.append(d.float().mean(dim=(0, 2)))
    return torch.stack(rows).cpu()


@torch.no_grad()
def induction_scores(cache, n_layers: int, P: int) -> torch.Tensor:
    """Mean attention from each second-copy query q (input positions P+1 .. 2P-1) to key q-P
    — the token that FOLLOWED the current token's earlier occurrence. Returns (L, H)."""
    # TODO
    rows = []
    for l in range(n_layers):
        d = _pattern(cache, l).diagonal(offset=-P, dim1=-2, dim2=-1)[..., 1:P]
        rows.append(d.float().mean(dim=(0, 2)))
    return torch.stack(rows).cpu()


@torch.no_grad()
def ablate_head(hm, X, layer: int, head: int):
    """Zero-ablate one head's z activation (tl_utils.get_act_name("z", layer), shape
    (B, T, H, d_head)) with a forward hook and return the logits on X[:, :-1]."""
    # TODO
    def hook(z, hook):
        z = z.clone()
        z[:, :, head, :] = 0.0
        return z
    return hm.run_with_hooks(X[:, :-1], fwd_hooks=[(_z_name(layer), hook)])


@torch.no_grad()
def repeat_accuracy(logits, X, P: int) -> float:
    """GIVEN. Accuracy on the repeated-half targets (input positions P+1 .. 2P-1)."""
    rep = slice(P + 1, 2 * P)
    return (logits[:, rep].argmax(-1) == X[:, 1:][:, rep]).float().mean().item()


@torch.no_grad()
def shift_test(hm, X, P: int, k: int, layer: int, head: int, filler: torch.Tensor) -> dict:
    """Content or position? Insert k filler tokens between <SEP> and the second copy (dropping
    the last k tokens of the second copy so the length stays 2P+1):
        Xk = [p_0..p_{P-1}, SEP, f_0..f_{k-1}, p_0..p_{P-1-k}]
    For queries q = P+1+k .. 2P-1 (inputs that predict a copy token), the token to copy now sits
    at key q-P-k (CONTENT target) while the old fixed offset points at key q-P (OFFSET target).
    `filler` is a (B, k) tensor of token ids. Run hm on Xk[:, :-1] with a cache and return
      {"Xk": Xk, "copy_acc": accuracy on those queries,
       "attn_content": mean attention of (layer, head) to the content target,
       "attn_offset":  mean attention of (layer, head) to the offset target}.
    With k = 0 both targets coincide."""
    # TODO
    filler = filler.to(device=X.device, dtype=X.dtype).reshape(X.shape[0], k)
    Xk = torch.cat([X[:, : P + 1], filler, X[:, P + 1: 2 * P + 1 - k]], dim=1)
    assert Xk.shape == X.shape

    logits, cache = hm.run_with_cache(Xk[:, :-1],
                                      names_filter=lambda n: n == f"blocks.{layer}.attn.hook_pattern")
    q = torch.arange(P + 1 + k, 2 * P, device=X.device)
    if q.numel() == 0:
        nan = float("nan")
        return {"Xk": Xk, "copy_acc": nan, "attn_content": nan, "attn_offset": nan}

    copy_acc = (logits[:, q].argmax(-1) == Xk[:, q + 1]).float().mean().item()
    pat = _pattern(cache, layer)[:, head]
    attn_content = pat[:, q, q - P - k].float().mean().item()
    attn_offset = pat[:, q, q - P].float().mean().item()
    return {"Xk": Xk, "copy_acc": copy_acc, "attn_content": attn_content, "attn_offset": attn_offset}


@torch.no_grad()
def head_ablation_effect(hm, X, P: int) -> list:
    """For every (layer, head) in order: zero-ablate it and record the held-out
    repeated-half accuracy and its drop from the intact model. Return a list of dicts
    {"layer", "head", "acc_after", "acc_drop"}."""
    # TODO
    base = repeat_accuracy(hm(X[:, :-1]), X, P)
    out = []
    for l in range(hm.cfg.n_layers):
        for h in range(hm.cfg.n_heads):
            acc = repeat_accuracy(ablate_head(hm, X, l, h), X, P)
            out.append({"layer": l, "head": h, "acc_after": float(acc), "acc_drop": float(base - acc)})
    return out


# =========================================================================== Q6
@torch.no_grad()
def logit_lens(hm, cache, X, P: int) -> list:
    """GIVEN. Use the shared helper to decode all residual-stream depths."""
    return _shared_logit_lens(hm, cache, X, P)


@torch.no_grad()
def decompose_correct_logit(hm, cache, X) -> dict:
    """GIVEN. Use the shared exact DLA implementation for the TransformerLens port API."""
    return _shared_decompose_correct_logit(hm, cache, X)


def summarize_dla(decomp: dict, P: int) -> dict:
    """GIVEN. Mean contribution of every component over repeated-half positions."""
    return _shared_summarize_dla(decomp, P)

def _layer_norm(x, w, b, eps):
    x = x - x.mean(-1, keepdim=True)
    scale = (x.pow(2).mean(-1, keepdim=True) + eps).sqrt()
    return (x / scale) * w + b


# ---------------------------------------------------------------------- Q4
@torch.no_grad()
def block0_by_hand(model, tokens):
    """Return a dict of the seven named block-0 activations from Q4.1. TODO."""
    cfg = model.cfg
    blk = model.blocks[0]
    attn = blk.attn
    B, T = tokens.shape

    resid_pre = model.embed.W_E[tokens] + model.pos_embed.W_pos[:T].unsqueeze(0)

    x1 = _layer_norm(resid_pre, blk.ln1.w, blk.ln1.b, cfg.eps)

    W_K = attn._W_K if hasattr(attn, "_W_K") else attn.W_K
    W_V = attn._W_V if hasattr(attn, "_W_V") else attn.W_V
    b_K = attn._b_K if hasattr(attn, "_b_K") else attn.b_K
    b_V = attn._b_V if hasattr(attn, "_b_V") else attn.b_V
    n_rep = cfg.n_heads // W_K.shape[0]
    if n_rep > 1:
        W_K, W_V = W_K.repeat_interleave(n_rep, 0), W_V.repeat_interleave(n_rep, 0)
        b_K, b_V = b_K.repeat_interleave(n_rep, 0), b_V.repeat_interleave(n_rep, 0)
    q = torch.einsum("btd,hde->bthe", x1, attn.W_Q) + attn.b_Q
    k = torch.einsum("btd,hde->bthe", x1, W_K) + b_K
    v = torch.einsum("btd,hde->bthe", x1, W_V) + b_V
    attn_scale = float(getattr(attn, "attn_scale", math.sqrt(cfg.d_head)))
    scores = torch.einsum("bqhe,bkhe->bhqk", q, k) / attn_scale
    future = torch.triu(torch.ones(T, T, dtype=torch.bool, device=tokens.device), diagonal=1)
    scores = scores.masked_fill(future, float("-inf"))
    pattern = scores.softmax(dim=-1)
    z = torch.einsum("bhqk,bkhe->bqhe", pattern, v)
    attn_out = torch.einsum("bqhe,hed->bqd", z, attn.W_O) + attn.b_O

    resid_mid = resid_pre + attn_out

    x2 = _layer_norm(resid_mid, blk.ln2.w, blk.ln2.b, cfg.eps)
    pre = x2 @ blk.mlp.W_in + blk.mlp.b_in
    act = F.gelu(pre) if cfg.act_fn == "gelu" else tl_utils.gelu_new(pre)
    mlp_out = act @ blk.mlp.W_out + blk.mlp.b_out

    resid_post = resid_mid + mlp_out
    return {"resid_pre": resid_pre, "ln1.hook_normalized": x1, "attn_out": attn_out,
            "resid_mid": resid_mid, "ln2.hook_normalized": x2, "mlp_out": mlp_out,
            "resid_post": resid_post}

# ---------------------------------------------------------------------- Q5
@torch.no_grad()
def mean_ablate_head(hm, X, layer, head, mean_z):
    """Replace this head's z at every position with mean_z; return logits on X[:, :-1]. TODO."""
    def hook(z, hook):
        z = z.clone()
        z[:, :, head, :] = mean_z.to(z.device, z.dtype)
        return z
    return hm.run_with_hooks(X[:, :-1], fwd_hooks=[(_z_name(layer), hook)])

@torch.no_grad()
def patch_head_z(hm, corrupt_tokens, layer, head, clean_z):
    """Patch clean z; accept full-token or tokens[:, :-1] cache lengths and return matching logits. TODO."""
    if clean_z.dim() == 4:
        clean_z = clean_z[:, :, head, :]
    T_c = clean_z.shape[1]
    if corrupt_tokens.shape[1] == T_c:
        inp = corrupt_tokens
    elif corrupt_tokens.shape[1] - 1 == T_c:
        inp = corrupt_tokens[:, :-1]
    else:
        raise ValueError(f"clean_z length {T_c} incompatible with tokens {tuple(corrupt_tokens.shape)}")

    def hook(z, hook):
        z = z.clone()
        z[:, :, head, :] = clean_z.to(z.device, z.dtype)
        return z
    return hm.run_with_hooks(inp, fwd_hooks=[(_z_name(layer), hook)])

@torch.no_grad()
def head_patching_effect(hm, clean_tokens, corrupt_tokens, P):
    """Return normalized clean-vs-corrupt logit-margin recovery, shape (n_layers,n_heads). TODO."""
    L, H = hm.cfg.n_layers, hm.cfg.n_heads
    clean_in, corrupt_in = clean_tokens[:, :-1], corrupt_tokens[:, :-1]
    q = torch.arange(P + 1, 2 * P, device=clean_tokens.device)
    t_clean = clean_tokens[:, q + 1]
    t_corrupt = corrupt_tokens[:, q + 1]

    def D(logits):
        lg = logits[:, q].float()
        diff = lg.gather(-1, t_clean.unsqueeze(-1)) - lg.gather(-1, t_corrupt.unsqueeze(-1))
        return diff.squeeze(-1).mean(-1)

    clean_logits, clean_cache = hm.run_with_cache(clean_in, names_filter=lambda n: n.endswith("hook_z"))
    d_clean, d_corrupt = D(clean_logits), D(hm(corrupt_in))
    denom = d_clean - d_corrupt
    valid = denom.abs() >= 1e-8
    out = torch.full((L, H), float("nan"))
    if not valid.any():
        return out
    for l in range(L):
        z_all = clean_cache[_z_name(l)]
        for h in range(H):
            d_patch = D(patch_head_z(hm, corrupt_in, l, h, z_all[:, :, h, :]))
            out[l, h] = ((d_patch - d_corrupt)[valid] / denom[valid]).mean().cpu()
    return out

# ---------------------------------------------------------------------- Q6
@torch.no_grad()
def offset_score_profile(cache, layer, head):
    """Return (offsets q-k, mean finite pre-softmax scores) for one head. TODO."""
    s = cache[f"blocks.{layer}.attn.hook_attn_scores"][:, head].float()
    T = s.shape[-1]
    offsets = torch.arange(T)
    means = torch.full((T,), float("nan"))
    for o in range(T):
        d = s.diagonal(offset=-o, dim1=-2, dim2=-1)
        d = d[torch.isfinite(d)]
        if d.numel() > 0:
            means[o] = d.mean().cpu()
    return offsets, means

# Static OV matrix analysis is optional; Q6 does not require students to implement it.