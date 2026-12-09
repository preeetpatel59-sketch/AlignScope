"""grokking.py — Q1: grokking on Harry Potter text.

Part A: plain next-character LM on a tiny HP subset -> memorisation without generalisation.
Part B: next-character LM on HP passages shown twice ([p ; <SEP> ; p]). The repeated half
        can be predicted by memorising the training passages OR by a general copy rule.
        With a small training set, scaled-up init and weight decay, the model memorises
        first and generalises much later: grokking.

Implement the four TODO functions. The training loops and `grokking_gap` are given.
"""
import copy
import torch
import torch.nn.functional as F


# ----------------------------------------------------------------------------- data
def make_repeated_passages(ids: torch.Tensor, n: int, passage_len: int, sep_id: int,
                           generator: torch.Generator) -> torch.Tensor:
    """Sample n random contiguous passages of `passage_len` characters from the 1-D id tensor
    `ids` (use torch.randperm(..., generator=generator) for the start offsets) and return them
    doubled with a separator: shape (n, 2*passage_len + 1), each row
    [p_0 .. p_{P-1}, sep_id, p_0 .. p_{P-1}]."""
    # TODO
    ids = ids.reshape(-1).long()
    P = passage_len
    n_starts = ids.numel() - P
    assert n <= n_starts, f"cannot draw {n} distinct passages from {n_starts} start offsets"

    starts = torch.randperm(n_starts, generator=generator)[:n]

    offsets = torch.arange(P)
    passages = ids[starts.unsqueeze(1) + offsets.unsqueeze(0)]

    sep = torch.full((n, 1), sep_id, dtype=passages.dtype)
    return torch.cat([passages, sep, passages], dim=1)


# ----------------------------------------------------------------------------- init
@torch.no_grad()
def scale_init_(model, alpha: float):
    """Omnigrok-style initialisation (Liu et al., 2023): multiply every parameter EXCEPT the
    LayerNorm weights/biases (names containing '.ln' or starting with 'ln_') by `alpha`, in
    place. Return the model."""
    # TODO
    for name, p in model.named_parameters():
        is_layernorm = (".ln" in name) or name.startswith("ln_")
        if not is_layernorm:
            p.mul_(alpha)
    return model


def _token_metrics(logits: torch.Tensor, targets: torch.Tensor):
    V = logits.size(-1)
    loss = F.cross_entropy(logits.reshape(-1, V).float(), targets.reshape(-1))
    acc = (logits.argmax(-1) == targets).float().mean()
    return acc.item(), loss.item()


# ----------------------------------------------------------------------------- metrics
@torch.no_grad()
def evaluate_lm(model, X: torch.Tensor) -> dict:
    """Plain next-token metrics over every position of windows X (B, T+1):
    inputs X[:, :-1], targets X[:, 1:]. Return {"acc": float, "loss": float}."""
    # TODO
    logits = model(X[:, :-1])
    acc, loss = _token_metrics(logits, X[:, 1:])
    return {"acc": acc, "loss": loss}


@torch.no_grad()
def evaluate_repeat(model, X: torch.Tensor, P: int) -> dict:
    """Metrics on doubled passages X (B, 2P+1). Inputs X[:, :-1], targets X[:, 1:].
      * acc_first   : accuracy on target indices 0 .. P-2    (copy 1, not copyable)
      * acc_repeat  : accuracy on target indices P+1 .. 2P-1 (copy 2, copyable)
      * loss_repeat : cross-entropy on the repeated-half targets
    Return {"acc_first", "acc_repeat", "loss_repeat"} as floats."""
    # TODO
    logits = model(X[:, :-1])
    targets = X[:, 1:]

    first = slice(0, P - 1)
    rep = slice(P + 1, 2 * P)

    acc_first, _ = _token_metrics(logits[:, first], targets[:, first])
    acc_repeat, loss_repeat = _token_metrics(logits[:, rep], targets[:, rep])
    return {"acc_first": acc_first, "acc_repeat": acc_repeat, "loss_repeat": loss_repeat}


# ----------------------------------------------------------------------------- training (GIVEN)
def train_plain_lm(model, Xtr, Xte, steps=3000, lr=1e-3, weight_decay=1.0,
                   log_every=100, device="cpu", verbose=True):
    """Part A. Full-batch AdamW next-token training on windows. Returns history."""
    model.to(device); Xtr, Xte = Xtr.to(device), Xte.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay, betas=(0.9, 0.98))
    hist = {"step": [], "train_acc": [], "test_acc": [], "train_loss": [], "test_loss": []}
    for step in range(steps + 1):
        if step % log_every == 0:
            model.eval()
            tr, te = evaluate_lm(model, Xtr), evaluate_lm(model, Xte)
            hist["step"].append(step)
            hist["train_acc"].append(tr["acc"]); hist["test_acc"].append(te["acc"])
            hist["train_loss"].append(tr["loss"]); hist["test_loss"].append(te["loss"])
            if verbose and step % (log_every * 10) == 0:
                print(f"step {step:6d} | train acc {tr['acc']:.3f} loss {tr['loss']:.3f} | "
                      f"held-out acc {te['acc']:.3f} loss {te['loss']:.3f}")
            model.train()
        logits = model(Xtr[:, :-1])
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), Xtr[:, 1:].reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    return hist


def train_grokking(model, Xtr, Xte, P, steps=5000, lr=1e-3, weight_decay=1.0,
                   log_every=100, device="cpu", mem_thresh=0.9, verbose=True):
    """Part B. Full-batch AdamW on doubled passages. Logs train/held-out acc_first,
    acc_repeat and the parameter norm, and snapshots the model the FIRST time the training
    repeated-half accuracy reaches `mem_thresh` (the memorised, pre-grok model).
    Returns (history, memorised_state_dict or None)."""
    model.to(device); Xtr, Xte = Xtr.to(device), Xte.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay, betas=(0.9, 0.98))
    keys = ["train_acc_first", "train_acc_repeat", "test_acc_first", "test_acc_repeat",
            "test_loss_repeat", "param_norm"]
    hist = {"step": []} | {k: [] for k in keys}
    mem_state = None
    for step in range(steps + 1):
        if step % log_every == 0:
            model.eval()
            tr, te = evaluate_repeat(model, Xtr, P), evaluate_repeat(model, Xte, P)
            norm = torch.sqrt(sum((p.detach() ** 2).sum() for p in model.parameters())).item()
            hist["step"].append(step)
            hist["train_acc_first"].append(tr["acc_first"]); hist["train_acc_repeat"].append(tr["acc_repeat"])
            hist["test_acc_first"].append(te["acc_first"]); hist["test_acc_repeat"].append(te["acc_repeat"])
            hist["test_loss_repeat"].append(te["loss_repeat"]); hist["param_norm"].append(norm)
            if mem_state is None and tr["acc_repeat"] >= mem_thresh:
                mem_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                mem_state["__step__"] = step
            if verbose and step % (log_every * 5) == 0:
                print(f"step {step:6d} | train first {tr['acc_first']:.3f} repeat {tr['acc_repeat']:.3f} | "
                      f"held-out first {te['acc_first']:.3f} repeat {te['acc_repeat']:.3f} | norm {norm:.1f}")
            model.train()
        logits = model(Xtr[:, :-1])
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), Xtr[:, 1:].reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    return hist, mem_state


def grokking_gap(history, mem_key="train_acc_repeat", gen_key="test_acc_repeat",
                 mem_thresh=0.9, gen_thresh=0.8) -> dict:
    """GIVEN. memorised_step = first step history[mem_key] >= mem_thresh,
    grokked_step = first step history[gen_key] >= gen_thresh, gap = difference."""
    def first(key, thr):
        for s, v in zip(history["step"], history[key]):
            if v >= thr:
                return s
        return None
    m, g = first(mem_key, mem_thresh), first(gen_key, gen_thresh)
    return {"memorised_step": m, "grokked_step": g,
            "gap": (g - m) if (m is not None and g is not None) else None}
