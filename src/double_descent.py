"""double_descent.py — Q2: double descent on Harry Potter text.

Part A: random-feature next-character regression swept across the interpolation threshold.
Part B: model-wise double descent in your A-3 DecoderLM (width sweep on a label-noised subset).
"""
import numpy as np
import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------- Part A
def one_hot_contexts(ids, context: int, n: int, vocab_size: int, rng: np.random.RandomState):
    """GIVEN. Sample n positions from a 1-D id array. Returns
       X (n, context*vocab_size) float32 one-hot of the `context` preceding characters,
       y (n,) int64 next character."""
    ids = np.asarray(ids)
    starts = rng.choice(len(ids) - context - 1, n, replace=False)
    X = np.zeros((n, context * vocab_size), dtype=np.float32)
    for j in range(context):
        X[np.arange(n), j * vocab_size + ids[starts + j]] = 1.0
    y = ids[starts + context]
    return torch.from_numpy(X), torch.from_numpy(y.astype(np.int64))


def _rf_sweep(train_ids, test_ids, vocab_size, widths, n_train=200, n_test=2000,
              context=3, seed=0, return_norms=False) -> dict:
    V = vocab_size
    rng = np.random.RandomState(seed)

    Xtr, ytr = one_hot_contexts(np.asarray(train_ids), context, n_train, V, rng)
    Xte, yte = one_hot_contexts(np.asarray(test_ids), context, n_test, V, rng)
    Xtr, Xte = Xtr.numpy().astype(np.float64), Xte.numpy().astype(np.float64)
    ytr, yte = ytr.numpy(), yte.numpy()
    Ytr = np.eye(V)[ytr]
    Yte = np.eye(V)[yte]

    out = {"widths": [int(w) for w in widths], "train_mse": [], "test_mse": [], "test_acc": [],
           "n_train": int(n_train)}
    if return_norms:
        out["beta_norm"] = []

    for P in widths:
        W = rng.randn(context * V, P) / np.sqrt(context)
        phi_tr = np.maximum(Xtr @ W, 0.0)
        phi_te = np.maximum(Xte @ W, 0.0)

        rcond = max(phi_tr.shape) * np.finfo(np.float64).eps
        beta = np.linalg.pinv(phi_tr, rcond=rcond) @ Ytr

        pred_tr, pred_te = phi_tr @ beta, phi_te @ beta
        out["train_mse"].append(float(((pred_tr - Ytr) ** 2).sum(1).mean()))
        out["test_mse"].append(float(((pred_te - Yte) ** 2).sum(1).mean()))
        out["test_acc"].append(float((pred_te.argmax(1) == yte).mean()))
        if return_norms:
            out["beta_norm"].append(float(np.linalg.norm(beta)))

    out["n_unique"] = int(np.unique(Xtr, axis=0).shape[0])
    return out


def random_feature_experiment(train_ids, test_ids, vocab_size, widths, n_train=200,
                              n_test=2000, context=3, seed=0) -> dict:
    """Sweep the number of random features P.

    1. rng = np.random.RandomState(seed); draw (Xtr, ytr) = one_hot_contexts(train_ids, ...,
       n_train, ...) and THEN (Xte, yte) from test_ids with the same rng. One-hot the targets.
    2. For each P in widths (in order): W = rng.randn(context*V, P) / sqrt(context);
       phi(X) = relu(X @ W); beta = pinv(phi(Xtr)) @ Ytr  (minimum-norm least squares).
    3. Record train MSE and test MSE (squared error summed over the V outputs, averaged over
       examples) and test accuracy (argmax of the prediction).
    4. n_unique = number of DISTINCT rows of Xtr.
    Return {"widths", "train_mse", "test_mse", "test_acc", "n_train", "n_unique"}.
    Keep the RNG order above: the autograder re-runs your function and expects the same
    numbers you logged.
    """
    # TODO
    return _rf_sweep(train_ids, test_ids, vocab_size, widths, n_train=n_train, n_test=n_test,
                     context=context, seed=seed, return_norms=False)


def interpolation_threshold(result: dict) -> int:
    """Return the width at which result["test_mse"] is largest."""
    # TODO
    test_mse = np.asarray(result["test_mse"], dtype=np.float64)
    return int(result["widths"][int(np.nanargmax(test_mse))])


# ---------------------------------------------------------------------------- Part B
def add_label_noise(targets: torch.Tensor, vocab_size: int, frac: float,
                    generator: torch.Generator) -> torch.Tensor:
    """Return a COPY of `targets` where a random `frac` of entries (chosen with
    torch.rand(..., generator=generator) < frac) are replaced by uniformly random ids in
    [0, vocab_size). Do not modify the input tensor."""
    # TODO
    noisy = targets.clone()
    mask = torch.rand(targets.shape, generator=generator) < frac
    random_ids = torch.randint(0, vocab_size, targets.shape, generator=generator)
    mask, random_ids = mask.to(targets.device), random_ids.to(targets.device, targets.dtype)
    noisy[mask] = random_ids[mask]
    return noisy


def train_one_width(d_model, Xtr, Ytr_noisy, Xte, vocab_size, model_arch, steps=3000,
                    lr=3e-3, n_layers=1, n_heads=4, device="cpu", seed=0):
    """Train one DecoderLM of width d_model and evaluate it.

    * torch.manual_seed(seed); build model_arch.LMConfig(vocab_size, d_model, n_layers, n_heads,
      n_kv_heads=n_heads, d_ff=4*d_model, max_seq_len=Xtr.shape[1]-1, dropout=0.0).
    * Multiply tok_emb.weight by 0.1 (tames the tied-embedding logit scale).
    * Full-batch Adam (NO weight decay) for `steps` steps on inputs Xtr[:, :-1] and the NOISY
      targets Ytr_noisy.
    * Evaluate in eval mode: train_acc_noisy (vs Ytr_noisy), and test_err / test_loss on the
      CLEAN held-out targets Xte[:, 1:].
    Return (model moved to CPU, {"d_model", "params", "train_acc_noisy", "test_err", "test_loss"}).
    """
    # TODO
    torch.manual_seed(seed)
    cfg = model_arch.LMConfig(vocab_size=vocab_size, d_model=d_model, n_layers=n_layers,
                              n_heads=n_heads, n_kv_heads=n_heads, d_ff=4 * d_model,
                              max_seq_len=Xtr.shape[1] - 1, dropout=0.0)
    model = model_arch.DecoderLM(cfg)
    with torch.no_grad():
        model.tok_emb.weight.mul_(0.1)
    n_params = sum(p.numel() for p in model.parameters())

    model.to(device)
    xin, ytr = Xtr[:, :-1].to(device), Ytr_noisy.to(device)
    xte_in, yte = Xte[:, :-1].to(device), Xte[:, 1:].to(device)

    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    for _ in range(steps):
        logits = model(xin)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), ytr.reshape(-1))
        opt.zero_grad(); loss.backward(); opt.step()

    model.eval()
    with torch.no_grad():
        train_acc = (model(xin).argmax(-1) == ytr).float().mean().item()
        lte = model(xte_in)
        test_acc = (lte.argmax(-1) == yte).float().mean().item()
        test_loss = F.cross_entropy(lte.reshape(-1, lte.size(-1)), yte.reshape(-1)).item()

    return model.cpu(), {"d_model": int(d_model), "params": int(n_params),
                         "train_acc_noisy": float(train_acc), "test_err": float(1.0 - test_acc),
                         "test_loss": float(test_loss)}
