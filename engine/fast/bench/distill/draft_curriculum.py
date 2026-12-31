"""Training-only hints for a one-pass, seven-slot DFlash2 student.

The public hooks are configure(), stream(), apply_fill() and objective().
The model and the causal, fully masked root are unchanged at evaluation.
Importing this module alone does not initialize MLX.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    mode: str = "off"      # off | pace | window | shift | partial | refine
    weight: float = .35    # auxiliary one-sided binary KL
    pace: float = 0.       # fraction of depth CE reassigned via D-PACE
    rows: int = 16         # maximum number of training rows to refine
    pool: int = 8192       # fixed frequency shortlist, independent of labels
    reveals: int = 2       # reveal only from the first six predicted slots
    window: int = 8        # size of shuffled contiguous training windows
    gap_allowance: float = .35
    gap_cap: float = 3.5

    def __post_init__(self):
        if self.mode not in ("off", "pace", "window", "shift", "partial", "refine"):
            raise ValueError("Unknown training curriculum")
        if not (0. <= self.pace <= 1. and 0. <= self.weight <= 8.
                and 0. <= self.gap_allowance <= self.gap_cap <= 16.):
            raise ValueError("Invalid curriculum coefficient")
        if self.mode == "pace" and not self.pace:
            raise ValueError("For pace mode set a positive pace fraction")
        if self.mode == "off" and self.pace:
            raise ValueError("Select pace or an active curriculum")
        if self.mode == "partial" and self.weight > 1.:
            raise ValueError("Partial-mask CE replacement must be in [0,1]")
        if not (1 <= self.rows <= 128 and 16 <= self.pool <= 128000
                and 1 <= self.reveals <= 6 and 2 <= self.window <= 128):
            raise ValueError("Invalid training geometry")


def configure(model, order, settings, frozen=None):
    """Install once, after optional --init-from and before mx.compile.

    frozen=None uses the current root weights, stopped, for the extra pass.
    Pass an immutable initial parameter dict for a fixed refinement branch.
    Neither branch can look up a teacher token during proposal generation.
    """
    if settings.mode != "off":
        if (model.opt.depth != 7 or model.opt.vocab < 17
                or getattr(model.opt, "lag_gain", 0.)):
            raise ValueError("Need --depth 7, >=17 words and the Markov selector")
        if settings.mode in ("window", "shift") and model.opt.batch < 2:
            raise ValueError("Grouped training needs at least two anchors")
    pool = None
    if settings.mode in ("partial", "refine"):
        import mlx.core as mx
        if settings.pool > len(order):
            raise ValueError("The prediction pool exceeds the fixed lexicon")
        if min(settings.rows, model.opt.batch) * 6 * settings.pool > 3_000_000:
            raise ValueError("Reduce independent proposal pool or refinement rows")
        pool = mx.array(order[:settings.pool], dtype=mx.int32)
        if frozen is not None:
            if settings.mode == "partial":
                raise ValueError("The optional partial-mask teacher needs gradients")
            # Break identity with the first training batch *before* the
            # compiled gradient captures these parameters as constants.
            import numpy as np
            frozen = {k: mx.array(np.array(v).copy()) for k,v in frozen.items()}
            mx.eval(frozen)
        mx.eval(pool)
    elif frozen is not None:
        raise ValueError("Frozen parameters only apply to refinement")
    model._curriculum = (settings, pool, frozen)


def window_order(size, width, rng):
    """Circular offset + random chunk permutation, each anchor used once.

    The wrap can put late and early anchors next to one another in storage.
    Hints use actual positions, never modular differences or row adjacency.
    """
    if size < 1 or width < 1:
        raise ValueError("Empty trajectory or window")
    shift = int(rng.integers(size))
    starts = list(range(0, size, width))
    rng.shuffle(starts)
    return [(i + shift) % size
            for start in starts for i in range(start, min(start + width, size))]


class _WindowShuffle:
    """Narrow adapter to the single rng.shuffle(slots) call in lessons()."""
    def __init__(self, rng, width):
        self.rng, self.width = rng, width

    def shuffle(self, slots):
        slots[:] = slots[window_order(len(slots), self.width, self.rng)]


def stream(model, training, file, words, rng, **kwargs):
    """Drop-in replacement for lessons(file, words, rng, **kwargs).

    Each invocation of lessons handles exactly ONE teacher request.
    No context, lattice or hint crosses a request boundary.
    """
    from lessons import lessons
    state = getattr(model, "_curriculum", None)
    if not training or state is None or state[0].mode == "off":
        yield from lessons(file, words, rng, **kwargs)
        return
    import mlx.core as mx
    cfg = state[0]
    if kwargs.get("ordered", False):
        raise ValueError("Use the original ordered stream for pass schedules")
    if cfg.mode in ("window", "shift"):
        rng = _WindowShuffle(rng, min(cfg.window, model.opt.batch))
    for visible, labels in lessons(file, words, rng, **kwargs):
        if labels["valid"].shape[1] != 7:
            raise ValueError("Seven real slots required")
        # This marker lives on the loss side. Never add it to visible.
        yield visible, dict(labels, curriculum_train=mx.array(True))


def apply_fill(model, masks, draft_fill):
    """Called ONLY on the auxiliary pass, with predictions from propose()."""
    import mlx.core as mx
    if masks.shape[:2] != draft_fill.shape or masks.shape[1] != 7:
        raise ValueError("Expected one value per future slot")
    ids = mx.maximum(draft_fill, 0).reshape(-1)
    predicted = model.d.embed(ids).reshape(masks.shape).astype(masks.dtype)
    return mx.where((draft_fill >= 0)[..., None], predicted, masks)


def propose(model, y, hp, anchor, pool, reveals):
    """Greedy Markov path, ranked for disclosure by marginal confidence.

    No teacher IDs, observed future parents, lengths, taps or dynamic
    teacher-dependent training vocabulary enter this function.
    """
    import mlx.core as mx
    from tree_loss import top, edges
    n = y.shape[0]
    rows = mx.arange(n)
    # In the actual 8 -> 16 attention layout K/V of slot seven is copied
    # eight more times. Always keep it masked in the auxiliary pass.
    raw = model.unary(mx.stop_gradient(y[:, :6]), pool)
    scores, idx = top(raw, 16)
    words = pool[idx]
    retained = mx.minimum(0., mx.logsumexp(scores, axis=-1)
                          - mx.logsumexp(raw, axis=-1))
    lp = edges(model.pred, model.succ, mx.stop_gradient(hp[:, :6]),
               words, scores, anchor, model.opt.correction,
               mx.zeros_like(retained))
    prob = mx.exp(lp)
    # Root parent rows are identical: they all refer to the known anchor.
    branch = mx.zeros((n,), dtype=mx.int32)
    prior = (mx.arange(16)[None, :] == branch[:, None]).astype(mx.float32)
    ids, confidence = [], []
    for j in range(6):
        row = prob[:, j]
        cond = row[rows, branch]
        branch = mx.argmax(cond, axis=-1).astype(mx.int32)
        prior = mx.sum(prior[:, :, None] * row, axis=1)
        ids.append(words[:, j][rows, branch])
        confidence.append(prior[rows, branch] * mx.exp(.4 * retained[:, j]))
    ids = mx.stack(ids, axis=1)
    conf = mx.stack(confidence, axis=1)
    which = mx.argsort(-conf, axis=-1)[:, :reveals]
    selected = mx.any(mx.arange(6)[None, :, None] == which[:, None, :], axis=2)
    fill = mx.where(selected, ids, -1).astype(mx.int32)
    return mx.stop_gradient(mx.concatenate([fill, -mx.ones((n, 1), mx.int32)], axis=1))


def donors(pos, valid):
    """For (a,j) find (a+s,j-s) predicting the same token a+j+1.

    Return flattened row-slot indices and an availability mask. The current
    prediction is never its own teacher. Padded anchors are excluded.
    """
    import mlx.core as mx
    n, d = valid.shape
    steps = mx.arange(d, dtype=mx.int32)[None, :, None]
    gap = pos[None, None, :] - pos[:, None, None]
    legal = (gap > 0) & (gap <= steps) & valid[None, None, :, 0]
    advance = mx.where(legal, gap, 0)
    best = mx.max(advance, axis=-1)
    teacher = mx.argmax(advance, axis=-1).astype(mx.int32)
    src = teacher*d + steps[:, :, 0] - best
    ok = (best > 0) & valid & valid.reshape(-1)[src]
    own = mx.arange(n*d, dtype=mx.int32).reshape(n, d)
    return mx.where(ok, src, own), ok


def _coordinates(unary, label, cfg):
    """Teacher winner + union of unary top-16 and sparse Q4 alternatives.

    Q4 top-k logits are truncated, so the last known logit gives a lower
    bound on the greedy margin against every omitted rival.
    """
    import mlx.core as mx
    from tree_loss import top
    _, ix = top(unary, 16)
    ix = ix.astype(mx.int32)
    gold = label["truth"][:, :, :1]
    truth = label["truth"]
    known = ix[..., None] == truth[:, :, None, :]
    in_q = mx.any(known, axis=-1)
    in_top = mx.any(known, axis=-2)
    keep = mx.concatenate([ix != gold, (~in_top) & (truth != gold)], axis=-1)
    coords = mx.concatenate([gold, ix, truth], axis=-1)
    q = label["teacher"].astype(mx.float32)
    # These are raw Q4 logit differences on a greedy, temperature-zero path.
    qgap = mx.clip(q[:, :, :1] - q, 0., cfg.gap_cap)
    matched = mx.sum(known.astype(mx.float32)*qgap[:, :, None, :], axis=-1)
    bound = mx.where(in_q, matched, mx.max(qgap, axis=-1, keepdims=True))
    cap = mx.minimum(mx.concatenate([bound, qgap], axis=-1)
                     + float(cfg.gap_allowance), float(cfg.gap_cap))
    return coords, keep, mx.stop_gradient(cap)


def _gather(values, coords):
    import mlx.core as mx
    return mx.take_along_axis(values, coords, axis=-1)


def _shift_hint(joint, visible, label, coords):
    import mlx.core as mx
    src, available = donors(visible["pos"], label["valid"])
    # Same request and absolute target imply the same teacher predecessor
    # and winner. Check both before taking any credit for a shifted hint.
    winners = label["truth"][:, :, 0]
    parent = label["parent"]
    available = (available & (winners == winners.reshape(-1)[src])
                 & (parent == parent.reshape(-1)[src]))
    index = src[:, :, None]*joint.shape[-1] + coords
    z = mx.stop_gradient(joint).reshape(-1)[index]
    return z, available


def _second_pass(model, teacher, pool, visible, y, hp, n, cfg):
    """A training-only denoising pass with no reference labels as inputs."""
    root = dict(taps=visible["taps"], anchor=visible["anchor"][:n],
                pos=visible["pos"][:n])
    fill = propose(model, y[:n], hp[:n], root["anchor"], pool, cfg.reveals)
    out, proj = model.hidden(teacher, root, draft_fill=fill)
    return out, proj, fill


def _eligible(label, fill):
    """Bidirectional attention means one wrong reveal spoils the whole row."""
    import mlx.core as mx
    observed = fill >= 0
    reference = label["ids"][label["truth"][:, :, 0]]
    agree = (~observed) | (label["valid"] & (fill == reference))
    usable = label["valid"] & (~observed) & mx.all(agree, axis=1, keepdims=True)
    return mx.stop_gradient(usable)


def _refine_hint(model, params, frozen, pool, visible, label, y, hp, coords, cfg):
    """Condition on the full reference predecessor strictly on the loss side."""
    import mlx.core as mx
    n, d = coords.shape[:2]
    teacher = frozen if frozen is not None else params
    out, proj, fill = _second_pass(model, teacher, pool, visible, y, hp, n, cfg)
    out, proj = mx.stop_gradient(out), mx.stop_gradient(proj)

    # Loss side only. The teacher selector scores the same reference
    # predecessor as the root selector. Its output is never reported as
    # a proposal or used to create another hidden-state input.
    ids = label["ids"]
    z = _gather(model.unary(out, ids), coords)
    pred = model.pred[label["parent"]]
    succ = model.succ[ids[coords]]
    key = (proj*pred).reshape(n, d, 1, -1)
    pair = (key @ mx.swapaxes(succ, -1, -2)).squeeze(-2).astype(mx.float32)
    z = (z + float(model.opt.correction)*pair)/1.15

    return mx.stop_gradient(z), _eligible(label, fill)


def _partial(model, params, pool, visible, label, y, hp, weights, cond, free, cfg):
    """Optional Stage-I adaptation to partially filled masks.

    For eligible entries substitute a fraction of the baseline CE with
    identical Q4 supervision for the auxiliary pass. Keep all other root
    objectives, especially the tree and coverage metrics, unchanged.
    """
    import mlx.core as mx
    n, d = label["valid"].shape
    out, proj, fill = _second_pass(model, params, pool, visible, y, hp, n, cfg)
    use = _eligible(label, fill).astype(mx.float32)*weights[:n]
    pred = model.pred[label["parent"]]
    cand = model.succ[label["ids"]]
    unary = model.unary(out, label["ids"])
    pair = ((proj*pred).reshape(n*d, -1) @ cand.T).reshape(n, d, -1)
    joint = (unary + float(model.opt.correction)*pair.astype(mx.float32))/1.15
    q = label["teacher"].astype(mx.float32)
    soft = mx.softmax((q-q[:, :, :1])/float(model.opt.tau), axis=-1)

    def ce(logits):
        z = _gather(logits, label["truth"])
        expected = model.opt.hard*z[:, :, 0] + (1.-model.opt.hard)*mx.sum(z*soft, axis=-1)
        return mx.logsumexp(logits, axis=-1) - expected

    u = float(model.opt.unary)
    diff = (1.-u)*(ce(joint)-cond[:n]) + u*(ce(unary)-free[:n])
    delta = cfg.weight*mx.sum(use*diff)/mx.maximum(mx.sum(weights), 1.e-8)
    stat = mx.stack([mx.sum(weights[:n], axis=0), mx.sum(use, axis=0),
                     mx.sum(use*(diff < 0.).astype(mx.float32), axis=0),
                     mx.sum(use*diff, axis=0)], axis=1)
    return delta, mx.stop_gradient(stat)


def _pair_loss(student, hint, keep, cap):
    """Positive, one-sided binary KL against a Q4-capped better margin.

    Stop gradients through the target, competitor weights and selection.
    A nonzero contribution always increases the greedy-vs-rival gap in
    score coordinates. The original sparse CE still covers all positions.
    """
    import mlx.core as mx
    gap = student[:, :, :1] - student[:, :, 1:]
    target = mx.stop_gradient(mx.minimum(hint[:, :, :1] - hint[:, :, 1:], cap))
    active = keep & (target > 0.) & (target > mx.stop_gradient(gap))
    rival = mx.where(keep, mx.stop_gradient(student[:, :, 1:]), -1.e9)
    mix = mx.stop_gradient(mx.softmax(rival, axis=-1))
    # softplus(-z) - softplus(-t) + sigmoid(-t)*(z-t)
    kl = (mx.logaddexp(-gap, 0.) - mx.logaddexp(-target, 0.)
          + mx.sigmoid(-target)*(gap-target))
    loss = mx.sum(mix*mx.where(active, mx.maximum(0., kl), 0.), axis=-1)
    win = mx.sum(mix*active.astype(mx.float32), axis=-1)
    return loss, win


def pace_weights(joint, truth, valid, weights, fraction):
    """A detached D-PACE weighting proxy on the observed Markov branch.

    Smooth confidence as (1+q)/2 only when computing weights. Truncate
    suffix sums at the actual response end, including a padded final row.
    Match total CE mass to preserve the scale of L2 and tree losses.
    """
    import mlx.core as mx
    raw = mx.stop_gradient(joint)
    gold = _gather(raw, truth[:, :, :1]).squeeze(-1)
    q = mx.exp(mx.minimum(gold - mx.logsumexp(raw, axis=-1), 0.))
    log_r = mx.where(valid, mx.log(.5 + .5*q), 0.)
    survive = mx.exp(mx.cumsum(log_r, axis=1))*valid.astype(mx.float32)
    credit = mx.cumsum(survive[:, ::-1], axis=1)[:, ::-1]
    credit = credit*mx.sum(weights)/mx.maximum(mx.sum(credit), 1.e-8)
    return mx.stop_gradient((1.-fraction)*weights + fraction*credit)


def objective(model, params, visible, label, y, hp, unary, joint, weights, cond, free):
    """Return (delta_loss, diagnostics[7,4]); add delta to existing loss.

    Columns: weighted opportunity count, usable hints, active competitor
    mass and binary KL. No diagnostic from here measures live acceptance.
    """
    import mlx.core as mx
    zero = mx.array(0., dtype=mx.float32)
    empty = mx.zeros((7, 4), dtype=mx.float32)
    if "curriculum_train" not in label:
        return zero, empty
    cfg, pool, frozen = model._curriculum
    if joint.shape[1] != 7 or label["valid"].shape != weights.shape:
        raise ValueError("Expected the seven-slot training objective")
    if params is not None and "lags" in params:
        raise ValueError("The hint needs first-order Markov selector scores")
    delta = zero
    if cfg.pace:
        alt = pace_weights(joint, label["truth"], label["valid"], weights, cfg.pace)
        ce = (1.-model.opt.unary)*cond + model.opt.unary*free
        delta = mx.sum((alt - weights)*ce)/mx.maximum(mx.sum(weights), 1.e-8)
        weights = alt
    if cfg.mode not in ("shift", "partial", "refine") or not cfg.weight:
        return delta, empty

    n = joint.shape[0] if cfg.mode == "shift" else min(cfg.rows, joint.shape[0])
    sub = {k: label[k][:n] for k in ("valid", "parent", "teacher", "truth")}
    sub["ids"] = label["ids"]
    if cfg.mode == "partial":
        aux, stat = _partial(model, params, pool, visible, sub, y, hp, weights, cond, free, cfg)
        return delta + aux, stat
    coords, keep, cap = _coordinates(unary[:n], sub, cfg)
    if cfg.mode == "shift":
        hint, eligible = _shift_hint(joint, visible, sub, coords)
    else:
        hint, eligible = _refine_hint(model, params, frozen, pool, visible, sub,
                                      y, hp, coords, cfg)
    z = _gather(joint[:n], coords)
    kl, win = _pair_loss(z, hint, keep, cap)
    weight = weights[:n]
    use = weight*eligible.astype(mx.float32)
    denom = mx.maximum(mx.maximum(mx.sum(use), .25*mx.sum(weight)), 1.e-8)
    delta = delta + cfg.weight*mx.sum(use*kl)/denom
    stat = mx.stack([mx.sum(weight, axis=0), mx.sum(use, axis=0),
                     mx.sum(use*win, axis=0), mx.sum(use*kl, axis=0)], axis=1)
    return delta, mx.stop_gradient(stat)
