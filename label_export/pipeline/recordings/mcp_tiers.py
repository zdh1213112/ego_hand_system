"""Compare matched physical measurements for the three MCP settings."""

import numpy as np

TIERS = (0.0, 1.5, 3.0)
METRICS = ("spot_median_px", "spot_p95_px", "nokov_median_mm", "nokov_mean_mm")


def fallback(default, reason):
    return dict(
        effective_mm=float(default),
        status="fallback_to_default",
        manual_review_warning=True,
        reasons=[reason],
    )


def physical_metrics(spots_px, nokov_mm, work):
    """Filter cameras before pooling; each row is one sampled time."""
    spots = np.where(work[:, :, None], spots_px, np.nan)
    values = spots[np.isfinite(spots)]
    marks = nokov_mm[np.isfinite(nokov_mm)]
    if not len(values) or not len(marks):
        raise ValueError("Missing physical observations")
    med, p95 = np.percentile(values, [50, 95])
    return dict(
        zip(
            METRICS,
            (float(med), float(p95), float(np.median(marks)), float(marks.mean())),
        )
    )


def _resample_statistics(values, counts, quantiles):
    """Exact linear percentiles with replacement, without re-sorting every sample."""
    frame, column = np.nonzero(np.isfinite(values))
    flat = values[frame, column]
    order = flat.argsort(kind="stable")
    flat, frame = flat[order], frame[order]
    result = []
    for batch in np.array_split(counts, (len(counts) + 31) // 32):
        cumulative = np.cumsum(batch[:, frame], axis=1, dtype=np.int32)
        n = cumulative[:, -1]
        scores = []
        for p in quantiles:
            rank = (n - 1) * p
            lo, hi = np.floor(rank).astype(int), np.ceil(rank).astype(int)
            low = flat[(cumulative > lo[:, None]).argmax(1)]
            high = flat[(cumulative > hi[:, None]).argmax(1)]
            scores.append(low + (rank - lo) * (high - low))
        if len(quantiles) == 1:
            scores.append(
                batch @ np.bincount(frame, flat, minlength=counts.shape[1]) / n
            )
        result.extend(np.sum(scores, axis=0))
    return np.array(result)


def select(spots_px, nokov_mm, work, default):
    """Paired two-frame block bootstrap on work-camera spots and motion capture only."""
    spots = np.where(work[None, :, :, None], spots_px, np.nan)
    n = len(work)
    if n != 64 or (work.sum(1) < 2).any():
        return fallback(default, "insufficient_clear_training_frames")
    arrays = [spots.reshape(3, n, -1), np.asarray(nokov_mm)]
    for a in arrays:
        valid = np.isfinite(a)
        if not np.all(valid == valid[:1]) or not valid[0].any(axis=1).all():
            return fallback(default, "unmatched_physical_observations")
    metrics = [physical_metrics(s, m, work) for s, m in zip(spots, nokov_mm)]
    score = np.array([np.mean(list(row.values())) for row in metrics])
    best = int(score.argmin())
    # Non-overlapping two-frame blocks in chronological order; both tiers use identical draws.
    rng = np.random.default_rng(314159)
    picked = rng.integers(0, n // 2, (2000, n // 2))
    counts = np.zeros((len(picked), n // 2), dtype=np.int32)
    np.add.at(counts, (np.arange(len(picked))[:, None], picked), 1)
    counts = counts.repeat(2, axis=1)
    dist = np.stack(
        [
            (
                _resample_statistics(s, counts, (0.5, 0.95))
                + _resample_statistics(m, counts, (0.5,))
            )
            / 4
            for s, m in zip(*arrays)
        ]
    )
    ci = {
        str(t): np.percentile(dist[i] - dist[best], [2.5, 97.5]).tolist()
        for i, t in enumerate(TIERS)
        if i != best
    }
    result = (
        dict(
            effective_mm=TIERS[best],
            status="adopted",
            manual_review_warning=False,
            reasons=[],
        )
        if all(interval[0] > 0 for interval in ci.values())
        else fallback(default, "no_resolved_physical_winner")
    )
    return dict(
        result, minimum_mm=TIERS[best], scores=score.tolist(), paired_advantage_ci95=ci
    )
