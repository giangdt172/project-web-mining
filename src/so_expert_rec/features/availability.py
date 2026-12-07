"""Temporal availability features for B7 LTR (Section 7).

Both features describe a user's answering habits as of snapshot `S_M`: only answers dated strictly
before `snapshot_ts` (00:00 UTC on the first day of the query's month `M`) are used. Each function
applies that cut-off itself, so passing a full answer history cannot leak.
"""

from __future__ import annotations

import numpy as np

SECONDS_PER_DAY = 86_400.0
HOURS_PER_WEEK = 168.0
DEFAULT_PRIOR_STRENGTH = 10.0


def hour_of_week(timestamps: np.ndarray) -> np.ndarray:
    """Return fractional UTC hours since Monday 00:00, in `[0, 168)`, for epoch seconds."""
    # 1970-01-01 was a Thursday, i.e. 3 days after Monday 00:00.
    hours = np.asarray(timestamps, dtype=np.float64) / 3600.0 + 72.0
    return np.mod(hours, HOURS_PER_WEEK)


def compute_hour_of_week_share(
    answer_user_idx: np.ndarray,
    answer_ts: np.ndarray,
    query_ts: np.ndarray,
    user_indices: np.ndarray,
    num_users: int,
    snapshot_ts: float,
    window_hours: float = 2.0,
    prior_strength: float = DEFAULT_PRIOR_STRENGTH,
) -> np.ndarray:
    """Smoothed share of each user's past answers near each query's hour-of-week, `(B, |users|)`.

    An answer counts when its circular distance (over 168 h) to the query is `<= window_hours`.
    The share is shrunk towards the share `p0` of *all* answers in `S_M` in the same window:

        `share(u) = (hits(u) + prior_strength * p0) / (answers(u) + prior_strength)`

    i.e. the prior is worth `prior_strength` answers made at the community's typical hours. A user
    with no history gets exactly `p0`. When `S_M` has no answers, `p0 = 2 * window_hours / 168`.
    """
    if not 0.0 <= window_hours < HOURS_PER_WEEK / 2:
        raise ValueError(f"window_hours must be in [0, 84), got {window_hours}")
    if prior_strength <= 0.0:
        raise ValueError(f"prior_strength must be positive, got {prior_strength}")

    ts = np.asarray(answer_ts, dtype=np.float64)
    in_snapshot = ts < float(snapshot_ts)
    users = np.asarray(answer_user_idx, dtype=np.int64)[in_snapshot]
    ans_how = hour_of_week(ts[in_snapshot])
    user_indices = np.asarray(user_indices, dtype=np.int64)

    denom = np.bincount(users, minlength=num_users)[user_indices] + prior_strength
    out = np.empty((len(query_ts), len(user_indices)), dtype=np.float32)
    for i, q_how in enumerate(hour_of_week(query_ts)):
        gap = np.abs(ans_how - q_how)
        near = np.minimum(gap, HOURS_PER_WEEK - gap) <= window_hours
        p0 = near.mean() if near.size else 2.0 * window_hours / HOURS_PER_WEEK
        hits = np.bincount(users[near], minlength=num_users)[user_indices]
        out[i] = (hits + prior_strength * p0) / denom
    return out


def compute_days_since_last_answer(
    answer_user_idx: np.ndarray,
    answer_ts: np.ndarray,
    num_users: int,
    snapshot_ts: float,
) -> np.ndarray:
    """Days from each user's last answer in `S_M` to the snapshot boundary (NaN if no history)."""
    ts = np.asarray(answer_ts, dtype=np.float64)
    in_snapshot = ts < float(snapshot_ts)
    last = np.full(num_users, -np.inf, dtype=np.float64)
    np.maximum.at(last, np.asarray(answer_user_idx, dtype=np.int64)[in_snapshot], ts[in_snapshot])
    days = (float(snapshot_ts) - last) / SECONDS_PER_DAY
    return np.where(np.isfinite(days), days, np.nan)
