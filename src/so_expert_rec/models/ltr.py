"""Optional B7 Learning-to-Rank model (LightGBM LambdaRank + availability features) (Section 7)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

# Fixed (not tuned). `label_gain` is 2^rel - 1 for relevance 0/1/2, as in `evaluation.metrics`.
# `max_bin` is raised because equal-count bins over a mostly irrelevant pool would otherwise lump
# the few top-scoring candidates of each query together.
BASE_PARAMS: dict[str, Any] = {
    "objective": "lambdarank",
    "label_gain": [0, 1, 3],
    "metric": "none",
    "learning_rate": 0.05,
    "max_bin": 1023,
    "deterministic": True,
    "force_row_wise": True,
    "num_threads": 4,
    "seed": 42,
    "verbosity": -1,
}
DEFAULT_NUM_ITERATIONS = 100


@dataclass
class LTRModel:
    booster: Any
    feature_names: list[str]


@dataclass(frozen=True)
class B7Artifact:
    """Saved B7 LambdaRank model together with the inference settings needed to score it."""

    model: LTRModel
    base: str = "none"
    iterations: int | None = None
    fallback_seed_gamma: float = 0.4
    b2_tau_days: float | None = None

    def __post_init__(self) -> None:
        if self.base not in ("none", "b6"):
            raise ValueError(f"Unsupported B7 base={self.base!r}; expected 'none' or 'b6'.")


def _import_lightgbm() -> Any:
    try:
        import lightgbm
    except ImportError as exc:
        raise ImportError("B7 needs LightGBM: run `uv sync --extra dev --extra ltr`.") from exc
    return lightgbm


def train_b7_lambdarank(
    features: np.ndarray,
    labels: np.ndarray,
    group_sizes: np.ndarray,
    feature_names: list[str],
    params: dict[str, Any] | None = None,
    num_iterations: int = DEFAULT_NUM_ITERATIONS,
    init_scores: np.ndarray | None = None,
    free_raw_data: bool = True,
) -> LTRModel:
    """Train LambdaRank on rows grouped by query (`group_sizes` rows per query, in order).

    `init_scores` (optional, one per row) is a ranking to boost from. LightGBM does not store it:
    pass the matching scores to `predict_b7_scores` as well.
    """
    lgb = _import_lightgbm()
    if int(np.sum(group_sizes)) != len(features) or len(labels) != len(features):
        raise ValueError("features, labels and group_sizes disagree on the number of rows.")
    merged = {**BASE_PARAMS, **(params or {})}
    data = lgb.Dataset(
        np.asarray(features, dtype=np.float32),
        label=np.asarray(labels, dtype=np.int32),
        group=np.asarray(group_sizes, dtype=np.int32),
        init_score=init_scores,
        feature_name=list(feature_names),
        params=merged,
        free_raw_data=free_raw_data,
    )
    booster = lgb.train(merged, data, num_boost_round=int(num_iterations))
    return LTRModel(booster=booster, feature_names=list(feature_names))


def predict_b7_scores(
    model: LTRModel,
    features: np.ndarray,
    num_iterations: int | None = None,
    init_scores: np.ndarray | None = None,
) -> np.ndarray:
    """Score candidate rows, optionally with only the first `num_iterations` trees."""
    if features.shape[1] != len(model.feature_names):
        raise ValueError(
            f"Expected {len(model.feature_names)} features, got {features.shape[1]}."
        )
    scores = model.booster.predict(
        np.asarray(features, dtype=np.float32),
        raw_score=True,
        num_iteration=num_iterations,
        num_threads=BASE_PARAMS["num_threads"],
    )
    return scores if init_scores is None else scores + init_scores


def feature_importance(model: LTRModel) -> dict[str, dict[str, float]]:
    """Return `{feature: {gain_share, splits}}`, largest gain first."""
    gain = np.asarray(model.booster.feature_importance("gain"), dtype=np.float64)
    splits = model.booster.feature_importance("split")
    share = gain / gain.sum() if gain.sum() > 0 else gain
    return {
        model.feature_names[i]: {"gain_share": float(share[i]), "splits": int(splits[i])}
        for i in np.argsort(-share, kind="stable")
    }


def save_ltr_model(model: LTRModel, path: Path) -> None:
    """Save as LightGBM text, which also stores the feature names."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    model.booster.save_model(str(path))


def load_ltr_model(path: Path) -> LTRModel:
    booster = _import_lightgbm().Booster(model_file=str(path))
    return LTRModel(booster=booster, feature_names=booster.feature_name())


def load_b7_artifact(
    model_path: Path,
    metadata_path: Path | None = None,
    base: str | None = None,
    iterations: int | None = None,
    fallback_seed_gamma: float | None = None,
    b2_tau_days: float | None = None,
) -> B7Artifact:
    """Load a saved B7 model along with its base/iterations metadata from `milestone7_ltr.json`."""
    model_path = Path(model_path)
    model = load_ltr_model(model_path)

    meta_file = Path(metadata_path) if metadata_path is not None else model_path.with_name("milestone7_ltr.json")
    meta: dict[str, Any] = {}
    if metadata_path is not None or meta_file.is_file():
        meta = json.loads(meta_file.read_text(encoding="utf-8"))

    chosen = meta.get("chosen", {}) if isinstance(meta, dict) else {}
    resolved_base = base if base is not None else str(chosen.get("base", "none"))
    resolved_iters = iterations if iterations is not None else chosen.get("iterations")
    resolved_gamma = (
        float(fallback_seed_gamma)
        if fallback_seed_gamma is not None
        else float(meta.get("fallback_seed_gamma", 0.4))
    )
    resolved_b2_tau = (
        b2_tau_days
        if b2_tau_days is not None
        else meta.get("b2_tau_days")
    )
    return B7Artifact(
        model=model,
        base=resolved_base,
        iterations=int(resolved_iters) if resolved_iters is not None else None,
        fallback_seed_gamma=resolved_gamma,
        b2_tau_days=float(resolved_b2_tau) if resolved_b2_tau is not None else None,
    )
