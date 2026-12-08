"""Optional FastAPI demo endpoint serving online recommendations with explanations (Section 11)."""

import os
from pathlib import Path
from typing import Any, Literal

from so_expert_rec.config import load_config
from so_expert_rec.demo.service import OnlineRecommender
from so_expert_rec.models.explain import DEFAULT_SITE_BASE_URL

_UI_HTML_PATH = Path(__file__).with_name("ui.html")


def _import_fastapi() -> tuple[Any, Any, Any, Any, Any, Any]:
    try:
        from fastapi import FastAPI, HTTPException, Query
        from fastapi.responses import HTMLResponse
        from pydantic import BaseModel, Field
    except ImportError as exc:
        raise ImportError(
            "Milestone 8 demo API requires FastAPI: run `uv sync --extra dev --extra demo`."
        ) from exc
    return FastAPI, HTTPException, Query, HTMLResponse, BaseModel, Field


def infer_site_base_url(config_path: Path | None) -> str:
    """Infer Stack Exchange site base URL from config path when not explicitly provided."""
    if config_path is not None:
        name = str(config_path).lower()
        if "datascience" in name or "sample_ds" in name:
            return "https://datascience.stackexchange.com"
    return DEFAULT_SITE_BASE_URL


def default_snapshot_month(config: Any) -> str:
    """Return the latest configured validation/test month YYYY-MM for serving."""
    for candidate in (
        getattr(config.splits, "test_main_end", None),
        getattr(config.splits, "val_check_end", None),
        getattr(config.splits, "val_tune_end", None),
    ):
        if candidate:
            return str(candidate)[:7]
    return "2021-12"


def create_app(
    recommender: OnlineRecommender | None = None,
    *,
    config_path: Path | str | None = None,
    month: str | None = None,
    b5_config_path: Path | str | None = None,
    site_base_url: str | None = None,
) -> object:
    """Create the FastAPI app using cached latest-snapshot per-tag PPR vectors.

    Responses include recommended users, top tag evidence, and past answers with
    Stack Overflow links and CC BY-SA attribution.
    """
    FastAPI, HTTPException, Query, HTMLResponse, BaseModel, Field = _import_fastapi()

    engine = recommender
    if engine is None:
        cfg_env = os.environ.get("SO_EXPERT_REC_CONFIG")
        resolved_cfg_path = Path(config_path) if config_path is not None else (Path(cfg_env) if cfg_env else None)
        if resolved_cfg_path is None:
            raise ValueError(
                "create_app() requires either `recommender`, `config_path`, or SO_EXPERT_REC_CONFIG."
            )
        cfg = load_config(resolved_cfg_path)
        resolved_month = month or os.environ.get("SO_EXPERT_REC_MONTH") or default_snapshot_month(cfg)
        b5_env = os.environ.get("SO_EXPERT_REC_B5_CONFIG")
        resolved_b5 = Path(b5_config_path) if b5_config_path is not None else (Path(b5_env) if b5_env else None)
        b5_ref = None
        if resolved_b5 is not None:
            b5_cfg = load_config(resolved_b5)
            b5_ref = (b5_cfg.fusion.method, dict(b5_cfg.fusion.weights))
        resolved_site = (
            site_base_url
            or os.environ.get("SO_EXPERT_REC_SITE_URL")
            or infer_site_base_url(resolved_cfg_path)
        )
        engine = OnlineRecommender.from_config(
            cfg,
            month=resolved_month,
            b5_fusion=b5_ref,
            site_base_url=resolved_site,
        )

    class RecommendRequest(BaseModel):
        title: str = ""
        body: str = ""
        tags: list[str] | str = Field(default_factory=list)
        top_k: int = Field(default=10, ge=1, le=50)
        system: Literal["B3", "B4w", "B5", "B6"] = "B6"
        asker_user_id: int | None = None
        top_evidence_answers: int = Field(default=3, ge=0, le=10)

    app = FastAPI(
        title="SO Quality-Aware Expert Recommendation Demo",
        version="0.1.0",
        description="Online expert recommendation with cached per-tag PPR and CC BY-SA 4.0 explanations.",
    )
    app.state.recommender = engine
    ui_html = _UI_HTML_PATH.read_text(encoding="utf-8")

    @app.get("/", response_class=HTMLResponse)
    def index() -> Any:
        return HTMLResponse(content=ui_html)

    @app.get("/health")
    def health() -> dict[str, Any]:
        return engine.health()

    @app.get("/api/tags")
    def list_tags(
        q: str = Query(default="", description="Optional substring/prefix filter"),
        limit: int = Query(default=25, ge=1, le=200),
    ) -> dict[str, Any]:
        return {"tags": engine.list_tags(prefix=q, limit=limit)}

    @app.post("/api/recommend")
    def recommend(req: RecommendRequest) -> dict[str, Any]:
        try:
            return engine.recommend(
                title=req.title,
                body=req.body,
                tags=req.tags,
                top_k=req.top_k,
                system=req.system,
                asker_user_id=req.asker_user_id,
                top_evidence_answers=req.top_evidence_answers,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except ImportError as exc:
            raise HTTPException(status_code=501, detail=str(exc)) from exc

    return app
