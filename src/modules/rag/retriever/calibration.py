from loguru import logger

from pydantic import BaseModel, Field

from clients.reranker_client import is_reranker_active, reranker_client
from core.runtime_config import get_runtime_config
from core.settings import settings

CALIBRATION_QUERY = "Who is Natsuki Subaru?"

CALIBRATION_POS_DOC = (
    "Natsuki Subaru is the protagonist of the light novel and anime series "
    "Re:Zero - Starting Life in Another World. Summoned from modern Japan to "
    "the fantasy kingdom of Lugunica with no combat abilities, he possesses "
    "the Return by Death ability, which resets time to a save point whenever "
    "he dies so he can protect Emilia and his allies."
)

CALIBRATION_NEG_DOC = (
    "Invoice #48291 issued on March 14 for twelve ergonomic mesh office chairs "
    "delivered to Warehouse B. Subtotal $420.00 plus freight handling fee; "
    "net payment is due within thirty days via wire transfer."
)


class RerankerAnchors(BaseModel):
    """Positive and negative reference scores for a specific reranker model."""

    neg_anchor: float = Field(
        description="Raw reranker score produced for an unrelated negative reference document.",
    )
    pos_anchor: float = Field(
        description="Raw reranker score produced for a direct positive reference document.",
    )


_calibration_cache: dict[tuple[str, str], RerankerAnchors] = {}


def get_cached_anchors(model_name: str | None = None) -> RerankerAnchors | None:
    """Return cached anchors for the active (or specified) reranker model, if present."""
    resolved_model = model_name or get_runtime_config().models_active.reranker_model
    return _calibration_cache.get((settings.RERANKER_BACKEND, resolved_model))


def clear_calibration_cache() -> None:
    """Clear all cached reranker calibration anchors."""
    _calibration_cache.clear()


async def calibrate_reranker(
    model_name: str | None = None,
    *,
    force: bool = False,
) -> RerankerAnchors | None:
    """Probe the configured reranker once per model to measure (neg_anchor, pos_anchor).

    Returns ``None`` if the reranker is disabled or if the probe fails / produces
    degenerate anchors so callers degrade gracefully without blocking startup or retrieval.
    """
    if not is_reranker_active():
        return None

    resolved_model = model_name or get_runtime_config().models_active.reranker_model
    cache_key = (settings.RERANKER_BACKEND, resolved_model)
    if not force and cache_key in _calibration_cache:
        return _calibration_cache[cache_key]

    try:
        response = await reranker_client(
            query=CALIBRATION_QUERY,
            documents=[CALIBRATION_POS_DOC, CALIBRATION_NEG_DOC],
            top_k=2,
        )
    except Exception as exc:
        logger.warning(
            "Reranker calibration probe failed for model '{}' ({}: {}). "
            "Falling back to unnormalized scores until a future probe succeeds.",
            resolved_model,
            type(exc).__name__,
            exc,
        )
        return None

    scores_by_index = {
        item["index"]: float(item["relevance_score"])
        for item in (response.results or [])
    }
    if 0 not in scores_by_index or 1 not in scores_by_index:
        logger.warning(
            "Reranker calibration probe returned incomplete results for model '{}': {}",
            resolved_model,
            scores_by_index,
        )
        return None

    pos_anchor = scores_by_index[0]
    neg_anchor = scores_by_index[1]
    if pos_anchor <= neg_anchor:
        logger.warning(
            "Degenerate reranker anchors for model '{}' (pos={:.6f} <= neg={:.6f}); "
            "skipping normalization.",
            resolved_model,
            pos_anchor,
            neg_anchor,
        )
        return None

    anchors = RerankerAnchors(neg_anchor=neg_anchor, pos_anchor=pos_anchor)
    _calibration_cache[cache_key] = anchors
    logger.info(
        "Calibrated reranker '{}' -> neg_anchor={:.6f}, pos_anchor={:.6f}",
        resolved_model,
        neg_anchor,
        pos_anchor,
    )
    return anchors


def normalize_score(score: float, anchors: RerankerAnchors | None) -> float:
    """Map a raw model score onto a universal [0.0, 1.0] scale using calibrated anchors."""
    if anchors is None or anchors.pos_anchor <= anchors.neg_anchor:
        return score
    scaled = (score - anchors.neg_anchor) / (anchors.pos_anchor - anchors.neg_anchor)
    return max(0.0, min(1.0, scaled))
