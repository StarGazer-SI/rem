from __future__ import annotations

import pytest

from clients import classifier_client as clf_mod
from clients.classifier_client import (
    ZeroShotClassificationResult,
    classify_zero_shot,
    clear_classifier_cache,
    init_classifier_client,
    resolve_classifier_device,
)
from core.settings import settings


@pytest.fixture(autouse=True)
def _reset_classifier_cache():
    clear_classifier_cache()
    yield
    clear_classifier_cache()


def test_resolve_classifier_device_cpu_override() -> None:
    label, idx = resolve_classifier_device("cpu")
    assert label == "cpu"
    assert idx == -1


@pytest.mark.asyncio
async def test_classify_zero_shot_returns_normalized_probabilities(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict] = []

    def _fake_pipeline(text, candidate_labels, hypothesis_template, multi_label):
        calls.append(
            {
                "text": text,
                "candidate_labels": list(candidate_labels),
                "hypothesis_template": hypothesis_template,
                "multi_label": multi_label,
            }
        )
        return {
            "sequence": text,
            "labels": [candidate_labels[0], candidate_labels[1]],
            "scores": [0.91, 0.09],
        }

    monkeypatch.setattr(settings, "WORKSPACE_CLASSIFIER_ENABLED", True)
    monkeypatch.setattr(
        clf_mod,
        "_load_zero_shot_pipeline",
        lambda model_name, requested_device=None: (_fake_pipeline, "cpu"),
    )

    result = await classify_zero_shot(
        "Can someone summarize Q3 revenue?",
        ["ai_request", "human_chat"],
    )

    assert isinstance(result, ZeroShotClassificationResult)
    assert result.device == "cpu"
    assert result.score_for("ai_request") == pytest.approx(0.91)
    assert result.score_for("human_chat") == pytest.approx(0.09)
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_classify_zero_shot_fails_closed_when_disabled_or_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "WORKSPACE_CLASSIFIER_ENABLED", False)
    res_disabled = await classify_zero_shot("hello", ["a", "b"])
    assert res_disabled is None

    monkeypatch.setattr(settings, "WORKSPACE_CLASSIFIER_ENABLED", True)
    monkeypatch.setattr(
        clf_mod,
        "_load_zero_shot_pipeline",
        lambda model_name, requested_device=None: (None, "cpu"),
    )
    res_missing = await classify_zero_shot("hello", ["a", "b"])
    assert res_missing is None


@pytest.mark.asyncio
async def test_classify_zero_shot_fails_closed_on_runtime_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _boom(*_args, **_kwargs):
        raise RuntimeError("CUDA OOM")

    monkeypatch.setattr(settings, "WORKSPACE_CLASSIFIER_ENABLED", True)
    monkeypatch.setattr(
        clf_mod,
        "_load_zero_shot_pipeline",
        lambda model_name, requested_device=None: (_boom, "cpu"),
    )

    res = await classify_zero_shot("Check Q3 revenue", ["a", "b"])
    assert res is None


@pytest.mark.asyncio
async def test_init_classifier_client_preloads_when_enabled_and_skips_when_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loaded_calls: list[tuple[str, str | None]] = []

    def _fake_loader(model_name: str, requested_device: str | None = None):
        loaded_calls.append((model_name, requested_device))
        return object(), "cpu"

    monkeypatch.setattr(clf_mod, "_load_zero_shot_pipeline", _fake_loader)

    monkeypatch.setattr(settings, "WORKSPACE_CLASSIFIER_ENABLED", False)
    assert await init_classifier_client() is False
    assert loaded_calls == []

    monkeypatch.setattr(settings, "WORKSPACE_CLASSIFIER_ENABLED", True)
    assert await init_classifier_client() is True
    assert len(loaded_calls) == 1
    assert loaded_calls[0][0] == settings.WORKSPACE_CLASSIFIER_MODEL_NAME

    monkeypatch.setattr(
        clf_mod,
        "_load_zero_shot_pipeline",
        lambda model_name, requested_device=None: (None, "cpu"),
    )
    assert await init_classifier_client() is False
