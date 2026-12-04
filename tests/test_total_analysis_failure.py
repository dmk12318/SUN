"""Total AI analysis failure must abort instead of publishing an empty digest.

Regression for the 2026-12-04 first daily run: all 497 model requests failed
with connection errors, yet the workflow exited 0 and published an empty
digest to Pages and DingTalk as if it were a quiet news day.
"""

import asyncio
from datetime import datetime, timezone

import pytest

from src.models import (
    ClassificationResult,
    Config,
    ContentAnalysis,
    ContentItem,
    ProcessingResult,
)
from src.orchestrator import HorizonOrchestrator
from src.storage.manager import StorageManager
from test_scoring import registry, scoring_config


def _config() -> Config:
    return Config.model_validate({
        "ai": {
            "provider": "deepseek", "model": "offline", "api_key_env": "UNUSED",
            "languages": ["zh"],
        },
        "sources": {},
        "processing": {
            "default_profile": "probe",
            "profile_settings": {"probe": {"topic_dedup": False}},
            "selection": {"score_passes": 2, "thresholds_by_tier": {"T1_5": 6.5}},
            "enrichment": {"enabled": False},
        },
        "digest": {
            "group_by": "profile", "default_group_limit": 1, "max_items": 4,
            "category_groups": {"probe": {"limit": 3, "categories": ["probe"]}},
        },
    })


def _items(count: int) -> list[ContentItem]:
    return [
        ContentItem(
            id=f"rss:item-{i}", source_type="rss", title=f"Item {i}",
            url=f"https://example.com/{i}", content="News body",
            published_at=datetime.now(timezone.utc), profile="auto",
            metadata={"tier": "T1_5", "category": "probe"},
        )
        for i in range(count)
    ]


def _fail_analysis(item: ContentItem) -> None:
    item.processing = ProcessingResult(
        classification=ClassificationResult(profile="probe", method="source_override"),
        analysis=ContentAnalysis(score=None, reason="Analysis failed", summary=item.title),
    )


def test_total_analysis_failure_aborts_before_publication(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    profiles = registry(tmp_path / "profiles", scoring_config())
    orchestrator = HorizonOrchestrator(
        _config(), StorageManager(str(tmp_path / "data")), profiles=profiles,
    )
    items = _items(3)

    async def fetch(since):
        return items

    async def analyze(batch):
        for item in batch:
            _fail_analysis(item)
        return batch

    monkeypatch.setattr(orchestrator, "fetch_all_sources", fetch)
    monkeypatch.setattr(orchestrator, "analyze_items", analyze)

    with pytest.raises(RuntimeError, match="All 3 AI analyses failed"):
        asyncio.run(orchestrator.run(force_hours=24))

    assert not list((tmp_path / "data/summaries").glob("*.md"))
    assert not list((tmp_path / "docs/_posts").glob("*.md"))


def test_partial_analysis_failure_still_publishes(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    profiles = registry(tmp_path / "profiles", scoring_config())
    orchestrator = HorizonOrchestrator(
        _config(), StorageManager(str(tmp_path / "data")), profiles=profiles,
    )
    items = _items(2)

    async def fetch(since):
        return items

    async def analyze(batch):
        _fail_analysis(batch[0])
        batch[1].processing = ProcessingResult(
            classification=ClassificationResult(profile="probe", method="source_override"),
            analysis=ContentAnalysis(
                score=9.0, reason="ok", summary="中文摘要", tags=[],
            ),
        )
        return batch

    monkeypatch.setattr(orchestrator, "fetch_all_sources", fetch)
    monkeypatch.setattr(orchestrator, "analyze_items", analyze)

    asyncio.run(orchestrator.run(force_hours=24))

    assert list((tmp_path / "data/summaries").glob("*.md"))
