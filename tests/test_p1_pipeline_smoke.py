"""Offline run-to-Markdown regression: only fetching and AI are simulated."""

import asyncio
import json
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from src.ai.enricher import EnrichmentBatchResult
from src.models import Config, ContentArtifact, ContentBlock, ContentItem
from src.orchestrator import HorizonOrchestrator
from src.storage.manager import StorageManager
from test_scoring import registry, scoring_config


@pytest.mark.parametrize("mode", ["disabled", "cap", "cap-failure", "threshold", "partial-failure", "failure"])
def test_offline_run_keeps_intentional_skips(tmp_path, monkeypatch, mode):
    monkeypatch.chdir(tmp_path)

    def no_network(*args, **kwargs):
        pytest.fail("offline smoke attempted network access")

    monkeypatch.setattr("socket.getaddrinfo", no_network)
    monkeypatch.setattr("httpx.AsyncClient.send", no_network)
    profiles = registry(tmp_path / "profiles", scoring_config())
    config = Config.model_validate({
        "ai": {
            "provider": "deepseek", "model": "offline", "api_key_env": "UNUSED",
            "languages": ["zh"],
        },
        "sources": {},
        "processing": {
            "default_profile": "probe",
            "profile_settings": {"probe": {"topic_dedup": False}},
            "selection": {"score_passes": 2, "thresholds_by_tier": {"T1_5": 6.5}},
            "enrichment": {
                "enabled": mode != "disabled",
                "min_score": 8 if mode == "threshold" else 0,
                "max_items": 1 if mode in {"cap", "cap-failure"} else None,
            },
        },
        "prefilter": {"block_title_keywords": ["blocked"]},
        "digest": {
            "group_by": "profile", "default_group_limit": 1, "max_items": 4,
            "category_groups": {"probe": {"limit": 3, "categories": ["probe"]}},
        },
    })
    orchestrator = HorizonOrchestrator(
        config, StorageManager(str(tmp_path / "data")), profiles=profiles,
    )
    items = [
        ContentItem(
            id=f"rss:{name}", source_type="rss", title=f"English {name}",
            url=f"https://example.com/{name}", content="News body",
            published_at=datetime.now(timezone.utc), profile="auto",
            metadata={"tier": "T1_5", "category": "original-source-category"},
        )
        for name in ["high", "boundary", "third", "quota", "low", "blocked"]
    ]
    duplicate = items[0].model_copy(update={"id": "rss:duplicate"})
    fetched = items + [duplicate]

    async def fetch(since):
        return fetched

    monkeypatch.setattr(orchestrator, "fetch_all_sources", fetch)
    analyzed = []
    analyze_items = orchestrator.analyze_items

    async def observe_analysis(batch):
        result = await analyze_items(batch)
        analyzed.extend(result)
        return result

    monkeypatch.setattr(orchestrator, "analyze_items", observe_analysis)
    calls = []
    classifications = []
    pass_counts = {}

    async def complete(**kwargs):
        if '"axes"' not in kwargs["system"]:
            classifications.append(kwargs)
            return json.dumps({"profile": "probe", "confidence": 0.9, "reason": "按内容归属"})
        calls.append(kwargs)
        name = next(name for name in ["high", "boundary", "third", "quota", "low"]
                    if f"English {name}" in kwargs["user"])
        count = pass_counts.get(name, 0)
        pass_counts[name] = count + 1
        value = {"high": 9, "boundary": 6 + count, "third": 7, "quota": 6 + count, "low": 5}[name]
        return json.dumps({
            "axes": dict.fromkeys(("sig", "nov", "cred", "reson", "act"), value),
            "content_type": "world_event", "reason": "有据可查",
            "summary": f"中文摘要{name}",
        })

    monkeypatch.setattr(
        "src.orchestrator.create_ai_client",
        lambda config: SimpleNamespace(complete=complete),
    )
    enriched = []

    class FakeEnricher:
        def __init__(self, *args, **kwargs):
            assert mode != "disabled"

        async def enrich_batch(self, batch):
            result = EnrichmentBatchResult()
            for index, item in enumerate(batch):
                enriched.append(item.id)
                if mode in {"failure", "cap-failure"} or (mode == "partial-failure" and index == 0):
                    result.failures[item.id] = "simulated real enrichment failure"
                    continue
                item.processing.artifacts["zh"] = ContentArtifact(
                    language="zh", title=f"中文标题{item.id}",
                    blocks=[ContentBlock(id="summary", title="摘要", content="补充内容", primary=True)],
                )
                result.succeeded_ids.append(item.id)
            return result

    monkeypatch.setattr("src.orchestrator.ContentEnricher", FakeEnricher)
    if mode == "failure":
        # Degraded publication: a dead enrichment stage publishes the scored
        # items analysis-only instead of aborting the whole digest.
        asyncio.run(orchestrator.run(force_hours=24))
        summaries = list((tmp_path / "data/summaries").glob("*.md"))
        assert len(summaries) == 1
        text = summaries[0].read_text(encoding="utf-8")
        assert "example.com/high" in text
        assert "补充内容" not in text
        return

    asyncio.run(orchestrator.run(force_hours=24))
    summaries = list((tmp_path / "data/summaries").glob("*.md"))
    posts = list((tmp_path / "docs/_posts").glob("*.md"))
    assert len(summaries) == len(posts) == 1
    summary = summaries[0].read_text(encoding="utf-8")
    assert summary in posts[0].read_text(encoding="utf-8") or summary.split("\n", 1)[1].strip() in posts[0].read_text(encoding="utf-8")
    assert pass_counts == dict.fromkeys(["high", "boundary", "third", "quota", "low"], 2)
    assert len(calls) == 10
    assert len(classifications) == 5
    assert all(item.processing.classification.method == "ai_match" for item in analyzed)
    assert all(item.processing.classification.confidence == 0.9 for item in analyzed)
    assert all("Chinese" in call["system"] for call in calls)
    assert "English quota" not in summary and "English low" not in summary
    assert "English blocked" not in summary
    if mode in {"partial-failure", "cap-failure"}:
        assert "example.com/high" not in summary
    else:
        assert "example.com/high" in summary
    assert "example.com/boundary" in summary and "example.com/third" in summary
    if mode in {"disabled", "cap", "cap-failure", "threshold"}:
        assert "中文摘要" in summary
        # No extra translation call: skipped English titles remain untranslated.
        assert "English boundary" in summary
    assert len(enriched) == {"disabled": 0, "cap": 1, "cap-failure": 1, "threshold": 1, "partial-failure": 3}[mode]
