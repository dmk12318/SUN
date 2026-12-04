import asyncio
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from rich.console import Console
from pydantic import ValidationError

from src.models import (
    AIConfig,
    ClassificationResult,
    CollectionConfig,
    ContentAnalysis,
    ContentItem,
    DigestConfig,
    EnrichmentGateConfig,
    ProcessingConfig,
    ProcessingResult,
    ProfileSettingsConfig,
    SelectionConfig,
    SourceType,
    StageAIModel,
)
from src.orchestrator import HorizonOrchestrator
from test_enrichment_publication import pipeline as publication_pipeline


def make_item(
    item_id: str,
    score: float | None,
    *,
    tier: str | None = "T1",
    category: str | None = None,
    profile: str = "world",
) -> ContentItem:
    metadata: dict = {}
    if tier is not None:
        metadata["tier"] = tier
    if category is not None:
        metadata["category"] = category
    return ContentItem(
        id=item_id,
        source_type=SourceType.RSS,
        title=item_id,
        url=f"https://example.com/{item_id}",
        published_at=datetime.now(timezone.utc),
        metadata=metadata,
        profile=profile,
        processing=ProcessingResult(
            classification=ClassificationResult(profile=profile, method="source_override"),
            analysis=ContentAnalysis(score=score, reason="test", summary=item_id),
        ),
    )


def make_orchestrator(
    *,
    selection: SelectionConfig | None = None,
    profile_settings: dict | None = None,
    enrichment: EnrichmentGateConfig | None = None,
    ai: AIConfig | None = None,
) -> HorizonOrchestrator:
    orchestrator = HorizonOrchestrator.__new__(HorizonOrchestrator)
    orchestrator.config = SimpleNamespace(
        digest=DigestConfig(),
        processing=ProcessingConfig(
            profile_settings=profile_settings or {},
            selection=selection or SelectionConfig(),
            enrichment=enrichment or EnrichmentGateConfig(),
        ),
        collection=CollectionConfig(),
        ai=ai,
    )
    orchestrator.console = Console(record=True)
    return orchestrator


def test_no_tier_threshold_configured_keeps_every_item() -> None:
    orchestrator = make_orchestrator()
    item = make_item("low", 2.0, tier="T2")

    assert orchestrator.passes_profile_filter(item) is True


def test_tier_thresholds_apply_per_tier() -> None:
    orchestrator = make_orchestrator(
        selection=SelectionConfig(thresholds_by_tier={"T1": 6.0, "T2": 7.5})
    )

    assert orchestrator.passes_profile_filter(make_item("t1", 6.0, tier="T1")) is True
    assert orchestrator.passes_profile_filter(make_item("t1-low", 5.9, tier="T1")) is False
    assert orchestrator.passes_profile_filter(make_item("t2", 7.4, tier="T2")) is False
    assert orchestrator.passes_profile_filter(make_item("t2-ok", 7.5, tier="T2")) is True


def test_missing_tier_is_treated_as_t2() -> None:
    orchestrator = make_orchestrator(
        selection=SelectionConfig(thresholds_by_tier={"T1": 6.0, "T2": 7.5})
    )

    assert orchestrator.passes_profile_filter(make_item("x", 7.0, tier=None)) is False


def test_strictest_rule_wins_and_never_lowers_the_bar() -> None:
    orchestrator = make_orchestrator(
        selection=SelectionConfig(
            thresholds_by_tier={"T1": 6.0},
            category_thresholds={"tech": 8.0},
        ),
        profile_settings={"world": ProfileSettingsConfig(threshold=7.0)},
    )

    # tier 6.0 < category 8.0, profile 7.0 -> 8.0
    assert orchestrator.effective_threshold(make_item("a", 7.9, tier="T1", category="tech"), "world") == 8.0
    # profile 7.0 is stricter than tier 6.0 -> 7.0
    assert orchestrator.effective_threshold(make_item("b", 6.5, tier="T1"), "world") == 7.0


def test_explicit_threshold_argument_overrides_every_rule() -> None:
    orchestrator = make_orchestrator(
        selection=SelectionConfig(thresholds_by_tier={"T1": 6.0}),
        profile_settings={"world": ProfileSettingsConfig(threshold=9.0)},
    )
    item = make_item("a", 6.0, tier="T1")

    assert orchestrator.effective_threshold(item, "world", threshold=5.0) == 5.0
    assert orchestrator.passes_profile_filter(item, threshold=5.0) is True


def test_empty_selection_config_returns_none() -> None:
    orchestrator = make_orchestrator()

    assert orchestrator.effective_threshold(make_item("a", 1.0), "world") is None


def test_enrichment_gate_drops_items_below_min_score() -> None:
    gate = EnrichmentGateConfig(enabled=True, min_score=6.0)

    assert HorizonOrchestrator._passes_enrichment_gate(make_item("high", 6.0), gate)
    assert not HorizonOrchestrator._passes_enrichment_gate(make_item("low", 5.9), gate)


def test_enrichment_gate_without_scores_keeps_items_only_when_noop() -> None:
    noop = EnrichmentGateConfig(enabled=True, min_score=0.0)
    strict = EnrichmentGateConfig(enabled=True, min_score=6.0)
    scored_none = make_item("none", None)

    assert HorizonOrchestrator._passes_enrichment_gate(scored_none, noop)
    assert not HorizonOrchestrator._passes_enrichment_gate(scored_none, strict)


def test_enrichment_gate_max_items_caps_the_batch(monkeypatch) -> None:
    orchestrator = make_orchestrator(
        enrichment=EnrichmentGateConfig(max_items=2),
        ai=AIConfig(provider="deepseek", model="m", api_key_env="K"),
    )
    items = [make_item(f"item-{i}", 8.0) for i in range(5)]
    seen = []
    fake_client = SimpleNamespace(name="client")
    orchestrator.profiles = None
    orchestrator.storage = SimpleNamespace(summaries_dir=None)

    class FakeEnricher:
        def __init__(self, *args, **kwargs):
            pass

        async def enrich_batch(self, batch):
            seen.extend(batch)
            return SimpleNamespace(succeeded_count=len(batch), failed_count=0, failed_ids=[])

    monkeypatch.setattr("src.orchestrator.ContentEnricher", FakeEnricher)
    monkeypatch.setattr("src.orchestrator.create_ai_client", lambda config: fake_client)

    asyncio.run(orchestrator.enrich_items(items))

    assert [item.id for item in seen] == ["item-0", "item-1"]


def test_stage_config_layers_overrides_on_the_default() -> None:
    ai = AIConfig(
        provider="deepseek",
        model="default-model",
        api_key_env="DEEPSEEK_API_KEY",
        languages=["zh"],
        stage_models={
            "enrichment": StageAIModel(
                provider="openai",
                model="strong-model",
                api_key_env="OPENAI_API_KEY",
                max_tokens=8192,
                extra_body={"reasoning_effort": "high"},
            )
        },
    )

    stage = ai.stage_config("enrichment")

    assert stage.provider == "openai"
    assert stage.model == "strong-model"
    assert stage.api_key_env == "OPENAI_API_KEY"
    assert stage.max_tokens == 8192
    assert stage.extra_body == {"reasoning_effort": "high"}
    # Untouched fields keep the default value.
    assert stage.languages == ["zh"]


def test_stage_config_without_entry_returns_self() -> None:
    ai = AIConfig(provider="deepseek", model="m", api_key_env="K")

    assert ai.stage_config("scoring") is ai
    assert ai.stage_config(None) is ai


def test_ai_client_for_reuses_default_client_when_stage_unconfigured(monkeypatch) -> None:
    ai = AIConfig(provider="deepseek", model="m", api_key_env="K")
    orchestrator = make_orchestrator(ai=ai)
    calls = []

    monkeypatch.setattr(
        "src.orchestrator.create_ai_client",
        lambda config: calls.append(config) or SimpleNamespace(name="client"),
    )

    client = orchestrator.ai_client_for("scoring")

    assert client.name == "client"
    assert calls == [ai]


def test_ai_client_for_builds_a_stage_specific_client(monkeypatch) -> None:
    ai = AIConfig(
        provider="deepseek",
        model="m",
        api_key_env="K",
        stage_models={"scoring": StageAIModel(model="cheap-model")},
    )
    orchestrator = make_orchestrator(ai=ai)
    calls = []

    def factory(config):
        calls.append(config)
        return SimpleNamespace(name=config.model)

    monkeypatch.setattr("src.orchestrator.create_ai_client", factory)

    client = orchestrator.ai_client_for("scoring")

    assert client.name == "cheap-model"
    assert len(calls) == 1 and calls[0].model == "cheap-model"


@pytest.mark.parametrize("provider,model,key", [
    ("openai", "gpt-test", "OPENAI_API_KEY"),
    ("openai-chatgpt", "catalog-model", ""),
])
def test_stage_provider_switch_resets_private_settings(provider, model, key):
    ai = AIConfig(
        provider="deepseek", model="deepseek-test",
        base_url="https://api.deepseek.com", api_key_env="DEEPSEEK_API_KEY",
        provider_chain="deepseek,openai", extra_body={"old": True},
        azure_endpoint_env="OLD_ENDPOINT", api_version="old",
        chatgpt_account="old-account",
        stage_models={"enrichment": StageAIModel(provider=provider, model=model)},
    )
    stage = ai.stage_config("enrichment")
    assert stage.base_url is None
    assert stage.api_key_env == key
    assert stage.extra_body is None
    assert stage.chatgpt_account is None
    assert stage.azure_endpoint_env is None and stage.api_version is None
    assert stage.provider_chain is None


def test_explicit_stage_model_cannot_be_overruled_by_chain():
    ai = AIConfig(
        provider="deepseek", model="default", api_key_env="K",
        provider_chain="deepseek,openai",
        stage_models={"scoring": StageAIModel(model="stage-model")},
    )
    assert ai.stage_config("scoring").provider_chain is None
    assert ai.stage_config("scoring").model == "stage-model"
    assert ai.stage_config("writing") is ai


def test_null_stage_values_keep_unset_semantics():
    ai = AIConfig(
        provider="deepseek", model="default", api_key_env="K",
        base_url="https://api.deepseek.com", provider_chain="deepseek,openai",
        stage_models={
            "empty": StageAIModel(model=None, base_url=None),
            "same": StageAIModel(model="other", base_url=None),
            "switch": StageAIModel(provider="openai", base_url=None),
        },
    )
    assert ai.stage_config("empty") is ai
    assert ai.stage_config("same").base_url == ai.base_url
    assert ai.stage_config("switch").base_url is None


def test_stage_revalidates_chatgpt_and_azure_settings():
    ai = AIConfig(
        provider="deepseek", model="m", api_key_env="K",
        stage_models={
            "bad-chatgpt": StageAIModel(provider="openai-chatgpt", model=""),
            "azure": StageAIModel(provider="azure"),
        },
    )
    with pytest.raises(ValidationError):
        ai.stage_config("bad-chatgpt")
    stage = ai.stage_config("azure")
    assert stage.azure_endpoint_env == "AZURE_OPENAI_ENDPOINT"
    assert stage.api_version == "2024-10-21"
    # Invalid Azure-only settings must not survive a subsequent stage validation.
    stage.azure_endpoint_env = None
    stage.stage_models = {"scoring": StageAIModel(model="deployment")}
    with pytest.raises(ValidationError):
        stage.stage_config("scoring")


def test_disabled_enrichment_does_not_create_client(monkeypatch):
    orchestrator = make_orchestrator(enrichment=EnrichmentGateConfig(enabled=False))
    def unexpected(*args, **kwargs):
        pytest.fail("disabled enrichment created a client")
    monkeypatch.setattr("src.orchestrator.create_ai_client", unexpected)
    result = asyncio.run(orchestrator.enrich_items([make_item("kept", 6.5)]))
    assert result.succeeded_count == result.failed_count == 0


def test_merged_half_score_passes_exact_tier_boundary():
    from src.ai.analyzer import ContentAnalyzer
    item = make_item("boundary", 0, tier="T1_5")
    item.processing.analysis = ContentAnalyzer._merge_passes([
        ContentAnalysis(score=6, reason="a", summary="摘要"),
        ContentAnalysis(score=7, reason="b", summary="摘要"),
    ], None)
    orchestrator = make_orchestrator(
        selection=SelectionConfig(thresholds_by_tier={"T1_5": 6.5})
    )
    assert orchestrator.passes_profile_filter(item)
    item.processing.analysis.score = 6.49
    assert not orchestrator.passes_profile_filter(item)


def test_capped_shared_id_keeps_skipped_profile(publication_pipeline, monkeypatch):
    from src.ai.enricher import EnrichmentBatchResult

    orchestrator, items = publication_pipeline
    attempted, skipped = items
    skipped.id = attempted.id
    skipped.processing.classification.profile = "tech-blog"
    orchestrator.config.processing.enrichment.max_items = 1

    class FailingEnricher:
        def __init__(self, *args, **kwargs):
            pass

        async def enrich_batch(self, batch):
            assert len(batch) == 1 and batch[0] is attempted
            return EnrichmentBatchResult(failures={attempted.id: "failed"})

    monkeypatch.setattr(orchestrator, "ai_client_for", lambda stage: None)
    monkeypatch.setattr("src.orchestrator.ContentEnricher", FailingEnricher)
    asyncio.run(orchestrator.run())
    summary_path, = orchestrator.storage.summaries_dir.glob("*.md")
    summary = summary_path.read_text(encoding="utf-8")
    assert str(skipped.url) in summary
    assert str(attempted.url) not in summary
    assert "Original English title 1" in summary
    delivery = orchestrator.webhook_notifier.send_daily_summary.await_args.kwargs
    assert delivery["important_items"] == [skipped]
