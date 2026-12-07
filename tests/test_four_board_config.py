"""Offline contract checks for the production four-board example config."""

import json
from pathlib import Path

from src.models import Config
from src.processing import ProfileRegistry


ROOT = Path(__file__).resolve().parents[1]
AXES = ("sig", "nov", "cred", "reson", "act")
WEIGHTS = {
    "world": (4, 2, 2, 2, 0),
    "business": (3, 1, 2, 3, 1),
    "tech": (2, 3, 1, 2, 2),
    "science": (5, 3, 1, 0, 1),
    "health": (4, 2, 3, 1, 0),
    "culture": (2, 2, 1, 3, 2),
    "sports": (3, 1, 2, 3, 1),
    "military": (4, 2, 2, 2, 0),
}
# Boards dropped from the digest: their sources are disabled.
RETIRED_CATEGORIES = {"health", "culture", "sports"}
DISABLED_RSS = {
    "The Guardian World",
    "The Guardian Culture",
    "The Guardian Sport",
    "财新网",
    "机器之心",
    "36氪",
    "Scientific American",
    "WHO News",
    "ESPN Top News",
}
# category retains the source's original beat; profile="auto" handles crossovers.
CHINESE_RSS = {
    "联合早报 国际": (
        "https://plink.anyfeeder.com/zaobao/realtime/world", "world", "T1"
    ),
    "华尔街见闻": (
        "https://dedicated.wallstreetcn.com/rss.xml", "business", "T1_5"
    ),
    "BBC 中文": (
        "https://feeds.bbci.co.uk/zhongwen/simp/rss.xml", "world", "T1"
    ),
    "DW 中文": ("https://rss.dw.com/rdf/rss-chi-all", "world", "T1"),
    "纽约时报中文网": ("https://cn.nytimes.com/rss/", "world", "T1"),
    "界面新闻": (
        "https://a.jiemian.com/index.php?m=article&a=rss", "business", "T1_5"
    ),
    "量子位": ("https://www.qbitai.com/feed", "tech", "T1_5"),
    "InfoQ 中文": ("https://www.infoq.cn/feed", "tech", "T1_5"),
}


def example_data() -> dict:
    # Never read ignored data/config.json: this contract must run in a clean clone.
    return json.loads((ROOT / "data/config.example.json").read_text(encoding="utf-8"))


def rss_by_name() -> dict:
    feeds = example_data()["sources"]["rss"]
    result = {feed["name"]: feed for feed in feeds}
    assert len(result) == len(feeds), "RSS names must be unique"
    return result


def test_example_schema_and_profile_references() -> None:
    config = Config.model_validate(example_data())
    registry = ProfileRegistry.load(
        ROOT / config.processing.profiles_dir, config.processing.default_profile
    )

    assert registry.ids == set(WEIGHTS)
    assert config.processing.default_profile == "world"
    registry.validate_source_references(config.sources.model_dump(mode="json"))
    registry.validate_digest_references(config.digest)
    for profile_id in config.processing.profile_settings:
        registry.get(profile_id)


def test_every_content_type_uses_its_domain_fixed_weights() -> None:
    registry = ProfileRegistry.load(ROOT / "profiles", "world")
    for domain, vector in WEIGHTS.items():
        scoring = registry.get(domain).definition.scoring
        assert scoring is not None, domain
        assert set(scoring.type_weights) == set(scoring.content_types), domain
        expected = dict(zip(AXES, vector))
        for content_type, weights in scoring.type_weights.items():
            assert weights == expected, (domain, content_type)


def test_default_and_scoring_use_chatgpt_plan_terra_high() -> None:
    config = Config.model_validate(example_data())
    assert config.ai.provider == "openai-chatgpt"
    assert config.ai.model == "gpt-6.1-terra"
    assert config.ai.reasoning_effort == "high"
    assert config.ai.api_key_env == ""
    scoring = config.ai.stage_config("scoring")
    assert scoring.provider == "openai-chatgpt"
    assert scoring.model == "gpt-6.1-terra"
    assert scoring.reasoning_effort == "high"
    assert scoring.api_key_env == ""
    assert config.ai.languages == ["zh"]


def test_four_board_quotas_and_science_folds_into_tech() -> None:
    digest = example_data()["digest"]
    expected = {"world": 12, "business": 10, "military": 8, "tech": 10}
    assert digest["max_items"] == 45
    assert digest["group_by"] == "profile"
    assert digest["profile_order"] == ["world", "business", "military", "tech"]
    assert set(digest["category_groups"]) == set(expected)
    for board, limit in expected.items():
        assert digest["category_groups"][board]["limit"] == limit
    assert digest["category_groups"]["world"]["categories"] == ["world"]
    assert digest["category_groups"]["business"]["categories"] == ["business"]
    assert digest["category_groups"]["military"]["categories"] == ["military"]
    # Science is folded into the tech board.
    assert digest["category_groups"]["tech"]["categories"] == ["tech", "science"]
    assert digest["category_groups"]["world"]["name"] == "时政"
    assert digest["category_groups"]["business"]["name"] == "财经"
    assert digest["category_groups"]["military"]["name"] == "军事"
    assert digest["category_groups"]["tech"]["name"] == "科技"
    # Stragglers fold into world so only four boards render.
    assert digest["default_group"] == "world"
    assert digest["default_group_limit"] == 3


def test_named_unavailable_and_retired_category_feeds_are_disabled() -> None:
    feeds = rss_by_name()
    assert DISABLED_RSS <= feeds.keys()
    disabled = {name for name, feed in feeds.items() if not feed["enabled"]}
    assert DISABLED_RSS <= disabled
    # Every health/culture/sports source is disabled (boards retired).
    for name, feed in feeds.items():
        if feed["category"] in RETIRED_CATEGORIES:
            assert not feed["enabled"], name
    # No enabled feed belongs to a retired category.
    assert not any(
        feed["enabled"] and feed["category"] in RETIRED_CATEGORIES
        for feed in feeds.values()
    )


def test_eight_chinese_feeds_have_confirmed_urls_tiers_and_original_categories() -> None:
    feeds = rss_by_name()
    assert len(CHINESE_RSS) == 8
    for name, (url, category, tier) in CHINESE_RSS.items():
        feed = feeds[name]
        assert feed["enabled"] is True, name
        assert feed["url"] == url, name
        assert feed["category"] == category, name
        assert feed["tier"] == tier, name
        assert feed["profile"] == "auto", name


def test_nyt_paywall_has_no_full_text_extractor() -> None:
    nyt = rss_by_name()["纽约时报中文网"]
    assert nyt["url"] == "https://cn.nytimes.com/rss/"
    assert "content_extractor" not in nyt


def test_chinese_feeds_full_text_extraction_matches_probe_verification() -> None:
    # 2026-12-04 zero-AI probe verified trafilatura on these four open sources.
    verified = {"BBC 中文", "界面新闻", "量子位", "InfoQ 中文"}
    feeds = rss_by_name()
    for name in CHINESE_RSS:
        if name in verified:
            assert feeds[name].get("content_extractor") == "trafilatura", name
        else:
            assert "content_extractor" not in feeds[name], name


def test_all_rss_use_existing_auto_routing_without_candidate_restrictions() -> None:
    feeds = rss_by_name()
    assert feeds
    for name, feed in feeds.items():
        assert feed["profile"] == "auto", name
        assert feed["category"] in WEIGHTS, name


def test_all_stages_on_chatgpt_plan_with_sol_enrichment() -> None:
    data = example_data()
    config = Config.model_validate(data)
    assert data["processing"]["enrichment"] == {
        "enabled": True, "min_score": 6.0, "max_items": 45,
    }
    assert data["ai"]["stage_models"] == {
        "enrichment": {"model": "gpt-6.1-sol", "reasoning_effort": "high"},
    }
    for stage in (None, "classification", "scoring"):
        effective = config.ai.stage_config(stage)
        assert effective.provider == "openai-chatgpt", stage
        assert effective.model == "gpt-6.1-terra", stage
        assert effective.reasoning_effort == "high", stage
        assert effective.api_key_env == "", stage
        assert not effective.provider_chain, stage
    enrichment = config.ai.stage_config("enrichment")
    assert enrichment.provider == "openai-chatgpt"
    assert enrichment.model == "gpt-6.1-sol"
    assert enrichment.reasoning_effort == "high"
    assert enrichment.api_key_env == ""
    assert not enrichment.provider_chain
    assert config.prefilter.enabled is True
    assert config.prefilter.ai_relevance is False


def test_two_pass_axes_scoring_and_tier_thresholds_are_preserved() -> None:
    selection = example_data()["processing"]["selection"]
    assert selection["score_mode"] == "axes"
    assert selection["score_passes"] == 2
    assert selection["thresholds_by_tier"] == {"T1": 6.0, "T1_5": 6.5, "T2": 7.5}


def test_compatibility_delivery_sections_remain_disabled_without_webhook_secret() -> None:
    data = example_data()
    for section in ("webhook", "email", "wechat"):
        assert data[section]["enabled"] is False
    assert data["webhook"]["platform"] == "dingtalk"
    assert data["webhook"]["url_env"] == "HORIZON_WEBHOOK_URL"
    assert not data["webhook"].get("url")
