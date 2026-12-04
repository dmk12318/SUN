from datetime import datetime, timezone

from src.models import ContentItem, PrefilterConfig, SourceType
from src.processing.prefilter import Prefilter


def make_item(
    item_id: str = "rss:test:1",
    *,
    title: str = "A headline",
    content: str | None = "Body text",
    metadata: dict | None = None,
    source_type: SourceType = SourceType.RSS,
) -> ContentItem:
    return ContentItem(
        id=item_id,
        source_type=source_type,
        title=title,
        url="https://example.com/a",
        content=content,
        published_at=datetime.now(timezone.utc),
        metadata=metadata or {},
    )


def test_disabled_prefilter_keeps_everything() -> None:
    cfg = PrefilterConfig(enabled=False, deny_tiers=["EXCLUDE"])
    items = [make_item(metadata={"tier": "EXCLUDE"})]

    result = Prefilter(cfg).apply(items)

    assert result.items == items
    assert result.blocked == {}


def test_denied_tier_is_dropped() -> None:
    cfg = PrefilterConfig(deny_tiers=["EXCLUDE"])
    kept = make_item("kept", metadata={"tier": "T1"})
    dropped = make_item("dropped", metadata={"tier": "EXCLUDE"})

    result = Prefilter(cfg).apply([kept, dropped])

    assert [item.id for item in result.items] == ["kept"]
    assert result.blocked == {"tier": 1}
    assert result.blocked_samples == [("tier", "dropped")]


def test_exemption_beats_every_other_rule() -> None:
    cfg = PrefilterConfig(
        deny_tiers=["EXCLUDE"],
        deny_categories=["sports"],
        block_title_keywords=["sponsored"],
        block_keywords=["buy now"],
        require_content=True,
        allow_if_matches=["breaking"],
    )
    item = make_item(
        title="Breaking: sponsored deal",
        content="Buy now",
        metadata={"tier": "EXCLUDE", "category": "sports"},
    )

    result = Prefilter(cfg).apply([item])

    assert result.items == [item]
    assert result.blocked == {}


def test_category_allow_list_rejects_unknown_categories() -> None:
    cfg = PrefilterConfig(allow_categories=["world"])
    world = make_item("world", metadata={"category": "world"})
    tech = make_item("tech", metadata={"category": "tech"})
    unknown = make_item("unknown")

    result = Prefilter(cfg).apply([world, tech, unknown])

    assert [item.id for item in result.items] == ["world"]
    assert result.blocked == {"category_not_allowed": 2}


def test_title_keyword_only_matches_title() -> None:
    cfg = PrefilterConfig(block_title_keywords=["sponsored"])
    title_hit = make_item("title", title="Sponsored post")
    body_hit = make_item("body", title="Real news", content="sponsored content")

    result = Prefilter(cfg).apply([title_hit, body_hit])

    assert [item.id for item in result.items] == ["body"]
    assert result.blocked == {"title_keyword": 1}


def test_block_keyword_matches_title_or_body() -> None:
    cfg = PrefilterConfig(block_keywords=["buy now"])
    hit = make_item("hit", title="Deal", content="Buy now and save")
    miss = make_item("miss", title="Deal", content="Policy change announced")

    result = Prefilter(cfg).apply([hit, miss])

    assert [item.id for item in result.items] == ["miss"]
    assert result.blocked == {"keyword": 1}


def test_require_content_drops_empty_bodies() -> None:
    cfg = PrefilterConfig(require_content=True)
    empty = make_item("empty", content="")
    blank = make_item("blank", content="   ")
    full = make_item("full", content="Something")

    result = Prefilter(cfg).apply([empty, blank, full])

    assert [item.id for item in result.items] == ["full"]
    assert result.blocked == {"no_content": 2}


def test_min_engagement_only_applies_to_configured_source_types() -> None:
    cfg = PrefilterConfig(min_engagement={"hackernews": 100})
    low = make_item(
        "low", metadata={"score": 40}, source_type=SourceType.HACKERNEWS
    )
    high = make_item(
        "high", metadata={"score": 400}, source_type=SourceType.HACKERNEWS
    )
    unscored = make_item("rss", metadata={"score": 1}, source_type=SourceType.RSS)

    result = Prefilter(cfg).apply([low, high, unscored])

    assert [item.id for item in result.items] == ["high", "rss"]
    assert result.blocked == {"low_engagement": 1}


def test_blocked_samples_are_capped() -> None:
    cfg = PrefilterConfig(deny_tiers=["EXCLUDE"])
    items = [
        make_item(f"item-{index}", metadata={"tier": "EXCLUDE"}) for index in range(80)
    ]

    result = Prefilter(cfg).apply(items)

    assert result.items == []
    assert result.blocked == {"tier": 80}
    assert len(result.blocked_samples) == 50
