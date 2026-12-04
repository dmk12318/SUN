"""Regression for the 2026-12-04 live-smoke content findings.

Fixture ``stat-pharmalittle-rss-2026-12-04.html`` is the raw RSS body of a
historical STAT News sample captured on 2026-12-04 (not fresh content). The
smoke run scored it 1.7/1.9 because prefix sampling of the uncleaned HTML only
exposed newsletter small talk; the FDA and Roche facts start after char 1795.
"""

from pathlib import Path
from unittest.mock import MagicMock

from src.processing.content import select_content
from src.processing.profiles import ProfileContent, ProfileRegistry
from src.scrapers.rss import RSSScraper

FIXTURE = Path(__file__).parent / "fixtures" / "stat-pharmalittle-rss-2026-12-04.html"
KEY_FACTS = ("Food and Drug Administration", "messenger RNA", "Roche", "ransom")
DOMAINS = ("world", "business", "tech", "science", "health", "culture", "sports")


def _clean(raw: str) -> str:
    scraper = RSSScraper([], MagicMock())
    return scraper._extract_content({"content": [{"type": "text/html", "value": raw}]})


def test_stat_rss_html_is_cleaned_and_facts_survive() -> None:
    cleaned = _clean(FIXTURE.read_text(encoding="utf-8"))

    assert "<p" not in cleaned
    assert "<a href" not in cleaned
    assert "&#x2014;" not in cleaned
    assert len(cleaned) < 2500  # raw HTML is 3756 chars; clean text ~2200
    for fact in KEY_FACTS:
        assert fact in cleaned, fact


def test_stat_facts_reach_analysis_input_with_production_defaults() -> None:
    cleaned = _clean(FIXTURE.read_text(encoding="utf-8"))
    defaults = ProfileContent()

    selected = select_content(cleaned, defaults.analysis_max_chars, defaults.sampling)

    for fact in KEY_FACTS:
        assert fact in selected, fact


def test_plain_text_summary_passes_through_unchanged() -> None:
    assert _clean("Short summary from feed.") == "Short summary from feed."


def test_html_entities_are_decoded() -> None:
    assert _clean("<p>FDA &amp; Roche &#x2014; details</p>") == "FDA & Roche — details"


def test_seven_domain_profiles_use_clean_budget_defaults() -> None:
    root = Path(__file__).resolve().parents[1]
    registry = ProfileRegistry.load(root / "profiles", "world")

    for domain in DOMAINS:
        content = registry.get(domain).definition.content
        assert content.analysis_max_chars == 2000, domain
        assert content.sampling == "head-middle-tail", domain
