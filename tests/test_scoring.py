import asyncio
import json
from datetime import datetime, timezone
from pathlib import Path

import pytest
from pydantic import ValidationError

from src.ai.analyzer import ContentAnalyzer
from src.ai.prompting.analysis import analysis_system_prompt, uses_axis_scoring
from src.ai.scoring import complete_axes, resolve_weights, weighted_score
from src.models import ContentItem, SourceType
from src.processing import ProfileRegistry
from src.processing.profiles import ScoringConfig

PROFILE_ROOT = Path(__file__).resolve().parents[1] / "profiles"


def scoring_config() -> ScoringConfig:
    return ScoringConfig(
        axes={"sig": "substance", "nov": "novelty", "cred": "credibility",
              "reson": "resonance", "act": "actionability"},
        content_types=["world_event", "analysis"],
        default_type="world_event",
        type_weights={
            "world_event": {"sig": 4, "nov": 2, "cred": 2, "reson": 2, "act": 0},
            "analysis": {"sig": 2, "nov": 3, "cred": 1, "reson": 3, "act": 1},
        },
    )


def test_weighted_score_uses_type_weights_and_normalises() -> None:
    scoring = scoring_config()
    axes = {"sig": 10, "nov": 10, "cred": 10, "reson": 10, "act": 10}

    assert weighted_score(axes, "world_event", scoring) == 10.0


def test_weighted_score_ignores_unweighted_axes() -> None:
    scoring = scoring_config()
    # act has weight 0 for world_event, so raising it must not change the score.
    baseline = weighted_score({"sig": 5}, "world_event", scoring)
    with_act = weighted_score({"sig": 5, "act": 10}, "world_event", scoring)

    # sig=5 * weight 4, normalised by total weight 10 -> 2.0
    assert baseline == with_act == 2.0


def test_weighted_score_falls_back_to_default_type() -> None:
    scoring = scoring_config()
    axes = {"sig": 8, "nov": 8, "cred": 8, "reson": 8, "act": 8}

    assert weighted_score(axes, "unknown_type", scoring) == weighted_score(
        axes, "world_event", scoring
    )


def test_weighted_score_treats_missing_axes_as_zero() -> None:
    scoring = scoring_config()

    assert weighted_score({}, "world_event", scoring) == 0.0


def test_complete_axes_fills_every_canonical_axis() -> None:
    assert complete_axes({"sig": 3}) == {
        "sig": 3, "nov": 0, "cred": 0, "reson": 0, "act": 0
    }


def test_resolve_weights_returns_default_for_missing_type() -> None:
    scoring = scoring_config()

    assert resolve_weights(None, scoring) == scoring.type_weights["world_event"]


def test_scoring_config_rejects_unknown_default_type() -> None:
    with pytest.raises(ValidationError):
        ScoringConfig(
            content_types=["a"],
            default_type="missing",
            type_weights={"a": {"sig": 1}},
        )


def test_scoring_config_rejects_all_zero_weights() -> None:
    with pytest.raises(ValidationError):
        ScoringConfig(
            content_types=["a"],
            default_type="a",
            type_weights={"a": {"sig": 0}},
        )


def test_scoring_config_rejects_unknown_axis_names() -> None:
    with pytest.raises(ValidationError):
        ScoringConfig(
            axes={"sig": "substance"},
            content_types=["a"],
            default_type="a",
            type_weights={"a": {"bogus": 1}},
        )


def make_item(profile: str = "world", item_id: str = "rss:test:1") -> ContentItem:
    return ContentItem(
        id=item_id,
        source_type=SourceType.RSS,
        title="Item",
        url="https://example.com/item",
        content="Body",
        published_at=datetime(2026, 4, 26, tzinfo=timezone.utc),
        profile=profile,
    )


def registry(tmp_path: Path, scoring: ScoringConfig | None) -> ProfileRegistry:
    """Build a one-profile registry whose scoring block is optional."""
    profile_dir = tmp_path / "probe"
    profile_dir.mkdir(parents=True)
    definition = {
        "id": "probe",
        "name": "Probe",
        "match": "match.md",
        "analysis": "analysis.md",
        "enrichment": {
            "prompt": "enrichment.md",
            "blocks": [{"id": "summary", "type": "section", "primary": True}],
        },
    }
    if scoring is not None:
        definition["scoring"] = scoring.model_dump()
    (profile_dir / "profile.json").write_text(json.dumps(definition), encoding="utf-8")
    (profile_dir / "match.md").write_text("match", encoding="utf-8")
    (profile_dir / "analysis.md").write_text("policy", encoding="utf-8")
    (profile_dir / "enrichment.md").write_text("enrich", encoding="utf-8")
    return ProfileRegistry.load(tmp_path, "probe")


def test_axis_scoring_detection_follows_profile_config(tmp_path: Path) -> None:
    with_scoring = registry(tmp_path / "a", scoring_config())
    without = registry(tmp_path / "b", None)

    assert uses_axis_scoring(with_scoring.get("probe")) is True
    assert uses_axis_scoring(without.get("probe")) is False


def test_system_prompt_requests_axes_when_profile_has_scoring(tmp_path: Path) -> None:
    profile = registry(tmp_path, scoring_config()).get("probe")

    prompt = analysis_system_prompt(profile)

    assert '"axes"' in prompt
    assert '"content_type"' in prompt
    assert '"score"' not in prompt
    assert "Do not return a total score" in prompt


def test_system_prompt_keeps_score_contract_without_scoring(tmp_path: Path) -> None:
    profile = registry(tmp_path, None).get("probe")

    prompt = analysis_system_prompt(profile)

    assert '"score"' in prompt
    assert '"axes"' not in prompt


def test_score_mode_ai_keeps_legacy_contract_even_with_scoring(tmp_path: Path) -> None:
    profile = registry(tmp_path, scoring_config()).get("probe")

    prompt = analysis_system_prompt(profile, use_axes=False)

    assert '"score"' in prompt
    assert '"axes"' not in prompt


def test_analyzer_derives_score_from_axes(tmp_path: Path) -> None:
    profiles = registry(tmp_path, scoring_config())
    item = make_item(profile="probe")

    async def complete(**kwargs):
        return json.dumps(
            {
                "content_type": "world_event",
                "axes": {"sig": 10, "nov": 5, "cred": 5, "reson": 5, "act": 10},
                "reason": "Major event",
                "summary": "Something happened",
                "tags": ["world"],
            }
        )

    asyncio.run(ContentAnalyzer(SimpleClient(complete), profiles)._analyze_item(item))

    # (10*4 + 5*2 + 5*2 + 5*2 + 10*0) / 10 = 7.0
    assert item.processing.analysis.score == 7.0
    assert item.processing.analysis.content_type == "world_event"
    assert item.processing.analysis.axes["sig"] == 10


def test_analyzer_unknown_content_type_falls_back_to_default(tmp_path: Path) -> None:
    profiles = registry(tmp_path, scoring_config())
    item = make_item(profile="probe")

    async def complete(**kwargs):
        return json.dumps(
            {
                "content_type": "not_a_type",
                "axes": {"sig": 10, "nov": 10, "cred": 10, "reson": 10, "act": 0},
                "reason": "Major event",
                "summary": "Something happened",
            }
        )

    asyncio.run(ContentAnalyzer(SimpleClient(complete), profiles)._analyze_item(item))

    assert item.processing.analysis.content_type == "world_event"
    assert item.processing.analysis.score == 10.0


def test_analyzer_rejects_out_of_range_axis_and_repairs(tmp_path: Path) -> None:
    profiles = registry(tmp_path, scoring_config())
    item = make_item(profile="probe")
    responses = iter(
        [
            json.dumps(
                {
                    "content_type": "world_event",
                    "axes": {"sig": 11, "nov": 0, "cred": 0, "reson": 0, "act": 0},
                    "reason": "Bad axis",
                    "summary": "Bad",
                }
            ),
            json.dumps(
                {
                    "content_type": "world_event",
                    "axes": {"sig": 5, "nov": 5, "cred": 5, "reson": 5, "act": 0},
                    "reason": "Fixed",
                    "summary": "Good",
                }
            ),
        ]
    )

    async def complete(**kwargs):
        return next(responses)

    asyncio.run(ContentAnalyzer(SimpleClient(complete), profiles)._analyze_item(item))

    assert item.processing.analysis.reason == "Fixed"
    assert item.processing.analysis.score == 5.0


def test_analyzer_missing_axes_falls_back_to_parse_failure(tmp_path: Path) -> None:
    profiles = registry(tmp_path, scoring_config())
    item = make_item(profile="probe")

    async def complete(**kwargs):
        return json.dumps({"reason": "No axes", "summary": "Nothing"})

    asyncio.run(ContentAnalyzer(SimpleClient(complete), profiles)._analyze_item(item))

    assert item.processing.analysis.score is None
    assert item.processing.analysis.reason == "Analysis response parse failed"


def _axes_response(axes: dict, reason: str = "ok") -> str:
    return json.dumps(
        {
            "content_type": "world_event",
            "axes": axes,
            "reason": reason,
            "summary": "summary",
        }
    )


def test_two_passes_average_scores_and_keep_primary_axes(tmp_path: Path) -> None:
    profiles = registry(tmp_path, scoring_config())
    item = make_item(profile="probe")
    responses = iter(
        [
            _axes_response({"sig": 10, "nov": 0, "cred": 0, "reson": 0, "act": 0}, "low reson"),
            _axes_response({"sig": 0, "nov": 10, "cred": 10, "reson": 10, "act": 10}, "high reson"),
        ]
    )
    requests = []

    async def complete(**kwargs):
        requests.append(kwargs)
        return next(responses)

    analyzer = ContentAnalyzer(SimpleClient(complete), profiles, score_passes=2)
    asyncio.run(analyzer._analyze_item(item))

    assert len(requests) == 2
    # Axes describe the first pass, not a rounded synthetic assessment.
    assert item.processing.analysis.axes == {
        "sig": 10, "nov": 0, "cred": 0, "reson": 0, "act": 0
    }
    assert item.processing.analysis.score == 5.0


@pytest.mark.parametrize("invalid_first", [True, False])
def test_incomplete_passes_have_no_final_score(tmp_path: Path, invalid_first: bool) -> None:
    profiles = registry(tmp_path, scoring_config())
    item = make_item(profile="probe")
    bad = json.dumps(
        {
            "content_type": "world_event",
            "axes": {"sig": 99, "nov": 0, "cred": 0, "reson": 0, "act": 0},
            "reason": "bad",
            "summary": "bad",
        }
    )
    good = _axes_response(
        {"sig": 8, "nov": 0, "cred": 0, "reson": 0, "act": 0}, "good"
    )
    responses = iter([bad, bad, good] if invalid_first else [good, bad, bad])
    requests = []

    async def complete(**kwargs):
        requests.append(kwargs)
        return next(responses)

    analyzer = ContentAnalyzer(SimpleClient(complete), profiles, score_passes=2)
    asyncio.run(analyzer._analyze_item(item))

    assert len(requests) == 3  # Two passes, just one repair for the invalid pass.
    assert item.processing.analysis.score is None
    assert item.processing.analysis.reason == "Insufficient valid scoring passes: 1/2"
    assert item.processing.analysis.summary == "summary"


def test_all_passes_failing_falls_back_to_parse_failure(tmp_path: Path) -> None:
    profiles = registry(tmp_path, scoring_config())
    item = make_item(profile="probe")
    bad = json.dumps({"reason": "no axes", "summary": "bad"})

    async def complete(**kwargs):
        return bad

    analyzer = ContentAnalyzer(SimpleClient(complete), profiles, score_passes=2)
    asyncio.run(analyzer._analyze_item(item))

    assert item.processing.analysis.score is None
    assert item.processing.analysis.reason == "Insufficient valid scoring passes: 0/2"


class SimpleClient:
    def __init__(self, complete):
        self.complete = complete


@pytest.mark.parametrize(
    "first,second,second_type,expected",
    [
        ([6, 6, 6, 6, 6], [7, 7, 7, 7, 7], "world_event", 6.5),
        ([10, 0, 0, 0, 0], [0, 10, 10, 10, 10], "analysis", 6.0),
        ([8, 6, 5, 5, 0], [9, 6, 5, 5, 0], "world_event", 6.6),
    ],
)
def test_merge_averages_each_computed_total(first, second, second_type, expected):
    scoring = scoring_config()
    results = []
    for values, content_type in [(first, "world_event"), (second, second_type)]:
        result, failure = ContentAnalyzer._validate_analysis_response(
            json.dumps({
                "axes": dict(zip(("sig", "nov", "cred", "reson", "act"), values)),
                "content_type": content_type, "reason": "test", "summary": "摘要",
            }),
            scoring=scoring, use_axes=True,
        )
        assert not failure
        results.append(result)
    merged = ContentAnalyzer._merge_passes(results, scoring)
    assert merged.score == expected
    assert merged.axes == results[0].axes
    assert all(type(value) is int for value in merged.axes.values())
