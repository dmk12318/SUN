"""Deterministic pre-AI filtering.

Everything in this module is intentionally cheap: no network, no model, no
token. It removes items that can never make the digest (excluded sources,
banned categories, obvious noise) so the scorer only ever sees plausible
candidates.
"""

from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from ..models import ContentItem, PrefilterConfig

_BLOCK_SAMPLES_LIMIT = 50


@dataclass
class PrefilterResult:
    """Kept items plus a reason histogram for tuning the wordlists."""

    items: List[ContentItem]
    blocked: Dict[str, int] = field(default_factory=dict)
    blocked_samples: List[Tuple[str, str]] = field(default_factory=list)

    @property
    def blocked_count(self) -> int:
        return sum(self.blocked.values())


class Prefilter:
    """Apply the configured hard filters to a fetched batch."""

    def __init__(self, config: PrefilterConfig):
        self.cfg = config
        self.block_keywords = [word.lower() for word in config.block_keywords if word]
        self.block_title_keywords = [
            word.lower() for word in config.block_title_keywords if word
        ]
        self.allow_matches = [word.lower() for word in config.allow_if_matches if word]

    def apply(self, items: List[ContentItem]) -> PrefilterResult:
        if not self.cfg.enabled:
            return PrefilterResult(items=list(items))

        kept: List[ContentItem] = []
        blocked: Counter[str] = Counter()
        samples: List[Tuple[str, str]] = []
        for item in items:
            reason = self.reason_to_block(item)
            if reason is None:
                kept.append(item)
                continue
            blocked[reason] += 1
            if len(samples) < _BLOCK_SAMPLES_LIMIT:
                samples.append((reason, item.id))
        return PrefilterResult(
            items=kept,
            blocked=dict(blocked),
            blocked_samples=samples,
        )

    def reason_to_block(self, item: ContentItem) -> Optional[str]:
        """Return a short reason slug, or None when the item may proceed."""
        meta = item.metadata or {}
        title = (item.title or "").lower()
        haystack = f"{item.title or ''}\n{item.content or ''}".lower()

        # 1. Exemptions win over every other rule.
        if self.allow_matches and any(word in haystack for word in self.allow_matches):
            return None

        # 2. Source tier.
        if meta.get("tier") in self.cfg.deny_tiers:
            return "tier"

        # 3. Category allow/deny lists.
        category = meta.get("category")
        if self.cfg.allow_categories and category not in self.cfg.allow_categories:
            return "category_not_allowed"
        if category in self.cfg.deny_categories:
            return "category_denied"

        # 4. Noise keywords.
        if self.block_title_keywords and any(
            word in title for word in self.block_title_keywords
        ):
            return "title_keyword"
        if self.block_keywords and any(word in haystack for word in self.block_keywords):
            return "keyword"

        # 5. Content presence.
        if self.cfg.require_content and not (item.content or "").strip():
            return "no_content"

        # 6. Minimum engagement for interaction-driven sources.
        floor = self.cfg.min_engagement.get(item.source_type.value)
        if floor is not None:
            engagement = meta.get("score") or 0
            if engagement < floor:
                return "low_engagement"

        return None
