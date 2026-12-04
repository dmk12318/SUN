"""Content analysis using AI."""

import asyncio
import logging
from typing import List, Optional
from pydantic import ValidationError
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, BarColumn, TextColumn, MofNCompleteColumn
from tenacity import retry, retry_if_exception_type, retry_if_not_exception_type, stop_after_attempt, wait_exponential

logger = logging.getLogger(__name__)

from .client import AIClient
from .classifier import ContentClassifier
from .prompting.analysis import analysis_system_prompt, analysis_user_prompt
from .scoring import complete_axes, weighted_score
from .utils import gather_ai_tasks, parse_json_response
from .errors import AIProviderUnavailableError
from ..models import ContentAnalysis, ContentItem
from ..processing.content import select_content, split_content
from ..processing.profiles import ProfileRegistry, ScoringConfig


class ContentAnalyzer:
    """Analyzes content items using AI to determine importance."""

    def __init__(
        self,
        ai_client: AIClient,
        profiles: ProfileRegistry,
        console: Optional[Console] = None,
        *,
        concurrency: int = 1,
        throttle_sec: float = 0.0,
        score_mode: str = "axes",
        score_passes: int = 1,
        summary_language: Optional[str] = None,
    ):
        self.client = ai_client
        self.profiles = profiles
        self.classifier = ContentClassifier(ai_client, profiles)
        self.console = console or Console(stderr=True)
        self.concurrency = max(concurrency, 1)
        self.throttle_sec = max(throttle_sec, 0.0)
        self.score_mode = score_mode
        self.score_passes = max(1, score_passes)
        self.summary_language = summary_language

    @staticmethod
    def _parse_json_response(response: str) -> Optional[dict]:
        """Try multiple strategies to extract a JSON object from an AI response.

        Returns the parsed dict, or None if all strategies fail.
        """
        return parse_json_response(response)

    async def analyze_batch(self, items: List[ContentItem]) -> List[ContentItem]:
        semaphore = asyncio.Semaphore(self.concurrency)

        async def _process(item: ContentItem, index: int, progress_task) -> ContentItem:
            async with semaphore:
                try:
                    await self._analyze_item(item)
                except AIProviderUnavailableError:
                    raise
                except Exception as e:
                    logger.error("Error analyzing item %s: %s", item.id, e)
                    if item.processing:
                        item.processing.analysis = ContentAnalysis(
                            score=None,
                            reason="Analysis failed",
                            summary=item.title,
                        )
                if self.throttle_sec > 0 and index < len(items) - 1:
                    await asyncio.sleep(self.throttle_sec)
            progress.advance(progress_task)
            return item

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            MofNCompleteColumn(),
            transient=True,
            console=self.console,
        ) as progress:
            task = progress.add_task("Analyzing", total=len(items))
            coros = [
                _process(item, i, task) for i, item in enumerate(items)
            ]
            analyzed_items = await gather_ai_tasks(coros)

        return analyzed_items

    @retry(
        retry=retry_if_exception_type(Exception) & retry_if_not_exception_type(AIProviderUnavailableError),
        stop=stop_after_attempt(3),
        wait=wait_exponential(min=2, max=10)
    )
    async def _analyze_item(self, item: ContentItem) -> None:
        """Analyze a single content item.

        Args:
            item: Content item to analyze (modified in-place)
        """
        profile = await self.classifier.resolve(item)
        if item.processing:
            item.processing.artifacts.clear()

        scoring = profile.definition.scoring
        use_axes = scoring is not None and self.score_mode == "axes"

        content_parts = split_content(item.content)
        selected_content = select_content(
            content_parts.main,
            profile.definition.content.analysis_max_chars,
            profile.definition.content.sampling,
        )
        content_section = f"Content: {selected_content}" if selected_content else ""

        # Prepare discussion section (comments, engagement)
        discussion_parts = []
        if content_parts.comments:
            discussion_parts.append(
                f"Community Comments:\n{content_parts.comments[:1500]}"
            )

        meta = item.metadata
        engagement_items = []
        if meta.get("score"):
            engagement_items.append(f"score: {meta['score']}")
        if meta.get("descendants"):
            engagement_items.append(f"{meta['descendants']} comments")
        if meta.get("favorite_count"):
            engagement_items.append(f"{meta['favorite_count']} likes")
        if meta.get("retweet_count"):
            engagement_items.append(f"{meta['retweet_count']} retweets")
        if meta.get("reply_count"):
            engagement_items.append(f"{meta['reply_count']} replies")
        if meta.get("views"):
            engagement_items.append(f"{meta['views']} views")
        if meta.get("bookmarks"):
            engagement_items.append(f"{meta['bookmarks']} bookmarks")
        if meta.get("upvote_ratio"):
            engagement_items.append(f"upvote ratio: {meta['upvote_ratio']:.0%}")
        if engagement_items:
            discussion_parts.append(f"Engagement: {', '.join(engagement_items)}")
        if meta.get("discussion_url"):
            discussion_parts.append(f"Discussion: {meta['discussion_url']}")
        if meta.get("community_note"):
            discussion_parts.append(f"Community Note: {meta['community_note']}")

        discussion_section = "\n".join(discussion_parts) if discussion_parts else ""

        # Generate user prompt
        user_prompt = analysis_user_prompt(item, content_section, discussion_section)

        # Get AI completion
        system_prompt = analysis_system_prompt(
            profile, use_axes=use_axes, summary_language=self.summary_language,
        )
        passes = self.score_passes if self.score_passes > 1 else 1
        results: List[ContentAnalysis] = []
        last_failure = ""
        for _ in range(passes):
            result, failure = await self._request_analysis(
                system_prompt, user_prompt, scoring=scoring, use_axes=use_axes
            )
            if result is not None:
                results.append(result)
            else:
                last_failure = failure

        if not results:
            logger.warning(
                "Could not parse analysis response for %s after repair (%s), using defaults",
                item.id,
                last_failure,
            )
            if item.processing:
                item.processing.analysis = ContentAnalysis(
                    score=None,
                    reason=(
                        f"Insufficient valid scoring passes: 0/{passes}"
                        if passes > 1 else "Analysis response parse failed"
                    ),
                    summary=item.title,
                )
            return

        if len(results) < passes:
            analysis = results[0].model_copy(update={
                "score": None,
                "reason": f"Insufficient valid scoring passes: {len(results)}/{passes}",
            })
        else:
            analysis = results[0] if len(results) == 1 else self._merge_passes(results, scoring)
        if item.processing:
            item.processing.analysis = analysis

    async def _request_analysis(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        scoring: Optional[ScoringConfig],
        use_axes: bool,
    ) -> tuple[Optional[ContentAnalysis], str]:
        """Run one scoring pass, with a single repair attempt on a bad contract."""
        response = await self.client.complete(system=system_prompt, user=user_prompt)
        result, failure = self._validate_analysis_response(
            response, scoring=scoring, use_axes=use_axes
        )
        if result is not None:
            return result, ""

        repair_response = await self.client.complete(
            system=system_prompt,
            user=(
                user_prompt
                + "\n\nYour previous response did not satisfy the output contract "
                f"({failure}). Analyze the item again and return only the required JSON object."
            ),
            temperature=0,
        )
        return self._validate_analysis_response(
            repair_response, scoring=scoring, use_axes=use_axes
        )

    @staticmethod
    def _merge_passes(
        results: List[ContentAnalysis],
        scoring: Optional[ScoringConfig],
    ) -> ContentAnalysis:
        """Average already-computed totals, preserving each pass's type weights.

        Axes, content type and prose describe the first successful pass, not
        synthetic averaged axes. Integer axis schema stays unchanged; only
        ``score`` represents the multi-pass mean used for selection.
        """
        primary = results[0]
        scores = [result.score for result in results if result.score is not None]
        if not scores:
            return primary
        return primary.model_copy(update={"score": sum(scores) / len(scores)})

    @classmethod
    def _validate_analysis_response(
        cls,
        response: str,
        *,
        scoring: Optional[ScoringConfig] = None,
        use_axes: bool = False,
    ) -> tuple[Optional[ContentAnalysis], str]:
        parsed = cls._parse_json_response(response)
        if not isinstance(parsed, dict):
            return None, "response was not a JSON object"
        try:
            result = ContentAnalysis.model_validate(parsed)
        except ValidationError as exc:
            first_error = exc.errors(include_url=False)[0]
            location = ".".join(str(part) for part in first_error["loc"])
            return None, f"invalid field {location or '<root>'}: {first_error['type']}"

        if use_axes and scoring is not None:
            if not result.axes:
                return None, "axes are required by the analysis contract"
            content_type = result.content_type
            if content_type not in scoring.content_types:
                content_type = scoring.default_type
            axes = complete_axes(result.axes)
            result = result.model_copy(
                update={
                    "content_type": content_type,
                    "axes": axes,
                    "score": weighted_score(axes, content_type, scoring),
                }
            )

        if result.score is None:
            return None, "score is required by the analysis contract"
        return result, ""
