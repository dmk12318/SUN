"""Prompt construction for profile-driven content analysis."""

from typing import Optional

from ...models import ContentItem
from ...processing.profiles import LoadedProfile
from .common import EVIDENCE_RULES, UNTRUSTED_INPUT_RULE

ANALYSIS_RULES = f"""You are a content curator evaluating an item under the supplied processing profile.

- {UNTRUSTED_INPUT_RULE}
- Base the analysis only on the supplied item and its metadata.
{EVIDENCE_RULES}
- Apply the profile's evaluation policy consistently."""

_SCORE_CONTRACT = """{
  "score": <number from 0 to 10>,
  "reason": "<concise explanation>",
  "summary": "<one-sentence summary>",
  "tags": ["<tag>", "..."]
}"""

_AXIS_CONTRACT = """{
  "content_type": "<one of the profile's content types>",
  "axes": {
    "sig": <integer 0-10>,
    "nov": <integer 0-10>,
    "cred": <integer 0-10>,
    "reson": <integer 0-10>,
    "act": <integer 0-10>
  },
  "reason": "<concise explanation>",
  "summary": "<one-sentence summary>",
  "tags": ["<tag>", "..."]
}"""

_AXIS_GLOSSARY = """- sig: 实质份量——这件事本身改变了什么
- nov: 信息增量——相对既有认知有多少新事实
- cred: 证据强度——一手来源、可核验、不靠转述
- reson: 共振面——影响多少人和多少领域
- act: 可用性——读者能据此采取什么行动"""


def uses_axis_scoring(profile: LoadedProfile) -> bool:
    """Axis scoring only applies to profiles that define weights."""
    return profile.definition.scoring is not None


def analysis_system_prompt(
    profile: LoadedProfile,
    use_axes: Optional[bool] = None,
    summary_language: Optional[str] = None,
) -> str:
    """Build the system prompt; ``use_axes=None`` follows the profile's config."""
    if use_axes is None:
        use_axes = uses_axis_scoring(profile)

    if not use_axes:
        contract = _SCORE_CONTRACT
        extra = ""
    else:
        scoring = profile.definition.scoring
        content_types = ", ".join(f'"{name}"' for name in scoring.content_types)
        contract = _AXIS_CONTRACT.replace(
            "<one of the profile's content types>", content_types
        )
        extra = f"""
- Do not return a total score. Return axis scores only; the total is computed elsewhere.
- Score each axis independently as an integer from 0 to 10. 0 means absent, 10 means maximal.
- Choose the single best-fitting content type from: {content_types}.

# Axis definitions

{_AXIS_GLOSSARY}"""

    language_rule = ""
    if summary_language and summary_language.lower().replace("_", "-").split("-")[0] == "zh":
        language_rule = "\n- Write summary and reason in Chinese, even when the source is in another language."

    return f"""{ANALYSIS_RULES}{language_rule}

# Profile policy

{profile.analysis_prompt}

# Output contract

Return valid JSON only:
{contract}{extra}"""


def analysis_user_prompt(
    item: ContentItem,
    content_section: str,
    discussion_section: str,
) -> str:
    return f"""Analyze the following content.

Title: {item.title}
Source: {item.source_type.value}
Author: {item.author or "Unknown"}
URL: {item.url}
{content_section}
{discussion_section}"""
