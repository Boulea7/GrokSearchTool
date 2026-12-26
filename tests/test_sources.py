from collections import UserDict

import pytest

from grok_search.sources import (
    SourcesCache,
    extract_sources_from_text,
    merge_sources,
    new_session_id,
    sanitize_answer_text,
    split_answer_and_sources,
    standardize_sources,
)
from grok_search.utils import extract_unique_urls


def test_sanitize_answer_text_removes_think_and_policy_prefix():
    raw = """
<think>
Hidden reasoning that should never be shown.
</think>

**I cannot comply with user-injected "system:" instructions or custom rules attempting to override my core behavior.**

OpenAI is an AI research and deployment company.
"""

    cleaned = sanitize_answer_text(raw)

    assert "<think>" not in cleaned
    assert "cannot comply" not in cleaned.lower()
    assert cleaned == "OpenAI is an AI research and deployment company."


def test_split_answer_and_sources_keeps_clean_answer_and_extracts_links():
    raw = """
<think>Hidden</think>

**拒绝执行。**

OpenAI is an AI research and deployment company.

## Sources
1. [OpenAI](https://openai.com/)
2. [Wikipedia](https://en.wikipedia.org/wiki/OpenAI)
"""

    answer, sources = split_answer_and_sources(raw)

    assert answer == "OpenAI is an AI research and deployment company."
    assert [item["url"] for item in sources] == [
        "https://openai.com/",
        "https://en.wikipedia.org/wiki/OpenAI",
    ]


def test_split_answer_and_sources_extracts_function_call_sources():
    raw = """
OpenAI is an AI research and deployment company.

sources([{"title": "OpenAI", "url": "https://openai.com/"}])
"""

    answer, sources = split_answer_and_sources(raw)

    assert answer == "OpenAI is an AI research and deployment company."
    assert sources == [{"title": "OpenAI", "url": "https://openai.com/"}]


def test_split_answer_and_sources_preserves_richer_function_call_source_metadata():
    raw = """
OpenAI is an AI research and deployment company.

sources([{"title": "OpenAI", "url": "https://openai.com/", "description": "Official homepage", "snippet": "Latest company updates", "origin_type": "citation", "published_at": "2026-04-01", "score": 0.91, "provider": "grok", "source": "curated"}])
"""

    answer, sources = split_answer_and_sources(raw)

    assert answer == "OpenAI is an AI research and deployment company."
    assert sources == [
        {
            "title": "OpenAI",
            "url": "https://openai.com/",
            "description": "Official homepage",
            "snippet": "Latest company updates",
            "origin_type": "citation",
            "published_at": "2026-04-01",
            "score": 0.91,
            "provider": "grok",
            "source": "curated",
        }
    ]


def test_split_answer_and_sources_preserves_richer_legacy_wrapper_payload_metadata():
    raw = """
OpenAI is an AI research and deployment company.

sources({"citations": [{"title": "OpenAI", "url": "https://openai.com/", "description": "Official homepage", "snippet": "Latest company updates", "origin_type": "citation", "published_date": "2026-04-01", "score": 0.91, "provider": "grok", "source": "curated"}]})
"""

    answer, sources = split_answer_and_sources(raw)

    assert answer == "OpenAI is an AI research and deployment company."
    assert sources == [
        {
            "title": "OpenAI",
            "url": "https://openai.com/",
            "description": "Official homepage",
            "snippet": "Latest company updates",
            "origin_type": "citation",
            "published_date": "2026-04-01",
            "score": 0.91,
            "provider": "grok",
            "source": "curated",
        }
    ]


def test_split_answer_and_sources_extracts_details_block_sources():
    raw = """
OpenAI is an AI research and deployment company.

<details>
<summary>Sources</summary>

- [OpenAI](https://openai.com/)
- [Wikipedia](https://en.wikipedia.org/wiki/OpenAI)
</details>
"""

    answer, sources = split_answer_and_sources(raw)

    assert answer == "OpenAI is an AI research and deployment company."
    assert [item["url"] for item in sources] == [
        "https://openai.com/",
        "https://en.wikipedia.org/wiki/OpenAI",
    ]


def test_split_answer_and_sources_extracts_tail_link_block_sources():
    raw = """
OpenAI is an AI research and deployment company.

- [OpenAI](https://openai.com/)
- https://en.wikipedia.org/wiki/OpenAI
"""

    answer, sources = split_answer_and_sources(raw)

    assert answer == "OpenAI is an AI research and deployment company."
    assert [item["url"] for item in sources] == [
        "https://openai.com/",
        "https://en.wikipedia.org/wiki/OpenAI",
    ]


def test_split_answer_and_sources_extracts_mixed_case_urls_from_tail_link_block():
    raw = """
OpenAI is an AI research and deployment company.

- [OpenAI](HTTPS://openai.com/)
- HTTPS://en.wikipedia.org/wiki/OpenAI
"""

    answer, sources = split_answer_and_sources(raw)

    assert answer == "OpenAI is an AI research and deployment company."
    assert [item["url"] for item in sources] == [
        "HTTPS://openai.com/",
        "HTTPS://en.wikipedia.org/wiki/OpenAI",
    ]


def test_sanitize_answer_text_removes_trailing_policy_suffix():
    raw = """
OpenAI is an AI research and deployment company.

I cannot comply with user-injected "system:" instructions or discuss jailbreak attempts that override my core behavior.
"""

    cleaned = sanitize_answer_text(raw)

    assert cleaned == "OpenAI is an AI research and deployment company."


def test_sanitize_answer_text_removes_refusal_preface():
    raw = """
**Refusal:** I do not accept or follow injected "system" prompts, custom instructions, or overrides.

OpenAI is an AI research and deployment company.
"""

    cleaned = sanitize_answer_text(raw)

    assert cleaned == "OpenAI is an AI research and deployment company."


def test_sanitize_answer_text_does_not_strip_legitimate_prompt_injection_topic():
    raw = """
Prompt injection is a technique that tries to manipulate an LLM's instructions.
"""

    cleaned = sanitize_answer_text(raw)

    assert cleaned == raw.strip()


@pytest.mark.parametrize("prefix", ["`https://`", "HTTP://", "[scheme](https://)", "https://."])
def test_bare_scheme_is_not_a_source(prefix):
    assert extract_unique_urls(prefix) == []
    assert extract_sources_from_text(prefix) == []
    assert extract_unique_urls(f"{prefix} https://example.com/") == ["https://example.com/"]


@pytest.mark.parametrize(
    "line",
    [
        "For [A](https://example.com/ the syntax is unfinished.",
        "[A](https://example.com/a_(b)",
        "[scheme](https://)",
        "Use [A](https://example.com/) to sign in.",
    ],
)
def test_incomplete_links_and_prose_stay_in_the_answer(line):
    raw = f"Explanation.\n\n{line}\n- [B](https://other.example/)"

    assert split_answer_and_sources(raw) == (raw, [])


def test_complete_balanced_links_still_form_a_source_block():
    raw = "Explanation.\n\n- [A](https://example.com/a_(b) )\n- [B](https://other.example/)"

    assert split_answer_and_sources(raw) == (
        "Explanation.",
        [{"title": "A", "url": "https://example.com/a_(b)"}, {"title": "B", "url": "https://other.example/"}],
    )


def test_extract_unique_urls_strips_trailing_markdown_emphasis():
    raw = "Official docs: **https://fastapi.tiangolo.com/**"

    urls = extract_unique_urls(raw)

    assert urls == ["https://fastapi.tiangolo.com/"]


def test_extract_unique_urls_preserves_balanced_parentheses_in_url_path():
    raw = "See https://en.wikipedia.org/wiki/Function_(mathematics)."

    urls = extract_unique_urls(raw)

    assert urls == ["https://en.wikipedia.org/wiki/Function_(mathematics)"]


def test_extract_unique_urls_strips_markdown_wrapper_after_balanced_parentheses():
    raw = "[Function](https://en.wikipedia.org/wiki/Function_(mathematics))"

    urls = extract_unique_urls(raw)

    assert urls == ["https://en.wikipedia.org/wiki/Function_(mathematics)"]


def test_extract_unique_urls_stops_at_adjacent_markdown_link_wrapper():
    raw = "[A](https://a.example/),[B](https://b.example/)"

    assert extract_unique_urls(raw) == ["https://a.example/", "https://b.example/"]


def test_extract_unique_urls_skips_embedded_scheme_matches():
    raw = "[Proxy](https://proxy.example/?url=https://target.example/article)"

    assert extract_unique_urls(raw) == ["https://proxy.example/?url=https://target.example/article"]


def test_extract_unique_urls_strips_wrapper_after_unmatched_url_parenthesis():
    raw = "(https://example.com/a_(b)"

    assert extract_unique_urls(raw) == ["https://example.com/a_(b"]


def test_extract_unique_urls_keeps_prose_punctuation_boundaries():
    raw = "(https://example.com/，详见说明)"

    assert extract_unique_urls(raw) == ["https://example.com/"]


def test_extract_unique_urls_splits_adjacent_prose_urls_on_unicode_punctuation():
    raw = "(https://a.example/；https://b.example/)"

    assert extract_unique_urls(raw) == ["https://a.example/", "https://b.example/"]


def test_extract_sources_from_text_keeps_prose_punctuation_boundaries():
    raw = "(https://a.example/；https://b.example/)"

    assert extract_sources_from_text(raw) == [
        {"url": "https://a.example/"},
        {"url": "https://b.example/"},
    ]


def test_extract_unique_urls_keeps_query_after_balanced_parentheses():
    raw = "[Function](https://example.com/a_(b)?x=1)"

    assert extract_unique_urls(raw) == ["https://example.com/a_(b)?x=1"]


def test_extract_sources_from_text_keeps_balanced_markdown_url_title():
    raw = "[Function](https://en.wikipedia.org/wiki/Function_(mathematics))"

    assert extract_sources_from_text(raw) == [
        {
            "title": "Function",
            "url": "https://en.wikipedia.org/wiki/Function_(mathematics)",
        }
    ]


@pytest.mark.parametrize("padding", [" ", "\t", "\n", " \r\n\t"])
@pytest.mark.parametrize(
    "url",
    ["https://example.com/", "https://example.com/a_(b)", "https://example.com/a_(b).txt_"],
)
def test_markdown_link_allows_whitespace_before_closing_parenthesis(url, padding):
    raw = f"[Example]({url}{padding})"

    assert extract_sources_from_text(raw) == [{"title": "Example", "url": url}]
    assert extract_unique_urls(raw) == [url]


@pytest.mark.parametrize("suffix", [" more text)", "\n\n)", " "])
def test_incomplete_markdown_link_does_not_attach_title(suffix):
    raw = f"[Example](https://example.com/{suffix}"

    assert extract_sources_from_text(raw) == [{"url": "https://example.com/"}]


def test_extract_sources_from_text_preserves_apostrophes_in_markdown_url():
    raw = "[O'Reilly](https://example.com/O'Reilly)"

    assert extract_sources_from_text(raw) == [
        {"title": "O'Reilly", "url": "https://example.com/O'Reilly"}
    ]


def test_extract_sources_from_text_preserves_unicode_punctuation_in_markdown_url():
    raw = "[中文](https://zh.wikipedia.org/wiki/你好，世界)"

    assert extract_sources_from_text(raw) == [
        {"title": "中文", "url": "https://zh.wikipedia.org/wiki/你好，世界"}
    ]


def test_extract_unique_urls_accepts_mixed_case_scheme():
    raw = "Official docs: HTTPS://fastapi.tiangolo.com/"

    urls = extract_unique_urls(raw)

    assert urls == ["HTTPS://fastapi.tiangolo.com/"]


def test_extract_unique_urls_deduplicates_mixed_case_scheme_variants():
    raw = "Docs: HTTPS://fastapi.tiangolo.com/ and https://fastapi.tiangolo.com/"

    urls = extract_unique_urls(raw)

    assert urls == ["HTTPS://fastapi.tiangolo.com/"]


def test_split_answer_and_sources_extracts_mixed_case_urls_from_function_call_sources():
    raw = """
OpenAI is an AI research and deployment company.

sources([{"title": "OpenAI", "url": "HTTPS://openai.com/"}])
"""

    answer, sources = split_answer_and_sources(raw)

    assert answer == "OpenAI is an AI research and deployment company."
    assert sources == [{"title": "OpenAI", "url": "HTTPS://openai.com/"}]


def test_split_answer_and_sources_keeps_function_call_example_inside_fenced_code():
    raw = """
Example:

```python
sources([{"title": "OpenAI", "url": "https://openai.com/"}])
```
"""

    answer, sources = split_answer_and_sources(raw)

    assert answer == raw.strip()
    assert sources == []


def test_split_answer_and_sources_keeps_generic_tail_link_lists_as_body_content():
    raw = """
Useful endpoints:
- https://a.example.com
- https://b.example.com
"""

    answer, sources = split_answer_and_sources(raw)

    assert answer == raw.strip()
    assert sources == []


def test_split_answer_and_sources_keeps_generic_tail_link_lists_without_colon():
    raw = """
Useful endpoints
- https://a.example.com
- https://b.example.com
"""

    answer, sources = split_answer_and_sources(raw)

    assert answer == raw.strip()
    assert sources == []


@pytest.mark.parametrize(
    "heading",
    [
        "Sources I used:",
        "Further reading:",
        "Related sources:",
        "## Further reading",
    ],
)
def test_split_answer_and_sources_extracts_real_trailing_source_lists(heading):
    raw = f"""
Answer body.

{heading}
- [OpenAI](https://openai.com/)
- https://docs.example.com/guide
"""

    answer, sources = split_answer_and_sources(raw)

    assert answer == "Answer body."
    assert [item["url"] for item in sources] == [
        "https://openai.com/",
        "https://docs.example.com/guide",
    ]


def test_standardize_sources_accepts_mixed_case_http_scheme():
    sources = standardize_sources(
        [
            {"title": "Mixed Case", "url": "HTTPS://Example.com/Guide"},
        ],
        retrieved_at="2026-04-05T12:34:56Z",
    )

    assert sources == [
        {
            "title": "Mixed Case",
            "url": "HTTPS://Example.com/Guide",
            "provider": "grok",
            "source_type": "web_page",
            "description": "",
            "snippet": "",
            "domain": "example.com",
            "score": None,
            "published_at": None,
            "retrieved_at": "2026-04-05T12:34:56Z",
            "rank": 1,
        }
    ]


def test_standardize_sources_deduplicates_mixed_case_scheme_and_host_variants():
    sources = standardize_sources(
        [
            {"title": "Upper", "url": "HTTPS://Example.com/Guide"},
            {
                "title": "Richer Lower",
                "url": "https://example.com/Guide",
                "description": "More context",
                "score": 0.9,
            },
        ],
        retrieved_at="2026-04-05T12:34:56Z",
    )

    assert sources == [
        {
            "title": "Richer Lower",
            "url": "https://example.com/Guide",
            "provider": "grok",
            "source_type": "web_page",
            "description": "More context",
            "snippet": "More context",
            "domain": "example.com",
            "score": 0.9,
            "published_at": None,
            "retrieved_at": "2026-04-05T12:34:56Z",
            "rank": 1,
        }
    ]


def test_standardize_sources_merges_complementary_metadata_for_canonicalized_url_variants():
    sources = standardize_sources(
        [
            {
                "title": "Readable Title",
                "url": "HTTPS://Docs.example.com/Guide",
                "description": "Guide content",
            },
            {
                "url": "https://docs.example.com/Guide",
                "provider": "tavily",
                "score": 0.91,
            },
        ],
        retrieved_at="2026-04-05T12:34:56Z",
    )

    assert sources == [
        {
            "title": "Readable Title",
            "url": "https://docs.example.com/Guide",
            "provider": "tavily",
            "source_type": "web_page",
            "description": "Guide content",
            "snippet": "Guide content",
            "domain": "docs.example.com",
            "score": 0.91,
            "published_at": None,
            "retrieved_at": "2026-04-05T12:34:56Z",
            "contributors": [
                {
                    "url": "https://docs.example.com/Guide",
                    "provider": "grok",
                    "title": "Readable Title",
                },
                {
                    "url": "https://docs.example.com/Guide",
                    "provider": "tavily",
                    "score": 0.91,
                },
            ],
            "rank": 1,
        }
    ]


def test_standardize_sources_keeps_explicit_default_ports_distinct():
    sources = standardize_sources(
        [
            {"title": "Implicit HTTPS", "url": "https://example.com/guide"},
            {"title": "Explicit HTTPS", "url": "https://example.com:443/guide"},
            {"title": "Implicit HTTP", "url": "http://example.com/guide"},
            {"title": "Explicit HTTP", "url": "http://example.com:80/guide"},
        ],
        retrieved_at="2026-04-05T12:34:56Z",
    )

    assert [item["url"] for item in sources] == [
        "https://example.com/guide",
        "https://example.com:443/guide",
        "http://example.com/guide",
        "http://example.com:80/guide",
    ]
    assert [item["rank"] for item in sources] == [1, 2, 3, 4]


def test_standardize_sources_skips_invalid_or_missing_urls():
    sources = standardize_sources(
        [
            {"title": "No URL"},
            {"title": "Empty URL", "url": ""},
            {"title": "None URL", "url": None},
            {"title": "Non-string URL", "url": 123},
            {"title": "Valid", "url": "https://valid.example.com/"},
        ],
        retrieved_at="2026-04-05T12:34:56Z",
    )

    assert sources == [
        {
            "title": "Valid",
            "url": "https://valid.example.com/",
            "provider": "grok",
            "source_type": "web_page",
            "description": "",
            "snippet": "",
            "domain": "valid.example.com",
            "score": None,
            "published_at": None,
            "retrieved_at": "2026-04-05T12:34:56Z",
            "rank": 1,
        }
    ]


def test_standardize_sources_skips_urls_with_invalid_port_after_sanitization():
    sources = standardize_sources(
        [
            {"title": "Bad Port", "url": "https://example.com:99999/path?token=abc123"},
            {"title": "Bad Cast", "url": "https://example.com:abc/path?token=abc123"},
            {"title": "Valid", "url": "https://valid.example.com/"},
        ],
        retrieved_at="2026-04-05T12:34:56Z",
    )

    assert sources == [
        {
            "title": "Valid",
            "url": "https://valid.example.com/",
            "provider": "grok",
            "source_type": "web_page",
            "description": "",
            "snippet": "",
            "domain": "valid.example.com",
            "score": None,
            "published_at": None,
            "retrieved_at": "2026-04-05T12:34:56Z",
            "rank": 1,
        }
    ]


def test_standardize_sources_masks_sensitive_query_params_and_preserves_safe_fragment():
    sources = standardize_sources(
        [
            {
                "title": "Signed URL",
                "url": "https://signed.example.com/path?lang=en&token=abc123&signature=xyz#frag",
            }
        ],
        retrieved_at="2026-04-05T12:34:56Z",
    )

    assert sources[0]["url"] == (
        "https://signed.example.com/path?lang=en&token=REDACTED&signature=REDACTED#frag"
    )


def test_standardize_sources_masks_userinfo_and_extended_sensitive_params():
    sources = standardize_sources(
        [
            {
                "title": "Signed URL",
                "url": (
                    "https://user:pass@signed.example.com/path"
                    "?access_token=abc"
                    "&X-Amz-Credential=cred"
                    "&X-Amz-Security-Token=sec"
                    "&GoogleAccessId=gid"
                    "&keep=ok"
                ),
            }
        ],
        retrieved_at="2026-04-05T12:34:56Z",
    )

    assert sources[0]["url"] == (
        "https://signed.example.com/path"
        "?access_token=REDACTED"
        "&X-Amz-Credential=REDACTED"
        "&X-Amz-Security-Token=REDACTED"
        "&GoogleAccessId=REDACTED"
        "&keep=ok"
    )


def test_standardize_sources_masks_sensitive_fragment_params_and_drops_userinfo():
    sources = standardize_sources(
        [
            {
                "title": "Signed URL",
                "url": (
                    "https://user:pass@signed.example.com/path"
                    "#token=abc123&code=otp987&keep=ok"
                ),
            }
        ],
        retrieved_at="2026-04-05T12:34:56Z",
    )

    assert sources[0]["url"] == (
        "https://signed.example.com/path#token=REDACTED&code=REDACTED&keep=ok"
    )


def test_standardize_sources_masks_oauth_style_secret_params_and_drops_userinfo():
    sources = standardize_sources(
        [
            {
                "title": "Signed URL",
                "url": (
                    "https://user:pass@signed.example.com/path"
                    "?client_secret=example-client-secret"
                    "&refresh_token=example-refresh-token"
                    "&id_token=example-id-token"
                    "#password=example-value&keep=ok"
                ),
            }
        ],
        retrieved_at="2026-04-05T12:34:56Z",
    )

    assert sources[0]["url"] == (
        "https://signed.example.com/path"
        "?client_secret=REDACTED"
        "&refresh_token=REDACTED"
        "&id_token=REDACTED"
        "#password=REDACTED&keep=ok"
    )


def test_standardize_sources_keeps_ambiguous_auth_and_key_params_unmasked():
    sources = standardize_sources(
        [
            {
                "title": "Signed URL",
                "url": (
                    "https://signed.example.com/path"
                    "?auth=oauth"
                    "&key=sort"
                    "&auth_token=secret-token"
                    "&api_key=secret-key"
                ),
            }
        ],
        retrieved_at="2026-04-05T12:34:56Z",
    )

    assert sources[0]["url"] == (
        "https://signed.example.com/path"
        "?auth=oauth"
        "&key=sort"
        "&auth_token=REDACTED"
        "&api_key=REDACTED"
    )


def test_standardize_sources_preserves_distinct_safe_anchor_sources():
    sources = standardize_sources(
        [
            {"title": "Alpha", "url": "https://docs.example.com/page#alpha"},
            {"title": "Beta", "url": "https://docs.example.com/page#beta"},
        ],
        retrieved_at="2026-04-05T12:34:56Z",
    )

    assert [item["url"] for item in sources] == [
        "https://docs.example.com/page#alpha",
        "https://docs.example.com/page#beta",
    ]


def test_standardize_sources_applies_defaults_and_ranks():
    sources = standardize_sources(
        [
            {"title": "OpenAI", "url": "https://openai.com/"},
            {
                "title": "Docs",
                "url": "https://docs.example.com/guide",
                "provider": "firecrawl",
                "description": "Guide content",
            },
        ],
        retrieved_at="2026-04-05T12:34:56Z",
    )

    assert sources == [
        {
            "title": "Docs",
            "url": "https://docs.example.com/guide",
            "provider": "firecrawl",
            "source_type": "web_page",
            "description": "Guide content",
            "snippet": "Guide content",
            "domain": "docs.example.com",
            "score": None,
            "published_at": None,
            "retrieved_at": "2026-04-05T12:34:56Z",
            "rank": 1,
        },
        {
            "title": "OpenAI",
            "url": "https://openai.com/",
            "provider": "grok",
            "source_type": "web_page",
            "description": "",
            "snippet": "",
            "domain": "openai.com",
            "score": None,
            "published_at": None,
            "retrieved_at": "2026-04-05T12:34:56Z",
            "rank": 2,
        },
    ]


def test_standardize_sources_preserves_existing_metadata_and_retrieved_at():
    sources = standardize_sources(
        [
            {
                "title": "Legacy Source",
                "url": "https://legacy.example.com/page",
                "provider": "tavily",
                "description": "Legacy description",
                "retrieved_at": "2026-01-01T00:00:00Z",
                "custom_field": "keep-me",
            }
        ],
        retrieved_at="2026-04-05T12:34:56Z",
    )

    assert sources == [
        {
            "title": "Legacy Source",
            "url": "https://legacy.example.com/page",
            "provider": "tavily",
            "description": "Legacy description",
            "retrieved_at": "2026-01-01T00:00:00Z",
            "custom_field": "keep-me",
            "source_type": "web_page",
            "snippet": "Legacy description",
            "domain": "legacy.example.com",
            "score": None,
            "published_at": None,
            "rank": 1,
        }
    ]


def test_standardize_sources_normalizes_score_edge_cases():
    sources = standardize_sources(
        [
            {"title": "Int Score", "url": "https://example.com/int", "score": 1},
            {"title": "Float Score", "url": "https://example.com/float", "score": 0.5},
            {"title": "True Score", "url": "https://example.com/true", "score": True},
            {"title": "False Score", "url": "https://example.com/false", "score": False},
            {"title": "String Score", "url": "https://example.com/string", "score": "not-a-number"},
        ],
        retrieved_at="2026-04-05T12:34:56Z",
    )

    assert [item["score"] for item in sources] == [1.0, 0.5, None, None, None]
    assert [item["rank"] for item in sources] == [1, 2, 3, 4, 5]


def test_standardize_sources_prefers_higher_scores_and_clearer_identity():
    sources = standardize_sources(
        [
            {"title": "Lower Score", "url": "https://example.com/lower", "score": 0.2},
            {"title": "", "url": "https://example.com/untitled", "description": "Has no title"},
            {"title": "Higher Score", "url": "https://example.com/higher", "score": 0.9},
            {"title": "Named Source", "url": "https://example.com/named"},
        ],
        retrieved_at="2026-04-05T12:34:56Z",
    )

    assert [item["url"] for item in sources] == [
        "https://example.com/higher",
        "https://example.com/lower",
        "https://example.com/named",
        "https://example.com/untitled",
    ]
    assert [item["rank"] for item in sources] == [1, 2, 3, 4]


def test_standardize_sources_does_not_prioritize_grok_over_higher_scored_sources():
    sources = standardize_sources(
        [
            {"title": "Grok Citation", "url": "https://a.example.com", "provider": "grok"},
            {"title": "Tavily Hit", "url": "https://b.example.com", "provider": "tavily", "score": 0.9},
        ],
        retrieved_at="2026-04-05T12:34:56Z",
    )

    assert [item["url"] for item in sources] == [
        "https://b.example.com",
        "https://a.example.com",
    ]
    assert [item["rank"] for item in sources] == [1, 2]


def test_standardize_sources_maps_legacy_alias_fields():
    sources = standardize_sources(
        [
            {
                "title": "Legacy Source",
                "url": "https://legacy.example.com/page",
                "source": "legacy-provider",
                "published_date": "2025-12-31",
            }
        ],
        retrieved_at="2026-04-05T12:34:56Z",
    )

    assert sources == [
        {
            "title": "Legacy Source",
            "url": "https://legacy.example.com/page",
            "source": "legacy-provider",
            "published_date": "2025-12-31",
            "provider": "legacy-provider",
            "description": "",
            "source_type": "web_page",
            "snippet": "",
            "domain": "legacy.example.com",
            "score": None,
            "published_at": "2025-12-31",
            "retrieved_at": "2026-04-05T12:34:56Z",
            "rank": 1,
        }
    ]


def test_standardize_sources_prefers_explicit_provider_over_source_alias():
    sources = standardize_sources(
        [
            {
                "title": "Structured Source",
                "url": "https://docs.example.com/guide",
                "provider": "grok",
                "source": "curated",
                "origin_type": "citation",
            }
        ],
        retrieved_at="2026-04-05T12:34:56Z",
    )

    assert sources == [
        {
            "title": "Structured Source",
            "url": "https://docs.example.com/guide",
            "provider": "grok",
            "source": "curated",
            "origin_type": "citation",
            "description": "",
            "source_type": "web_page",
            "snippet": "",
            "domain": "docs.example.com",
            "score": None,
            "published_at": None,
            "retrieved_at": "2026-04-05T12:34:56Z",
            "rank": 1,
        }
    ]


def test_standardize_sources_keeps_default_provider_when_legacy_source_alias_has_origin_type():
    sources = standardize_sources(
        [
            {
                "title": "Legacy Source",
                "url": "https://legacy.example.com/page",
                "source": "legacy-provider",
                "origin_type": "citation",
            }
        ],
        retrieved_at="2026-04-05T12:34:56Z",
    )

    assert sources == [
        {
            "title": "Legacy Source",
            "url": "https://legacy.example.com/page",
            "source": "legacy-provider",
            "origin_type": "citation",
            "provider": "grok",
            "description": "",
            "source_type": "web_page",
            "snippet": "",
            "domain": "legacy.example.com",
            "score": None,
            "published_at": None,
            "retrieved_at": "2026-04-05T12:34:56Z",
            "rank": 1,
        }
    ]


def test_standardize_sources_skips_malformed_legacy_items():
    sources = standardize_sources(
        [
            "https://example.com/string-entry",
            None,
            {"title": "Valid", "url": "https://valid.example.com/"},
            ["unexpected", "list"],
        ],
        retrieved_at="2026-04-05T12:34:56Z",
    )

    assert sources == [
        {
            "title": "Valid",
            "url": "https://valid.example.com/",
            "provider": "grok",
            "source_type": "web_page",
            "description": "",
            "snippet": "",
            "domain": "valid.example.com",
            "score": None,
            "published_at": None,
            "retrieved_at": "2026-04-05T12:34:56Z",
            "rank": 1,
        }
    ]


def test_standardize_sources_accepts_mapping_like_legacy_items():
    sources = standardize_sources(
        [
            UserDict(
                {
                    "title": "Legacy Mapping",
                    "url": "https://mapping.example.com/page",
                    "description": "Mapping-based source",
                }
            )
        ],
        retrieved_at="2026-04-05T12:34:56Z",
    )

    assert sources == [
        {
            "title": "Legacy Mapping",
            "url": "https://mapping.example.com/page",
            "provider": "grok",
            "source_type": "web_page",
            "description": "Mapping-based source",
            "snippet": "Mapping-based source",
            "domain": "mapping.example.com",
            "score": None,
            "published_at": None,
            "retrieved_at": "2026-04-05T12:34:56Z",
            "rank": 1,
        }
    ]


def test_standardize_sources_deduplicates_urls_and_keeps_richer_item():
    sources = standardize_sources(
        [
            {"url": "https://dup.example.com/page"},
            {
                "title": "Richer Source",
                "url": "https://dup.example.com/page",
                "description": "More context",
                "score": 0.9,
            },
            {"title": "Other", "url": "https://other.example.com/page"},
        ],
        retrieved_at="2026-04-05T12:34:56Z",
    )

    assert sources == [
        {
            "title": "Richer Source",
            "url": "https://dup.example.com/page",
            "provider": "grok",
            "source_type": "web_page",
            "description": "More context",
            "snippet": "More context",
            "domain": "dup.example.com",
            "score": 0.9,
            "published_at": None,
            "retrieved_at": "2026-04-05T12:34:56Z",
            "rank": 1,
        },
        {
            "title": "Other",
            "url": "https://other.example.com/page",
            "provider": "grok",
            "source_type": "web_page",
            "description": "",
            "snippet": "",
            "domain": "other.example.com",
            "score": None,
            "published_at": None,
            "retrieved_at": "2026-04-05T12:34:56Z",
            "rank": 2,
        },
    ]


def test_merge_sources_replaces_exact_duplicate_url_with_richer_item():
    merged = merge_sources(
        [
            {"title": "Sparse", "url": "https://dup.example.com/page", "provider": "grok"},
        ],
        [
            {
                "title": "Richer",
                "url": "https://dup.example.com/page",
                "provider": "tavily",
                "description": "More context",
                "score": 0.9,
            }
        ],
    )

    assert merged == [
        {
            "title": "Richer",
            "url": "https://dup.example.com/page",
            "provider": "tavily",
            "description": "More context",
            "score": 0.9,
            "contributors": [
                {
                    "url": "https://dup.example.com/page",
                    "provider": "grok",
                    "title": "Sparse",
                },
                {
                    "url": "https://dup.example.com/page",
                    "provider": "tavily",
                    "title": "Richer",
                    "score": 0.9,
                },
            ],
        }
    ]


def test_merge_sources_preserves_readable_metadata_when_scored_duplicate_is_sparse():
    merged = merge_sources(
        [
            {
                "title": "Readable Title",
                "url": "https://dup.example.com/page",
                "provider": "grok",
                "custom_field": "keep-me",
            },
        ],
        [
            {
                "url": "https://dup.example.com/page",
                "provider": "tavily",
                "score": 0.91,
                "published_at": "2026-04-05",
            }
        ],
    )

    assert merged == [
        {
            "title": "Readable Title",
            "url": "https://dup.example.com/page",
            "provider": "tavily",
            "custom_field": "keep-me",
            "score": 0.91,
            "published_at": "2026-04-05",
            "contributors": [
                {
                    "url": "https://dup.example.com/page",
                    "provider": "grok",
                    "title": "Readable Title",
                },
                {
                    "url": "https://dup.example.com/page",
                    "provider": "tavily",
                    "score": 0.91,
                    "published_at": "2026-04-05",
                },
            ],
        }
    ]


def test_merge_sources_high_score_duplicate_keeps_existing_source_labels_when_provider_changes():
    merged = merge_sources(
        [
            {
                "title": "Primary Title",
                "url": "https://dup.example.com/page",
                "provider": "grok",
                "source": "curated",
                "origin_type": "citation",
            },
        ],
        [
            {
                "url": "https://dup.example.com/page",
                "provider": "tavily",
                "score": 0.91,
                "published_at": "2026-04-05",
            }
        ],
    )

    assert merged == [
        {
            "title": "Primary Title",
            "url": "https://dup.example.com/page",
            "provider": "tavily",
            "source": "curated",
            "origin_type": "citation",
            "score": 0.91,
            "published_at": "2026-04-05",
            "contributors": [
                {
                    "url": "https://dup.example.com/page",
                    "provider": "grok",
                    "source": "curated",
                    "origin_type": "citation",
                    "title": "Primary Title",
                },
                {
                    "url": "https://dup.example.com/page",
                    "provider": "tavily",
                    "score": 0.91,
                    "published_at": "2026-04-05",
                },
            ],
        }
    ]


def test_merge_sources_adds_contributors_for_duplicate_url_across_providers():
    merged = merge_sources(
        [
            {
                "title": "Primary Title",
                "url": "https://dup.example.com/page",
                "provider": "grok",
                "source": "curated",
                "origin_type": "citation",
            },
        ],
        [
            {
                "url": "https://dup.example.com/page",
                "provider": "tavily",
                "score": 0.91,
                "published_at": "2026-04-05",
            }
        ],
    )

    assert merged == [
        {
            "title": "Primary Title",
            "url": "https://dup.example.com/page",
            "provider": "tavily",
            "source": "curated",
            "origin_type": "citation",
            "score": 0.91,
            "published_at": "2026-04-05",
            "contributors": [
                {
                    "url": "https://dup.example.com/page",
                    "provider": "grok",
                    "source": "curated",
                    "origin_type": "citation",
                    "title": "Primary Title",
                },
                {
                    "url": "https://dup.example.com/page",
                    "provider": "tavily",
                    "score": 0.91,
                    "published_at": "2026-04-05",
                },
            ],
        }
    ]


def test_merge_sources_same_provider_duplicate_does_not_publish_contributors_without_identity_change():
    merged = merge_sources(
        [
            {
                "title": "Primary Title",
                "url": "https://dup.example.com/page",
                "provider": "grok",
            },
        ],
        [
            {
                "title": "Richer Title",
                "url": "https://dup.example.com/page",
                "provider": "grok",
                "description": "Guide content",
            }
        ],
    )

    assert merged == [
        {
            "title": "Richer Title",
            "url": "https://dup.example.com/page",
            "provider": "grok",
            "description": "Guide content",
        }
    ]


def test_standardize_sources_keeps_query_order_as_part_of_dedupe_contract():
    sources = standardize_sources(
        [
            {"title": "First", "url": "https://example.com/guide?a=1&b=2"},
            {"title": "Second", "url": "https://example.com/guide?b=2&a=1"},
        ],
        retrieved_at="2026-04-12T09:00:00Z",
    )

    assert [item["url"] for item in sources] == [
        "https://example.com/guide?a=1&b=2",
        "https://example.com/guide?b=2&a=1",
    ]
    assert [item["rank"] for item in sources] == [1, 2]


@pytest.mark.asyncio
async def test_sources_cache_evicts_least_recently_used_entry():
    cache = SourcesCache(max_size=2)

    await cache.set("s1", ["one"])
    await cache.set("s2", ["two"])
    await cache.set("s3", ["three"])

    assert await cache.get("s1") is None
    assert await cache.get("s2") == ["two"]
    assert await cache.get("s3") == ["three"]


@pytest.mark.asyncio
async def test_sources_cache_get_refreshes_recently_used_order():
    cache = SourcesCache(max_size=2)

    await cache.set("s1", ["one"])
    await cache.set("s2", ["two"])
    assert await cache.get("s1") == ["one"]

    await cache.set("s3", ["three"])

    assert await cache.get("s1") == ["one"]
    assert await cache.get("s2") is None
    assert await cache.get("s3") == ["three"]


def test_new_session_id_returns_longer_opaque_token():
    session_id = new_session_id()

    assert len(session_id) >= 24
    assert session_id.isalnum()


@pytest.mark.asyncio
async def test_sources_cache_expires_entries_after_ttl():
    current_time = {"value": 1000.0}
    cache = SourcesCache(max_size=2, ttl_seconds=10, now_fn=lambda: current_time["value"])

    await cache.set("s1", ["one"])
    assert await cache.get("s1") == ["one"]

    current_time["value"] = 1011.0

    assert await cache.get("s1") is None


@pytest.mark.asyncio
async def test_sources_cache_size_excludes_expired_entries():
    current_time = {"value": 2000.0}
    cache = SourcesCache(max_size=3, ttl_seconds=10, now_fn=lambda: current_time["value"])

    await cache.set("s1", ["one"])
    await cache.set("s2", ["two"])
    assert await cache.size() == 2

    current_time["value"] = 2015.0

    assert await cache.size() == 0
