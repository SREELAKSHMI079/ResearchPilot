
import os
import time
from functools import lru_cache
from urllib.parse import (
    parse_qsl,
    urlencode,
    urlsplit,
    urlunsplit
)

from tavily import TavilyClient
from app.tools.registry import register_tool


@lru_cache(maxsize=1)
def get_tavily_client(api_key: str):
    """Reuse the Tavily client across searches."""
    return TavilyClient(api_key=api_key)


def is_valid_url(url: str) -> bool:
    """Accept only valid HTTP and HTTPS URLs."""
    try:
        parsed = urlsplit(url)
        return (
            parsed.scheme in ("http", "https")
            and bool(parsed.netloc)
        )
    except ValueError:
        return False






TRUSTED_DOMAINS = {
    # Official AI research organizations
    "openai.com": 5,
    "deepmind.google": 5,
    "blog.google": 5,
    "anthropic.com": 5,
    "ai.meta.com": 5,
    "microsoft.com": 5,
    "nvidia.com": 5,

    # Academic and scientific research
    "arxiv.org": 4,
    "nature.com": 4,
    "science.org": 4,
    "acm.org": 4,
    "ieee.org": 4,
    "hai.stanford.edu": 4,
    "mit.edu": 4,

    # Established technology journalism
    "technologyreview.com": 3,
    "reuters.com": 3,
    "theverge.com": 3,
    "wired.com": 3,
    "arstechnica.com": 3,
}





def get_source_score(url: str) -> int:
    """Score sources using their registered domain."""

    try:
        domain = urlsplit(url).hostname

        if not domain:
            return 0

        domain = domain.lower().removeprefix("www.")

        for trusted_domain, score in TRUSTED_DOMAINS.items():
            if (
                domain == trusted_domain
                or domain.endswith("." + trusted_domain)
            ):
                return score

        return 1

    except ValueError:
        return 0




def remove_duplicate_sources(results: list) -> list:
    """Remove duplicate URLs, including tracking-parameter variants."""

    unique_results = []
    seen_urls = set()

    tracking_params = {
        "msockid",
        "gclid",
        "fbclid",
    }

    for result in results:
        parsed = urlsplit(result["url"])

        clean_query = [
            (key, value)
            for key, value in parse_qsl(parsed.query)
            if key.lower() not in tracking_params
            and not key.lower().startswith("utm_")
        ]

        normalized_url = urlunsplit((
            parsed.scheme.lower(),
            parsed.netloc.lower(),
            parsed.path.rstrip("/"),
            urlencode(sorted(clean_query)),
            ""
        ))

        if normalized_url not in seen_urls:
            seen_urls.add(normalized_url)

            result["url"] = normalized_url
            unique_results.append(result)

    return unique_results



def web_search(query: str, max_results: int = 5) -> dict:
    """Search the web and return validated research sources."""

    if not isinstance(query, str) or not query.strip():
        raise ValueError("Search query cannot be empty.")

    if not isinstance(max_results, int) or isinstance(max_results, bool):
        raise TypeError("max_results must be an integer.")

    max_results = max(1, min(max_results, 10))

    api_key = os.getenv("TAVILY_API_KEY")

    if not api_key:
        raise ValueError("TAVILY_API_KEY is missing from .env")

    client = get_tavily_client(api_key)

    start_time = time.perf_counter()

    response = client.search(
        query=query.strip(),
        search_depth="basic",
        max_results=max_results,
        include_domains=list(TRUSTED_DOMAINS.keys())
    )

    elapsed = time.perf_counter() - start_time

    results = []

    for item in response.get("results", []):
        url = item.get("url", "")

        if not is_valid_url(url):
            continue

        results.append({
            "title": item.get("title", ""),
            "url": url,
            "content": item.get("content", ""),
            "source_score": get_source_score(url)
        })
    results = remove_duplicate_sources(results)

    results.sort(
        key=lambda item: item["source_score"],
        reverse=True
    )

    print(f"[Web Search] Retrieved {len(results)} sources in {elapsed:.2f}s")

    return {
        "query": query,
        "total_results": len(results),
        "results": results
    }


register_tool(
    "web_search",
    web_search,
    "Search the internet for current information. Return validated HTTP/HTTPS source URLs, titles and relevant content.",
    {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "The topic or question to search for."
            },
            "max_results": {
                "type": "integer",
                "description": "Maximum number of search results, between 1 and 10."
            }
        },
        "required": ["query"]
    }
)
