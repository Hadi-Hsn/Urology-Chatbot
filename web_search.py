"""Web search module using DuckDuckGo (no API key needed)."""

from duckduckgo_search import DDGS

# Authoritative medical domains to prioritize
TRUSTED_DOMAINS = [
    "auanet.org",  # American Urological Association
    "uroweb.org",  # European Association of Urology
    "nhs.uk",  # NHS
    "nih.gov",  # NIH / MedlinePlus / PubMed
    "medlineplus.gov",
    "mayoclinic.org",
    "clevelandclinic.org",
    "hopkinsmedicine.org",
    "uptodate.com",
    "cancer.org",
    "urologyhealth.org",
    "ncbi.nlm.nih.gov",
    "pubmed.ncbi.nlm.nih.gov",
    "nice.org.uk",  # NICE guidelines
    "webmd.com",
]


def search_medical(query: str, max_results: int = 5) -> list[dict]:
    """Search the web for medical information, preferring authoritative sources.

    Returns a list of dicts with keys: title, url, snippet.
    """
    search_query = f"urology {query} site:({' OR site:'.join(TRUSTED_DOMAINS[:6])})"

    results = []
    try:
        with DDGS() as ddgs:
            for r in ddgs.text(search_query, max_results=max_results):
                results.append(
                    {
                        "title": r.get("title", ""),
                        "url": r.get("href", ""),
                        "snippet": r.get("body", ""),
                    }
                )
    except Exception:
        pass

    # If trusted-domain search returned few results, do a broader search
    if len(results) < 2:
        try:
            with DDGS() as ddgs:
                for r in ddgs.text(f"urology patient {query}", max_results=max_results):
                    results.append(
                        {
                            "title": r.get("title", ""),
                            "url": r.get("href", ""),
                            "snippet": r.get("body", ""),
                        }
                    )
        except Exception:
            pass

    # Deduplicate by URL
    seen = set()
    unique = []
    for r in results:
        if r["url"] not in seen:
            seen.add(r["url"])
            unique.append(r)
    return unique[:max_results]
