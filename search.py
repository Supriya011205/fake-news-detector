from urllib.parse import quote, urlparse

import feedparser
from ddgs import DDGS


def _domain(url: str) -> str:
    host = urlparse(url or "").netloc.lower()
    return host[4:] if host.startswith("www.") else host


def search_news(headline: str, max_results: int = 8) -> list[dict]:
    """Search live news. Each article has: title, source, domain, date, snippet, url."""
    articles = []

    # 1) DuckDuckGo News
    try:
        for r in DDGS().news(headline, max_results=max_results):
            articles.append({
                "title": r.get("title", ""),
                "source": r.get("source", "Unknown"),
                "domain": _domain(r.get("url", "")),
                "date": r.get("date", ""),
                "snippet": r.get("body", ""),
                "url": r.get("url", ""),
            })
    except Exception as e:
        print("DuckDuckGo search failed:", e)

    # 2) Google News RSS (India edition)
    try:
        url = ("https://news.google.com/rss/search?q="
               f"{quote(headline)}&hl=en-IN&gl=IN&ceid=IN:en")
        feed = feedparser.parse(url)
        for e in feed.entries[:max_results]:
            src = e.get("source", {})
            articles.append({
                "title": e.get("title", ""),
                "source": src.get("title", "Google News"),
                "domain": _domain(src.get("href", "")),
                "date": e.get("published", ""),
                "snippet": "",
                "url": e.get("link", ""),
            })
    except Exception as e:
        print("Google News RSS failed:", e)

    # Remove duplicates (same title)
    seen, unique = set(), []
    for a in articles:
        key = a["title"].strip().lower()
        if key and key not in seen:
            seen.add(key)
            unique.append(a)
    return unique


if __name__ == "__main__":
    results = search_news("India wins cricket match")
    print(f"Found {len(results)} articles")
    for a in results[:5]:
        print("-", a["domain"], "|", a["source"], "|", a["title"])