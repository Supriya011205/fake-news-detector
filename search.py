from urllib.parse import quote

import feedparser
from ddgs import DDGS


def search_news(headline: str, max_results: int = 8) -> list[dict]:
    """Search live news and return a list of articles.

    Each article is a dict with: title, source, date, snippet, url.
    """
    articles = []

    # 1) DuckDuckGo News
    try:
        for r in DDGS().news(headline, max_results=max_results):
            articles.append({
                "title": r.get("title", ""),
                "source": r.get("source", "Unknown"),
                "date": r.get("date", ""),
                "snippet": r.get("body", ""),
                "url": r.get("url", ""),
            })
    except Exception as e:
        print("DuckDuckGo search failed:", e)

    # 2) Google News RSS (India edition)
    try:
        url = (
            "https://news.google.com/rss/search?q="
            f"{quote(headline)}&hl=en-IN&gl=IN&ceid=IN:en"
        )
        feed = feedparser.parse(url)
        for e in feed.entries[:max_results]:
            articles.append({
                "title": e.get("title", ""),
                "source": e.get("source", {}).get("title", "Google News"),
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
    # Quick test: run  python search.py
    results = search_news("India wins cricket match")
    print(f"Found {len(results)} articles")
    for a in results[:5]:
        print("-", a["source"], "|", a["title"])