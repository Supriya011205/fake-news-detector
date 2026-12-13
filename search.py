"""
Module 2: News Search Module (merged version)

Searches DuckDuckGo News and Google News RSS at the same time and returns
ONE list of articles. Each article is a dict with:
    title, source, domain, date, snippet, url
"""

import html
import re
import time
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import quote, urlparse

import feedparser
import requests
from ddgs import DDGS

TIMEOUT = 8        # seconds to wait for each search engine
RETRY_WAITS = (1.5, 4)   # Google News sometimes answers 429 (too many requests): wait, try again


def _clean(text: str) -> str:
    """Remove HTML tags and extra spaces."""
    text = re.sub(r"<[^>]+>", " ", text or "")
    return re.sub(r"\s+", " ", html.unescape(text)).strip()


def _domain(url: str) -> str:
    """'https://www.thehindu.com/news/x' -> 'thehindu.com'"""
    netloc = urlparse(url or "").netloc.lower()
    return netloc[4:] if netloc.startswith("www.") else netloc


def _title_key(title: str) -> str:
    """Letters and digits only, used to spot duplicate titles."""
    return re.sub(r"[^a-z0-9]", "", title.lower())[:60]


def _search_duckduckgo(headline: str, max_results: int, errors: list | None = None) -> list:
    try:
        try:
            engine = DDGS(timeout=TIMEOUT)
        except TypeError:                 # older versions have no timeout option
            engine = DDGS()
        results = []
        for r in engine.news(headline, max_results=max_results):
            url = r.get("url", "")
            results.append({
                "title": _clean(r.get("title", "")),
                "source": r.get("source", "Unknown"),
                "domain": _domain(url),
                "date": r.get("date", ""),
                "snippet": _clean(r.get("body", "")),
                "url": url,
            })
        return results
    except Exception as e:
        # "No results found" is a normal answer for a made-up headline, not a failure
        if "no results found" in str(e).lower():
            return []
        print("DuckDuckGo search failed:", e)
        if errors is not None:
            errors.append(f"DuckDuckGo: {e}")
        return []


def _download(url: str):
    """GET with a timeout; wait and retry a couple of times on 429 / server errors."""
    last = "unknown error"
    for wait in (0,) + RETRY_WAITS:
        if wait:
            time.sleep(wait)
        try:
            resp = requests.get(url, timeout=TIMEOUT, headers={"User-Agent": "Mozilla/5.0"})
        except (requests.Timeout, requests.ConnectionError) as e:
            last = str(e)
            continue
        if resp.status_code in (429, 500, 502, 503, 504):
            last = f"HTTP {resp.status_code}"
            continue
        resp.raise_for_status()
        return resp
    raise RuntimeError(last)


def _search_google(headline: str, max_results: int, errors: list | None = None) -> list:
    try:
        rss = ("https://news.google.com/rss/search?q="
               f"{quote(headline)}&hl=en-IN&gl=IN&ceid=IN:en")
        # download with a timeout first (feedparser alone can hang)
        resp = _download(rss)
        feed = feedparser.parse(resp.content)

        results = []
        for e in feed.entries[:max_results]:
            src = e.get("source", {}) or {}
            name = src.get("title", "Google News")
            title = e.get("title", "")
            # Google adds " - Outlet Name" at the end of every title
            if name and title.endswith(" - " + name):
                title = title[: -len(" - " + name)]
            results.append({
                "title": _clean(title),
                "source": name,
                # the article link is a Google redirect, so use the outlet's own address
                "domain": _domain(src.get("href", "")),
                "date": e.get("published", ""),
                "snippet": _clean(e.get("summary", "")),
                "url": e.get("link", ""),
            })
        return results
    except Exception as e:
        print("Google News RSS failed:", e)
        if errors is not None:
            errors.append(f"Google News: {e}")
        return []


def search_news(headline: str, max_results: int = 8, errors: list | None = None) -> list[dict]:
    """
    Search both engines at the same time and return a list of unique articles.
    If you pass a list as `errors`, a message is added for every engine that FAILED
    (an empty answer is not a failure).
    """
    with ThreadPoolExecutor(max_workers=2) as pool:
        ddg = pool.submit(_search_duckduckgo, headline, max_results, errors)
        google = pool.submit(_search_google, headline, max_results, errors)
        articles = ddg.result() + google.result()

    # Remove duplicates: same link, or same title from the same outlet
    seen, unique = set(), []
    for a in articles:
        key = (a["domain"] or a["source"], _title_key(a["title"]))
        if a["title"] and key not in seen and a["url"] not in seen:
            seen.add(key)
            seen.add(a["url"])
            unique.append(a)
    return unique


if __name__ == "__main__":
    # Quick test:  python search.py
    import time

    start = time.perf_counter()
    results = search_news("India wins cricket match")
    print(f"Found {len(results)} articles in {time.perf_counter() - start:.1f}s")
    for a in results[:5]:
        print("-", a["source"], f"({a['domain']})", "|", a["title"])