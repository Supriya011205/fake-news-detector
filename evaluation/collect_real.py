"""
Collect REAL, recent headlines for evaluation/test_headlines.csv.

It reads Google News topic feeds (business, nation, world, sports, science,
technology, entertainment, health), keeps only headlines that

  * were published in the last 21 days, and
  * come from an outlet in trusted_sources.json, and
  * look like plain news (no questions, "live", "watch", opinion, listicles).

Run from the project folder:

    python evaluation/collect_real.py --n 45        # writes evaluation/real_candidates.csv
    (open real_candidates.csv, DELETE any row that is unclear, an opinion piece
     or not really news - you are the final checker of the "real" label)
    python evaluation/collect_real.py --append      # adds the rows to test_headlines.csv

The rows use the same columns as test_headlines.csv (label = real,
split = tune/test decided by a fixed hash so it is repeatable).
"""

import argparse
import csv
import hashlib
import os
import re
import sys
from datetime import datetime, timedelta, timezone
from urllib.parse import urlparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import feedparser
import requests

from scoring import _domain_matches, _words, load_sources, parse_date

HERE = os.path.dirname(os.path.abspath(__file__))
TEST_CSV = os.path.join(HERE, "test_headlines.csv")
CANDIDATES = os.path.join(HERE, "real_candidates.csv")

TOPICS = ["BUSINESS", "NATION", "WORLD", "SPORTS", "SCIENCE",
          "TECHNOLOGY", "ENTERTAINMENT", "HEALTH"]
FEED = "https://news.google.com/rss/headlines/section/topic/{topic}?hl=en-IN&gl=IN&ceid=IN:en"
MAX_AGE_DAYS = 21
MIN_WORDS, MAX_WORDS = 6, 18
COLUMNS = ["headline", "label", "split", "type", "source_of_label"]

# Headlines that are not plain news, or that talk about fakes (confusing for a "real" label)
SKIP = re.compile(
    r"(\?|\blive\b|\bwatch\b|\bphotos?\b|\bvideos?\b|\bopinion\b|\bexplained\b|"
    r"\bhow to\b|\bwhy\b|\bhere'?s\b|\bwhat to\b|\btop \d+\b|\bhoroscope\b|\bviral\b|"
    r"fact[- ]?check|\bfake\b|\bhoax\b|\brumou?rs?\b|\bsay(s)? (he|she|they)\b|\|)",
    re.IGNORECASE,
)


def fetch_topic(topic: str) -> bytes:
    resp = requests.get(FEED.format(topic=topic), timeout=15,
                        headers={"User-Agent": "Mozilla/5.0 (TruthLens student project)"})
    resp.raise_for_status()
    return resp.content


def parse_feed(content: bytes, trusted: list, now: datetime) -> list:
    """Turn one feed into candidate dicts (already filtered)."""
    out = []
    for e in feedparser.parse(content).entries:
        title = (e.get("title") or "").strip()
        src = e.get("source") or {}
        outlet = (src.get("title") or "").strip()
        if outlet and title.endswith(" - " + outlet):
            title = title[: -len(" - " + outlet)].strip()
        elif " - " in title:
            title, outlet = [x.strip() for x in title.rsplit(" - ", 1)]

        domain = urlparse(src.get("href") or "").netloc.lower().removeprefix("www.")
        if not domain or not _domain_matches(domain, trusted):
            continue
        published = parse_date(e.get("published"))
        if published is None or now - published > timedelta(days=MAX_AGE_DAYS):
            continue
        n_words = len(title.split())
        if not (MIN_WORDS <= n_words <= MAX_WORDS) or SKIP.search(title):
            continue
        out.append({"title": title, "outlet": outlet or domain, "date": published,
                    "link": e.get("link", "")})
    out.sort(key=lambda c: c["date"], reverse=True)
    return out


def similar(a: str, b: str) -> bool:
    wa, wb = _words(a), _words(b)
    return len(wa & wb) / max(min(len(wa), len(wb)), 1) >= 0.7


def pick(per_topic: dict, n: int, existing: list) -> list:
    """Take candidates round-robin across topics, skipping near-duplicates."""
    chosen, seen_titles = [], list(existing)
    queues = {t: list(c) for t, c in per_topic.items()}
    while len(chosen) < n and any(queues.values()):
        for topic in TOPICS:
            q = queues.get(topic) or []
            while q:
                cand = q.pop(0)
                if any(similar(cand["title"], s) for s in seen_titles):
                    continue
                cand["topic"] = topic
                chosen.append(cand)
                seen_titles.append(cand["title"])
                break
            if len(chosen) >= n:
                break
    return chosen


def split_for(headline: str) -> str:
    """Fixed 60/40 split: the same headline always lands in the same group."""
    h = int(hashlib.sha1(headline.lower().encode("utf-8")).hexdigest(), 16)
    return "tune" if h % 10 < 6 else "test"


def read_existing() -> list:
    if not os.path.exists(TEST_CSV):
        return []
    with open(TEST_CSV, newline="", encoding="utf-8") as f:
        return [r["headline"] for r in csv.DictReader(f)]


def collect(n: int):
    trusted = load_sources()["trusted_outlets"]
    now = datetime.now(timezone.utc)
    per_topic = {}
    for topic in TOPICS:
        try:
            per_topic[topic] = parse_feed(fetch_topic(topic), trusted, now)
            print(f"  {topic:<14} {len(per_topic[topic])} usable headlines")
        except Exception as err:  # keep going if one feed is down
            print(f"  {topic:<14} failed: {err}")
            per_topic[topic] = []
    chosen = pick(per_topic, n, read_existing())

    with open(CANDIDATES, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        for c in chosen:
            w.writerow([c["title"], "real", split_for(c["title"]), "real_recent",
                        f'{c["outlet"]}, {c["date"]:%d %b %Y}, {c["link"]}'])
    print(f"\nWrote {len(chosen)} candidates to {CANDIDATES}")
    print("Now open it, delete unclear / opinion / non-news rows, then run with --append.")


def append():
    if not os.path.exists(CANDIDATES):
        raise SystemExit("real_candidates.csv not found - run without --append first.")
    have = {h.lower() for h in read_existing()}
    with open(CANDIDATES, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["headline"].strip()]
    new = [r for r in rows if r["headline"].strip().lower() not in have]
    with open(TEST_CSV, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        for r in new:
            w.writerow({k: r[k] for k in COLUMNS})
    print(f"Added {len(new)} rows to test_headlines.csv ({len(rows) - len(new)} duplicates skipped).")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=45, help="how many real headlines to collect")
    ap.add_argument("--append", action="store_true", help="add real_candidates.csv to test_headlines.csv")
    args = ap.parse_args()
    append() if args.append else collect(args.n)