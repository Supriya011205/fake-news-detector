"""
Module 3: Evidence Scoring Module  (the original logic of the project)

Takes the articles from search.py, the AI verdict (ai_judge.py) and the
fact-check rating (factcheck.py) and produces ONE credibility score (0-100)
and a verdict: True / Misleading / False / Unverified.

Steps
  1. Classify every article as SUPPORTING, DEBUNKING or IRRELEVANT.
  2. Compute four sub-scores, each from 0 to 100.
  3. Combine them with the weighted formula.
  4. Apply override rules and turn the score into a verdict.
"""

import json
import re
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path


# Tuned on the 49 "tune" headlines of the evaluation (see evaluation/evaluate.py).
# The first design was 0.35 / 0.25 / 0.25 / 0.15 with TRUE_MIN = 70.
WEIGHTS = {
    "trusted": 0.20,
    "count": 0.15,
    "ai": 0.50,
    "factcheck": 0.15,
}

TRUSTED_FULL = 3         # 3 or more trusted outlets -> trusted score 100
COUNT_FULL = 8           # 8 or more independent outlets -> count score 100
RELEVANCE_MIN = 0.5      # an article must contain 50% of the headline's key words
MIN_SUPPORTING = 2       # fewer supporting articles than this -> "Unverified"
TRUE_MIN = 60            # score >= 60 -> True (first design: 70)
MISLEADING_MIN = 40      # score 40 to 69 -> Misleading, below 40 -> False
FACTCHECK_FALSE_CAP = 20 # reliable fact-check says False -> score cannot exceed 20
DEBUNK_CAP = 35          # debunk articles outnumber supporting ones -> cap at 35
MIN_DEBUNK = 1           # at least this many contradicting articles before the cap applies
IMPOSSIBLE_CAP = 10      # claim is physically impossible and nothing supports it

# Verdict (from AI or fact-check) converted to a 0-100 number
VERDICT_POINTS = {
    "True": 100,
    "Misleading": 40,
    "Unverified": 50,
    "False": 0,
}

# Words that show an article is about debunking, not reporting, the claim
DEBUNK_PATTERN = re.compile(
    r"\b(fact[- ]?check\w*|fake|false|hoax|debunk\w*|misleading|baseless|"
    r"not true|no truth|misinformation|rumou?rs?|viral (?:claim|video|post|message))\b",
    re.IGNORECASE,
)

STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "in", "on", "at", "to", "for", "with",
    "by", "from", "is", "are", "was", "were", "be", "been", "has", "have", "had",
    "will", "says", "said", "that", "this", "it", "its", "as", "after", "over",
    "new", "not", "but", "his", "her", "their", "into", "than", "up", "out",
}

_SOURCES_FILE = Path(__file__).parent / "trusted_sources.json"

RECENT_DAYS = 30  # articles older than this are treated as stale evidence


def parse_date(text):
    """Read a date from DuckDuckGo (ISO) or Google RSS (RFC 822). None if unreadable."""
    if not text:
        return None
    try:
        dt = datetime.fromisoformat(str(text).replace("Z", "+00:00"))
    except ValueError:
        try:
            dt = parsedate_to_datetime(str(text))
        except (TypeError, ValueError):
            return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def filter_recent(articles: list, days: int = RECENT_DAYS, now=None) -> tuple:
    """Split articles into (recent, old). Unreadable dates are kept as recent."""
    now = now or datetime.now(timezone.utc)
    recent, old = [], []
    for a in articles:
        d = parse_date(a.get("date"))
        if d is not None and (now - d).days > days:
            old.append(a)
        else:
            recent.append(a)
    return recent, old


def load_sources(path=_SOURCES_FILE) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# ---------- Step 1: classify articles ----------

def _words(text: str) -> set:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower())
            if w not in STOPWORDS and len(w) > 1}


def _outlet_key(article: dict) -> str:
    """Outlet identity: the domain if we have it, else the outlet name."""
    return (article.get("domain") or article.get("source") or "").lower()


def _domain_matches(domain: str, listed: list) -> bool:
    domain = domain.lower()
    return any(domain == d or domain.endswith("." + d) for d in listed)


def _is_fact_checker(article: dict, fact_checkers: list) -> bool:
    url = (article.get("url") or "").lower()
    domain = (article.get("domain") or "").lower()
    return any(fc in url or domain == fc for fc in fact_checkers)


def classify_articles(headline: str, articles: list, sources: dict) -> dict:
    """Split articles into supporting / debunking / irrelevant."""
    head_words = _words(headline)
    head_debunk = {m.lower() for m in DEBUNK_PATTERN.findall(headline)}
    result = {"supporting": [], "debunking": [], "irrelevant": []}

    for a in articles:
        # 1. If Gemini labelled this article (a["stance"]), trust the label.
        #    It understands paraphrases ("hikes" = "raises") and changed details.
        stance = a.get("stance")
        if stance == "supports":
            result["supporting"].append(a)
            continue
        if stance == "contradicts":
            result["debunking"].append(a)
            continue
        if stance == "unrelated":
            result["irrelevant"].append(a)
            continue

        # 2. No label (AI unavailable, or article not sent to the AI):
        #    fall back to the keyword rules.
        text = f"{a.get('title', '')} {a.get('snippet', '')}"

        overlap = len(head_words & _words(text)) / max(len(head_words), 1)
        if overlap < RELEVANCE_MIN:
            result["irrelevant"].append(a)
            continue

        # Debunking: fact-check site, or debunk words that are NOT in the
        # headline itself (so "Fake currency seized" is not treated as debunk)
        found = {m.lower() for m in DEBUNK_PATTERN.findall(text)}
        if _is_fact_checker(a, sources["fact_checkers"]) or (found - head_debunk):
            result["debunking"].append(a)
        else:
            result["supporting"].append(a)
    return result


# ---------- Step 2: the four sub-scores (each 0-100) ----------

def count_independent(articles: list) -> int:
    """One per outlet; copies of the same wire story (same title) count once."""
    outlets, titles = set(), set()
    for a in articles:
        key = _outlet_key(a)
        title = re.sub(r"[^a-z0-9]", "", a.get("title", "").lower())
        if key in outlets or (title and title in titles):
            continue
        outlets.add(key)
        titles.add(title)
    return len(outlets)


def trusted_score(supporting: list, sources: dict) -> tuple:
    trusted = {_outlet_key(a) for a in supporting
               if _domain_matches(a.get("domain", ""), sources["trusted_outlets"])}
    return min(len(trusted) / TRUSTED_FULL, 1) * 100, len(trusted)


def count_score(supporting: list) -> tuple:
    n = count_independent(supporting)
    return min(n / COUNT_FULL, 1) * 100, n


def verdict_to_points(verdict):
    return VERDICT_POINTS.get(verdict) if verdict else None


# ---------- Step 3 + 4: combine, override, verdict ----------

def compute_score(headline, articles, ai_verdict=None, factcheck_rating=None,
                  weights=None, sources=None, ai_impossible=False) -> dict:
    """
    headline          the text the user typed
    articles          list from search.search_news()
    ai_verdict        "True" / "Misleading" / "False" / "Unverified" or None
    factcheck_rating  "True" / "Misleading" / "False" or None (no fact-check found)
    weights           optional dict to try other weights during evaluation
    ai_impossible     True when the AI says the claim is physically impossible

    A component that is not available (None) is left out and the remaining
    weights are re-scaled, so a headline with no fact-check is not punished.
    """
    sources = sources or load_sources()
    w = weights or WEIGHTS
    groups = classify_articles(headline, articles, sources)
    sup, deb = groups["supporting"], groups["debunking"]

    t_score, n_trusted = trusted_score(sup, sources)
    c_score, n_outlets = count_score(sup)
    parts = {
        "trusted": t_score,
        "count": c_score,
        "ai": verdict_to_points(ai_verdict),
        "factcheck": verdict_to_points(factcheck_rating),
    }

    available = {k: v for k, v in parts.items() if v is not None}
    total_w = sum(w[k] for k in available) or 1
    score = sum(w[k] * v for k, v in available.items()) / total_w

    notes = []

    if factcheck_rating == "False":
        score = min(score, FACTCHECK_FALSE_CAP)
        notes.append("A fact-checker has rated this claim False.")
    if deb:
        if len(deb) >= MIN_DEBUNK and len(deb) > len(sup):
            score = min(score, DEBUNK_CAP)
        notes.append(f"{len(deb)} article(s) appear to question or debunk this claim, "
                     f"versus {len(sup)} supporting it.")

    if n_trusted == 0:
        notes.append("No trusted outlet in our list reported this.")
    if n_outlets < MIN_SUPPORTING:
        notes.append(f"Only {n_outlets} independent source(s) support this.")

    score = round(score, 1)

    no_evidence = len(sup) < MIN_SUPPORTING and factcheck_rating is None and not deb
    if no_evidence and ai_impossible:
        # Nothing supports it AND it goes against basic facts (snow in Mumbai).
        # Only this narrow case turns "no evidence" into "False".
        score = min(score, IMPOSSIBLE_CAP)
        verdict = "False"
        notes.append("This claim goes against basic, well-established facts.")
    elif no_evidence:
        verdict = "Unverified"
        notes.append("Too little evidence found to decide.")
    elif score >= TRUE_MIN:
        verdict = "True"
    elif score >= MISLEADING_MIN:
        verdict = "Misleading"
    else:
        verdict = "False"

    return {
        "score": score,
        "verdict": verdict,
        "components": {k: (None if v is None else round(v, 1)) for k, v in parts.items()},
        "counts": {
            "supporting": len(sup),
            "debunking": len(deb),
            "irrelevant": len(groups["irrelevant"]),
            "independent_outlets": n_outlets,
            "trusted_outlets": n_trusted,
        },
        "supporting": sup,
        "debunking": deb,
        "notes": notes,
    }