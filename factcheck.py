# Module 4: Fact-Check Module

# Asks the Google Fact Check Tools API whether fact-checkers (BOOM, Alt News,
# Factly, PIB ...) have already rated a similar claim.

# Returns a dict:
#     {
#         "rating":  "True" | "Misleading" | "False" | None,   (None = nothing found)
#         "reviews": [ {publisher, rating_text, rating, url}, ... ],
#         "error":   None, or a message if the call failed
#     }

import os
import re

import requests
from dotenv import load_dotenv

from scoring import RELEVANCE_MIN, _words

load_dotenv()

API_URL = "https://factchecktools.googleapis.com/v1alpha1/claims:search"
_MISLEADING_WORDS = (r"partly|half|mixed|misleading|missing context|exaggerat|"
                     r"out of context|outdated|unproven")
# "untrue", "inaccurate" and "not accurate" must be here, because they contain
# the words "true" and "accurate" and would otherwise be read as True.
_FALSE_WORDS = (r"false|fake|incorrect|inaccurate|untrue|not accurate|not correct|"
                r"hoax|fabricated|not true|no evidence|pants on fire|satire|scam|"
                r"baseless|wrong|doctored|misattributed|debunked|"
                r"does not|do not|doesn't|cannot|no scientific basis|no basis")
_TRUE_WORDS = r"true|correct|accurate|genuine"


def normalize_rating(text: str):
    """Turn a fact-checker's wording into 'True', 'Misleading', 'False' or None."""
    t = (text or "").lower()
    if re.search(_MISLEADING_WORDS, t):
        return "Misleading"
    if re.search(_FALSE_WORDS, t):
        return "False"
    if re.search(_TRUE_WORDS, t):
        return "True"
    return None


def fetch(headline: str) -> dict:
    """Call the API. Raises an error if the key is missing or the call fails."""
    # FACTCHECK_API_KEY is the name used in .env.example
    key = os.getenv("FACTCHECK_API_KEY") or os.getenv("GOOGLE_FACTCHECK_KEY")
    if not key:
        raise RuntimeError("FACTCHECK_API_KEY is missing in the .env file")
    r = requests.get(API_URL,
                     params={"query": headline, "key": key, "pageSize": 5},
                     timeout=10)
    r.raise_for_status()
    return r.json()


def parse_claims(data: dict, headline: str) -> dict:
    """Keep only fact-checks whose claim is about the same thing as the headline."""
    head_words = _words(headline)
    reviews = []
    for claim in data.get("claims", []):
        overlap = len(head_words & _words(claim.get("text", ""))) / max(len(head_words), 1)
        if overlap < RELEVANCE_MIN:
            continue
        for rv in claim.get("claimReview", []):
            reviews.append({
                "publisher": (rv.get("publisher") or {}).get("name", ""),
                "rating_text": rv.get("textualRating", ""),
                "rating": normalize_rating(rv.get("textualRating", "")),
                "url": rv.get("url", ""),
            })
    return {"reviews": reviews}


def overall_rating(reviews: list):
    """Combine several fact-checks into one rating (cautious: any False wins)."""
    ratings = [r["rating"] for r in reviews if r["rating"]]
    if "False" in ratings:
        return "False"
    if "Misleading" in ratings:
        return "Misleading"
    if ratings and all(r == "True" for r in ratings):
        return "True"
    return None


def check_factcheck(headline: str) -> dict:
    """Return {'rating': ..., 'reviews': [...], 'error': None or text}. Never raises."""
    try:
        parsed = parse_claims(fetch(headline), headline)
    except Exception as e:
        return {"rating": None, "reviews": [], "error": f"Fact-check unavailable: {e}"}
    return {"rating": overall_rating(parsed["reviews"]),
            "reviews": parsed["reviews"], "error": None}


if __name__ == "__main__":
    import json
    import sys

    text = " ".join(sys.argv[1:]) or "Drinking hot water cures cancer"
    print(json.dumps(check_factcheck(text), indent=2, ensure_ascii=False))