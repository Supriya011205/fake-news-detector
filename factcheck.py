# Module 4: Fact-Check Module

# Asks the Google Fact Check Tools API whether fact-checkers (BOOM, Alt News,
# Factly, PIB ...) have already rated a similar claim.

# Returns a dict:
#     {
#         "rating":  "True" | "Misleading" | "False" | None,   (None = nothing found)
#         "reviews": [ {publisher, title, url, rating, date}, ... ],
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
_FALSE_WORDS = (r"false|fake|incorrect|hoax|fabricated|not true|no evidence|"
                r"pants on fire|satire|scam|baseless|wrong|doctored|misattributed")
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
    key = os.getenv("GOOGLE_FACTCHECK_KEY")
    if not key:
        return {}
    try:
        r = requests.get(API_URL,
                         params={"query": headline, "key": key, "pageSize": 5},
                         timeout=10)
        return r.json() if r.ok else {}
    except Exception as e:
        print("Fact check failed:", e)
        return {}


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
                "publisher": rv.get("publisher", {}).get("name", ""),
                "rating_text": rv.get("textualRating", ""),
                "rating": normalize_rating(rv.get("textualRating", "")),
                "url": rv.get("url", ""),
            })
    return {"reviews": reviews}


def check_factcheck(headline: str) -> dict:
    """Return {'rating': 'True'/'Misleading'/'False'/None, 'reviews': [...]}."""
    parsed = parse_claims(fetch(headline), headline)
    ratings = [r["rating"] for r in parsed["reviews"] if r["rating"]]
    if "False" in ratings:
        overall = "False"
    elif "Misleading" in ratings:
        overall = "Misleading"
    elif ratings and all(r == "True" for r in ratings):
        overall = "True"
    else:
        overall = None
    return {"rating": overall, "reviews": parsed["reviews"]}


if __name__ == "__main__":
    print(check_factcheck("Drinking hot water cures cancer"))