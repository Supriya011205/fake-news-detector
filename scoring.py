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
from pathlib import Path

WEIGHTS = {
    "trusted":0.35,
    "count": 0.25,
    "ai": 0.25,
    "factcheck": 0.15
}

TRUSTED_FULL = 3    # 3 or more trusted outlets  -> trusted score 100
COUNT_FILL = 8   # 8 or more independent outlets -> count score 100
RELEVANCE_MIN = 0.5  # an article must contain 50% of the headline's key words
MIN_SUPPORTING = 2    # fewer supporting articles than this -> "Unverified"
TRUE_MIN = 70    # score >= 70          -> True
MISLEADING_MIN = 40     # score 40 to 69       -> Misleading, below 40 -> False
FACTCHECK_FALSE_CAP = 20       # reliable fact-check says False -> score cannot exceed 20
DEBUNK_CAP = 35     # debunk articles outnumber supporting ones -> cap at 35

# Verdict (from AI or fact-check) converted to a 0-100 number
VERDICT_POINTS = {
    "True": 100,
    "Misleading": 40,
    "Unverified": 50,
    "False": 0
}

# Words that show an article is about debunking, not reporting, the claim
DEBUNK_PATTERN = re.compile(
    r"\b(fact[- ]?check\w|fake|false|hoax|debunk\w*|misleading|baseless|"
    r"not true|no truth|misinformation|rumou?rs?|viral(?:claim|video|post|message))\b",
    re.IGNORECASE,
)


STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "in", "on", "at", "to", "for", "with",
    "by", "from", "is", "are", "was", "were", "be", "been", "has", "have", "had",
    "will", "says", "said", "that", "this", "it", "its", "as", "after", "over",
    "new", "not", "but", "his", "her", "their", "into", "than", "up", "out"
}

_SOURCES_FILE = Path(__file__).parent / "trusted_sources.json"

