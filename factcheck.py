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
_FALSE_WORDS = r" "
_MISLEADING_WORDS = r" "
_TRUE_WORDS = r" "

def normalize_rating(text: str):

    return None

# def fetch(headline: str) -> dict:


# def parse_claims(data: dict, headline: str) -> dict:


# def check_factcheck(headline: str) -> dict:
