
import re
from typing import Any


# Normalize common variations in job titles.
SYNONYMS = {
    "developer": {"developer", "engineer", "programmer"},
    "engineer": {"engineer", "developer", "programmer"},
    "backend": {"backend", "back-end", "server-side"},
    "frontend": {"frontend", "front-end", "client-side"},
    "qa": {"qa", "quality", "testing", "test"},
}

# These words are too generic to establish role relevance.
GENERIC_TERMS = {
    "junior",
    "senior",
    "mid",
    "level",
    "lead",
    "principal",
    "staff",
    "associate",
    "manager",
    "specialist",
    "intern",
    "remote",
    "onsite",
    "on-site",
}


def tokenize(value: str) -> set[str]:
    """Convert text into normalized searchable tokens."""
    return set(re.findall(r"[a-z0-9]+", value.lower()))


def expand_role_terms(role: str) -> set[str]:
    """Expand role keywords to account for common title variations."""
    terms = tokenize(role) - GENERIC_TERMS

    expanded = set(terms)

    for term in terms:
        expanded.update(SYNONYMS.get(term, {term}))

    return expanded


def location_matches(
    posting_location: str,
    requested_location: str,
) -> bool:
    """Check location compatibility, including common city aliases."""

    aliases = {
        "bengaluru": {"bengaluru", "bangalore"},
        "bangalore": {"bengaluru", "bangalore"},
    }

    requested = requested_location.strip().lower()
    actual = posting_location.strip().lower()

    accepted_names = aliases.get(requested, {requested})

    return any(
        name in actual
        for name in accepted_names
    )



def evaluate_posting(
    posting: dict[str, Any],
    role: str,
    location: str,
) -> dict[str, Any]:
    """Evaluate one posting against the requested role and location."""

    title = posting.get("title", "")
    description = posting.get("description", "")
    posting_location = posting.get("location", "")

    if not isinstance(title, str) or not title.strip():
        return {
            "posting_id": posting.get("posting_id"),
            "eligible": False,
            "relevance_score": 0.0,
            "reasons": ["Missing job title."],
        }

    if not isinstance(description, str):
        description = ""

    if not isinstance(posting_location, str):
        posting_location = ""

    role_groups = build_role_term_groups(role)

    title_terms = tokenize(title)
    description_terms = tokenize(description)

    if not role_groups:
        return {
            "posting_id": posting.get("posting_id"),
            "eligible": False,
            "relevance_score": 0.0,
            "reasons": ["No usable role keywords."],
        }

    title_matches = {
        term
        for term, variations in role_groups.items()
        if title_terms & variations
    }

    description_matches = {
        term
        for term, variations in role_groups.items()
        if description_terms & variations
    }

    total_terms = len(role_groups)

    title_score = len(title_matches) / total_terms
    description_score = len(description_matches) / total_terms

    relevance_score = min(
        1.0,
        (title_score * 0.8) + (description_score * 0.2),
    )

    role_relevant = (
        bool(title_matches)
        and relevance_score >= 0.4
    )

    location_relevant = location_matches(
        posting_location,
        location,
    )

    reasons = []

    if not role_relevant:
        reasons.append("Insufficient role relevance.")

    if not location_relevant:
        reasons.append("Location does not match the requested market.")

    return {
        "posting_id": posting.get("posting_id"),
        "eligible": role_relevant and location_relevant,
        "relevance_score": round(relevance_score, 3),
        "matched_terms": sorted(
            title_matches | description_matches
        ),
        "reasons": reasons,
    }



def evaluate_postings(
    postings: list[dict[str, Any]],
    role: str,
    location: str,
) -> dict[str, Any]:
    """Evaluate a collection of postings and calculate retrieval metrics."""

    evaluations = [
        evaluate_posting(posting, role, location)
        for posting in postings
    ]

    eligible_ids = {
        item["posting_id"]
        for item in evaluations
        if item["eligible"]
    }

    eligible_postings = [
        posting
        for posting in postings
        if posting.get("posting_id") in eligible_ids
    ]

    total = len(postings)
    eligible_count = len(eligible_postings)

    return {
        "evaluated_postings": evaluations,
        "eligible_postings": eligible_postings,
        "relevance_metrics": {
            "retrieved_count": total,
            "eligible_count": eligible_count,
            "rejected_count": total - eligible_count,
            "relevance_rate": round(
                eligible_count / total,
                3,
            ) if total else 0.0,
        },
    }


def build_role_term_groups(role: str) -> dict[str, set[str]]:
    """Map each requested role keyword to its accepted variations."""

    terms = tokenize(role) - GENERIC_TERMS
    groups = {}

    for term in terms:
        variations = SYNONYMS.get(term, {term})

        normalized_variations = set()

        for variation in variations:
            normalized_variations.update(tokenize(variation))

        groups[term] = normalized_variations

    return groups
