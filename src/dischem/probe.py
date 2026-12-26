"""Leaderboard-probe arithmetic.

The overall score is the mean of 10 field scores. Blanking a group of fields in an otherwise
identical file removes exactly that group's contribution, so

    group points = n_fields * (score_full - score_blanked)

Example (public leaderboard, 8 Dec 2026): full file 0.6304, same file with the 3 text fields blank
0.4001 -> text fields earn 2.30 of 3 points; the other 7 fields earn 6.30 - 2.30 = 4.00 of 7.
"""

from __future__ import annotations

N_FIELDS = 10


def group_points(score_full: float, score_blanked: float, n_fields: int = N_FIELDS) -> float:
    """Points (out of n_fields) contributed by the fields that were blanked."""
    if not (0.0 <= score_blanked <= score_full <= 1.0):
        raise ValueError("expected 0 <= blanked <= full <= 1")
    return n_fields * (score_full - score_blanked)


def field_map(score_full: float, score_text_blank: float, n_text: int = 3) -> dict[str, float]:
    """Text vs structured points and per-field averages from one text-blank probe."""
    total = N_FIELDS * score_full
    text = group_points(score_full, score_text_blank)
    structured = total - text
    return {
        "total_points": round(total, 3),
        "text_points": round(text, 3),
        "structured_points": round(structured, 3),
        "text_per_field": round(text / n_text, 3),
        "structured_per_field": round(structured / (N_FIELDS - n_text), 3),
    }
