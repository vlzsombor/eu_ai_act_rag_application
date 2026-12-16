"""Grounding helpers for Project 4 agent evaluation."""

from __future__ import annotations


def context_id_set(context: list[dict]) -> set[str]:
    return {str(item.get("id", "")) for item in context if item.get("id")}


def requires_refinement(answer: str, context: list[dict]) -> bool:
    if not context:
        return True
    text = answer.lower()
    return (
        "cannot answer" in text
        or "don't have enough" in text
        or "temporarily unavailable" in text
    )

