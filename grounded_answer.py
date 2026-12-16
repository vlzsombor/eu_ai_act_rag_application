from typing import Literal
from pydantic import BaseModel, Field, ValidationInfo, field_validator
from pydantic_ai import Agent, RunContext, ModelRetry


class GroundedAnswer(BaseModel):
    answer: str = Field(
        description="Answer based only on the provided context chunks."
        "If the context is insufficient, say so explicitly."
    )
    source_ids: list[str] = Field(
        description="Ids of the context chunks that directly support the answer. "
        "Use only IDs that appear in the context. Empty if no chunk supports an answer."
    )
    confidence: Literal["high", "medium", "low"] = Field(
        description="high: answer stated directly in the chunks; "
        "medium: requires combining or interpreting chunks; "
        "low: only partially supported."
    )

    @field_validator("source_ids")
    @classmethod
    def ids_must_be_injected(cls, v: list[str], info: ValidationInfo) -> list[str]:
        allowed = (info.context or {}).get("allowed_ids")
        if allowed is not None:
            unknown = set(v) - set(allowed)
            if unknown:
                raise ValueError(f"Unknown chunk IDs: {sorted(unknown)}")
        return list(dict.fromkeys(v))
