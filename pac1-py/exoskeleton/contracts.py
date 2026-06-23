from dataclasses import dataclass


@dataclass(frozen=True)
class TaskClassification:
    families: tuple[str, ...]
    mutation_risk: bool
    private_data_risk: bool
    high_ambiguity: bool


@dataclass(frozen=True)
class ModelDecision:
    model: str
    escalated: bool
    reason: str
