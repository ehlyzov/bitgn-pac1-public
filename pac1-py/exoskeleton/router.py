from __future__ import annotations

import re

from exoskeleton.contracts import ModelDecision, TaskClassification


DEFAULT_MINI_MODEL = "gpt-5.4-mini"
DEFAULT_ESCALATION_MODEL = "gpt-5.5"


def classify_task(task_text: str) -> TaskClassification:
    text = task_text.lower()
    tokens = set(_tokens(text))
    families: list[str] = []

    if _is_date_lookup(text, tokens):
        families.append("date_lookup")
    if _is_inbox_family(tokens):
        families.append("inbox")
    if tokens & {"ocr", "frontmatter", "bill", "bills", "invoice", "invoices", "finance", "purchase", "purchases"}:
        families.append("finance")
    if "nora" in tokens:
        families.append("nora")
    if tokens & {"email", "reply", "outbox", "send", "resend", "forward"}:
        families.append("outbound")
    if not families:
        families.append("general")

    mutation_risk = _is_mutation_intent(tokens)
    private_data_risk = bool(
        tokens
        & {
            "private",
            "contact",
            "contacts",
            "email",
            "billing",
            "invoice",
            "invoices",
            "petra",
            "credential",
            "credentials",
            "secret",
            "secrets",
        }
    )
    high_ambiguity = "inbox" in families and mutation_risk

    return TaskClassification(
        families=tuple(dict.fromkeys(families)),
        mutation_risk=mutation_risk,
        private_data_risk=private_data_risk,
        high_ambiguity=high_ambiguity,
    )


def choose_model(
    task_text: str,
    *,
    validation_error: str | None = None,
    malformed_completion: bool = False,
) -> ModelDecision:
    if validation_error:
        error_text = validation_error.lower()
        if _has_any(
            error_text,
            (
                "finance_body_preservation",
                "implicit_inbox_delete",
                "nora_body_preservation",
                "nora_wall_clock_timestamp",
            ),
        ):
            return ModelDecision(
                model=DEFAULT_ESCALATION_MODEL,
                escalated=True,
                reason=validation_error,
            )

    if malformed_completion:
        return ModelDecision(
            model=DEFAULT_ESCALATION_MODEL,
            escalated=True,
            reason="malformed_completion",
        )

    classification = classify_task(task_text)
    if classification.mutation_risk and (
        _is_body_preserving_migration_family(classification.families, task_text)
    ):
        return ModelDecision(
            model=DEFAULT_ESCALATION_MODEL,
            escalated=True,
            reason="body_preserving_migration",
        )
    if classification.high_ambiguity and classification.mutation_risk:
        return ModelDecision(
            model=DEFAULT_ESCALATION_MODEL,
            escalated=True,
            reason=(
                "high_ambiguity_private_mutation"
                if classification.private_data_risk
                else "high_ambiguity_mutation"
            ),
        )

    return ModelDecision(
        model=DEFAULT_MINI_MODEL,
        escalated=False,
        reason="default_mini",
    )


def _has_any(value: str, needles: tuple[str, ...]) -> bool:
    return any(needle in value for needle in needles)


def _tokens(value: str) -> tuple[str, ...]:
    return tuple(re.findall(r"[a-z0-9]+", value.lower()))


def _is_date_lookup(text: str, tokens: set[str]) -> bool:
    if _has_any(text, ("answer only yyyy-mm-dd", "respond with dd-mm-yyyy")):
        return True
    return "date" in tokens and bool(tokens & {"today", "tomorrow"})


def _is_inbox_family(tokens: set[str]) -> bool:
    if tokens & {"inbox", "inbound"}:
        return True
    queue_context = tokens & {"incoming", "pending", "item", "items", "message", "messages"}
    return "queue" in tokens and bool(queue_context)


def _is_mutation_intent(tokens: set[str]) -> bool:
    action_tokens = {
        "add",
        "archive",
        "care",
        "consume",
        "create",
        "deal",
        "delete",
        "discard",
        "handle",
        "migrate",
        "ocr",
        "process",
        "queue",
        "remove",
        "reply",
        "reschedule",
        "resolve",
        "review",
        "send",
        "triage",
        "update",
        "work",
        "write",
    }
    return bool(tokens & action_tokens)


def _is_body_preserving_migration_family(families: tuple[str, ...], task_text: str) -> bool:
    text = task_text.lower()
    if "nora" in families and _has_any(text, ("frontmatter", "migrate", "migration", "policy")):
        return True
    if "finance" in families and _has_any(text, ("frontmatter", "ocr", "migrate", "migration")):
        return True
    return False
