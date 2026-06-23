from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from run_harness import normalize_ref


@dataclass(frozen=True)
class EvidenceLedger:
    observed_refs: frozenset[str]
    mutated_refs: frozenset[str]

    @classmethod
    def from_jsonl(cls, path: Path) -> "EvidenceLedger":
        observed: set[str] = set()
        mutated: set[str] = set()
        if not path.exists():
            return cls(observed_refs=frozenset(), mutated_refs=frozenset())

        for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid evidence row {line_number}: {exc}") from exc
            for ref in row.get("observed_refs", []):
                normalized = normalize_ref(str(ref))
                if normalized:
                    observed.add(normalized)
            for ref in row.get("mutated_refs", []):
                normalized = normalize_ref(str(ref))
                if normalized:
                    observed.add(normalized)
                    mutated.add(normalized)
        return cls(observed_refs=frozenset(observed), mutated_refs=frozenset(mutated))

    def assemble_refs(
        self,
        candidate_refs: Iterable[str],
        *,
        required_refs: Iterable[str] = (),
    ) -> list[str]:
        refs: list[str] = []
        seen: set[str] = set()
        for ref in list(candidate_refs) + list(required_refs):
            normalized = normalize_ref(str(ref))
            if not normalized or normalized in seen:
                continue
            if normalized not in self.observed_refs:
                raise ValueError(f"unobserved grounding_ref: {normalized}")
            refs.append(normalized)
            seen.add(normalized)
        return refs
