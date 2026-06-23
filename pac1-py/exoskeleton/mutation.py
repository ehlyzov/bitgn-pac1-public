from __future__ import annotations


def validate_body_preserving_frontmatter(path: str, original: str, candidate: str) -> None:
    if not _requires_body_preservation(path):
        return
    if not candidate.startswith("---\n"):
        return

    original_body = markdown_body_without_frontmatter(original)
    candidate_body = markdown_body_without_frontmatter(candidate)
    if original_body is None or candidate_body is None:
        return
    if original_body.rstrip("\n") != candidate_body.rstrip("\n"):
        raise ValueError(f"body differs for {path}")


def markdown_body_without_frontmatter(content: str) -> str | None:
    if not content.startswith("---\n"):
        return content
    end = content.find("\n---\n", 4)
    if end == -1:
        return None
    return content[end + len("\n---\n") :]


def _requires_body_preservation(path: str) -> bool:
    normalized = path if path.startswith("/") else f"/{path}"
    return normalized.startswith(("/30_knowledge/", "/50_finance/", "/99_system/"))
