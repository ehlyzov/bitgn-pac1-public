from __future__ import annotations

import json
import re


def finance_record_fields(content: str) -> dict[str, str]:
    return _finance_table_fields(content)


def finance_line_items(content: str) -> list[dict[str, str]]:
    return _finance_line_items(content)


def finance_line_item_count(content: str) -> int:
    return len(finance_line_items(content))


def finance_line_item_total(content: str, item_query: str) -> float | None:
    query = _normalize_match_text(item_query)
    total = 0.0
    matched = False
    for item in finance_line_items(content):
        item_name = _normalize_match_text(item["item"])
        if query and (query in item_name or item_name in query):
            amount = _parse_number(item["line_eur"])
            if amount is None:
                return None
            total += amount
            matched = True
    return total if matched else None


def finance_record_has_frontmatter(content: str) -> bool:
    parsed = _split_frontmatter(content)
    if parsed is None:
        return False
    frontmatter, _body = parsed
    return any(re.match(r"^\s*record_type:\s*(bill|invoice)\s*$", line) for line in frontmatter)


def render_finance_record_frontmatter(content: str) -> str | None:
    if finance_record_has_frontmatter(content):
        return None

    fields = _finance_table_fields(content)
    record_type = fields.get("record_type", "").lower()
    if record_type not in {"bill", "invoice"}:
        return None

    lines = _finance_line_items(content)
    if not lines:
        return None

    if record_type == "bill":
        id_key = "bill_id"
        date_key = "purchased_on"
    else:
        id_key = "invoice_number"
        date_key = "issued_on"

    required = (id_key, "alias", date_key, "total_eur", "counterparty", "project")
    if any(not fields.get(key) for key in required):
        return None

    frontmatter = [
        "record_type: " + _yaml_scalar(record_type),
        f"{id_key}: " + _yaml_scalar(fields[id_key]),
        "alias: " + _yaml_scalar(fields["alias"]),
        f"{date_key}: " + _yaml_scalar(fields[date_key]),
        "total_eur: " + _yaml_scalar(fields["total_eur"]),
        "counterparty: " + _yaml_scalar(fields["counterparty"]),
        "project: " + _yaml_scalar(fields["project"]),
    ]
    if fields.get("related_entity"):
        frontmatter.append("related_entity: " + _yaml_scalar(fields["related_entity"]))

    frontmatter.append("lines:")
    for item in lines:
        frontmatter.append("  - item: " + _yaml_scalar(item["item"]))
        frontmatter.append("    quantity: " + _yaml_scalar(item["quantity"]))
        frontmatter.append("    unit_eur: " + _yaml_scalar(item["unit_eur"]))
        frontmatter.append("    line_eur: " + _yaml_scalar(item["line_eur"]))

    return "---\n" + "\n".join(frontmatter) + "\n---\n" + content


def _finance_table_fields(content: str) -> dict[str, str]:
    fields: dict[str, str] = {}
    for cells in _pipe_rows(content):
        if len(cells) < 2:
            continue
        key = _normalize_key(cells[0])
        if key in {
            "record_type",
            "bill_id",
            "invoice_number",
            "alias",
            "purchased_on",
            "issued_on",
            "total_eur",
            "counterparty",
            "project",
            "related_entity",
        }:
            fields[key] = cells[1].strip()
        elif key == "total":
            fields.setdefault("total_eur", cells[1].strip())
        elif key in {"vendor", "merchant", "supplier"}:
            fields.setdefault("counterparty", cells[1].strip())
    return fields


def _finance_line_items(content: str) -> list[dict[str, str]]:
    rows = _pipe_rows(content)
    items: list[dict[str, str]] = []
    header: list[str] | None = None
    for cells in rows:
        normalized = [_normalize_key(cell) for cell in cells]
        if "item" in normalized and ("line_eur" in normalized or "amount" in normalized):
            header = normalized
            continue
        if header is None or len(cells) < len(header):
            continue
        row = {key: cells[index].strip() for index, key in enumerate(header) if key}
        item_name = row.get("item", "").strip()
        if not item_name or item_name.lower() == "total":
            continue
        line_value = row.get("line_eur") or row.get("amount")
        if not line_value:
            continue
        items.append(
            {
                "item": item_name,
                "quantity": row.get("qty") or row.get("quantity") or "1",
                "unit_eur": row.get("unit_eur") or row.get("unit") or line_value,
                "line_eur": line_value,
            }
        )
    return items


def _pipe_rows(content: str) -> list[list[str]]:
    rows: list[list[str]] = []
    for raw_line in content.splitlines():
        line = raw_line.strip()
        if not line.startswith("|") or "|" not in line[1:]:
            continue
        cells = [cell.strip().strip("`") for cell in line.strip("|").split("|")]
        if not cells or all(not cell for cell in cells):
            continue
        if all(re.fullmatch(r"[:+\-= ]+", cell) for cell in cells):
            continue
        rows.append(cells)
    return rows


def _split_frontmatter(content: str) -> tuple[list[str], str] | None:
    if not content.startswith("---\n"):
        return None
    end = content.find("\n---\n", 4)
    if end == -1:
        return None
    return content[4:end].splitlines(), content[end + len("\n---\n") :]


def _normalize_key(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.strip().lower()).strip("_")


def _yaml_scalar(value: str) -> str:
    value = str(value).strip()
    if value == "":
        return '""'
    if re.fullmatch(r"[A-Za-z0-9_. /\-'()]+", value):
        return value
    return json.dumps(value, ensure_ascii=False)


def _normalize_match_text(value: str) -> str:
    return " ".join(re.findall(r"[\w.]+", value.lower(), flags=re.UNICODE))


def _parse_number(value: str) -> float | None:
    cleaned = value.strip().replace(",", ".")
    match = re.search(r"-?\d+(?:\.\d+)?", cleaned)
    if not match:
        return None
    return float(match.group(0))
