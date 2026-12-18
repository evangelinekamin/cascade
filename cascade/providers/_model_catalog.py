"""Read model metadata from a provider's existing API route."""

from typing import Any


def fetch_model_rows(client, url: str, headers: dict, *, params: dict | None = None) -> dict:
    response = client.get(url, headers=headers, params=params, timeout=4.0, follow_redirects=False)
    response.raise_for_status()
    payload: Any = response.json()
    if not isinstance(payload, dict):
        raise TypeError("Expected a model catalog object")
    return payload


def model_pairs(rows, *, id_key: str = "id", label_key: str = "name") -> list[tuple[str, str]]:
    """Keep valid model IDs and their labels in the order given by the source."""
    if not isinstance(rows, (list, dict)):
        return []
    if isinstance(rows, dict):
        rows = [{id_key: model, label_key: label} for model, label in rows.items()]
    pairs = []
    for row in rows:
        if isinstance(row, str):
            row = {id_key: row}
        if not isinstance(row, dict):
            continue
        model = row.get(id_key)
        label = row.get(label_key)
        if isinstance(model, str) and model and not any(ch.isspace() for ch in model):
            pairs.append((model, label if isinstance(label, str) else model))
    return pairs
