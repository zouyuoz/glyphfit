"""Serialize flat OCR metrics with numeric, scientific-notation losses."""
import json


def metrics_json(row, *, pretty=False):
    fields = []
    for key, value in row.items():
        if key in ("loss", "ce", "kd") and value is not None:
            token = f"{value:.4e}"
        else:
            token = json.dumps(value)
        fields.append(f"{json.dumps(key)}: {token}")
    if pretty:
        return "{\n  " + ",\n  ".join(fields) + "\n}"
    return "{" + ", ".join(fields) + "}"
