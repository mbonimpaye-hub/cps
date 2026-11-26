from pathlib import Path
from datetime import date, datetime, time
import json
from openpyxl import load_workbook

ROOT = Path.home() / "AdaptationGovernance"
SOURCE = ROOT / "data/raw/wadi/attack_description.xlsx"
OUT = ROOT / "outputs/audit"
OUT.mkdir(parents=True, exist_ok=True)

def serialize(value):
    if isinstance(value, (datetime, date, time)):
        return value.isoformat()
    return value

workbook = load_workbook(
    SOURCE, read_only=True, data_only=True
)
records = []

try:
    for sheet in workbook:
        for row_number, row in enumerate(
            sheet.iter_rows(values_only=True), start=1
        ):
            if not any(value is not None for value in row):
                continue

            records.append({
                "sheet": sheet.title,
                "excel_row": row_number,
                "cells": [serialize(value) for value in row],
            })
finally:
    workbook.close()

destination = OUT / "wadi_annotations_original.json"
destination.write_text(
    json.dumps(records, indent=2, ensure_ascii=False) + "\n",
    encoding="utf-8",
)

for record in records:
    if record["excel_row"] >= 6:
        print(
            f"Excel row {record['excel_row']}: "
            f"{record['cells'][:5]}"
        )

print(f"\nSaved original annotation inventory: {destination}")
print("No corrections made and no attack labels generated.")
