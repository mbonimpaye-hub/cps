from pathlib import Path
import json
import pandas as pd

ROOT = Path.home() / "AdaptationGovernance"
SOURCE = ROOT / "outputs/audit/wadi_annotations_original.json"
OUT = ROOT / "configs/wadi/annotations"
OUT.mkdir(parents=True, exist_ok=True)

records = json.loads(SOURCE.read_text(encoding="utf-8"))
rows = {
    record["excel_row"]: record["cells"]
    for record in records
    if record["sheet"] == "Sheet1"
}

# Explicit interpretations, independent of detector results.
# event ID, source row, interpreted date, start, end, rationale
definitions = [
    ("E01", 6, "2017-10-09", "19:25:00", "19:50:16",
     "Spreadsheet and PDF agree."),
    ("E02", 7, "2017-10-10", "10:24:10", "10:34:00",
     "Spreadsheet and PDF agree."),
    ("E03", 8, "2017-10-10", "10:55:00", "11:24:00",
     "Separate action retained; PDF groups attacks 3-4."),
    ("E04", 9, "2017-10-10", "11:07:46", "11:12:15",
     "Separate timed action; original spreadsheet identifier is 2."),
    ("E05", 10, "2017-10-10", "11:30:40", "11:44:50",
     "PDF supports 2017 instead of 1947 and clarifies start time."),
    ("E06", 14, "2017-10-10", "13:39:30", "13:50:40",
     "Spreadsheet and PDF agree."),
    ("E07", 16, "2017-10-10", "14:48:17", "14:59:55",
     "First action of event E07."),
    ("E07", 17, "2017-10-10", "14:53:44", "15:00:32",
     "Second action of E07; preserves later spreadsheet end time."),
    ("E08", 18, "2017-10-10", "17:40:00", "17:49:40",
     "Spreadsheet and PDF agree."),
    ("E09", 19, "2017-10-11", "10:55:00", "10:56:27",
     "Unresolved: spreadsheet gives October 11; PDF gives October 10."),
    ("E10", 24, "2017-10-11", "11:17:54", "11:31:20",
     "Spreadsheet and PDF agree."),
    ("E11", 25, "2017-10-11", "11:36:31", "11:47:00",
     "PDF supports October 11 instead of spreadsheet July 11."),
    ("E12", 26, "2017-10-11", "11:59:00", "12:05:00",
     "PDF supports October 11 instead of spreadsheet July 11."),
    ("E13", 27, "2017-10-11", "12:07:30", "12:10:52",
     "PDF supports October 11 instead of spreadsheet July 11."),
    ("E14", 28, "2017-10-11", "12:16:00", "12:25:36",
     "PDF supports October 11 instead of spreadsheet July 11."),
    ("E15", 29, "2017-10-11", "15:26:30", "15:37:00",
     "PDF supports October 11 instead of spreadsheet July 11."),
]

actions = []
for event, row_number, day, start, end, rationale in definitions:
    original = rows[row_number]
    points = str(original[4] or "").strip()

    if row_number == 10:
        # Continuation rows belonging to the same valve action.
        points = "; ".join(
            str(rows[r][4]).strip() for r in (10, 11, 12)
        )

    actions.append({
        "event_id": event,
        "source_excel_row": row_number,
        "original_identifier": original[0],
        "original_date": original[1],
        "original_start": original[2],
        "original_end": original[3],
        "start_inclusive": f"{day} {start}",
        "end_inclusive": f"{day} {end}",
        "attack_points": points,
        "interpretation": rationale,
    })

actions = pd.DataFrame(actions)

recording_start = pd.Timestamp("2017-10-09 18:00:00")
recording_end = pd.Timestamp("2017-10-11 18:00:00")

for scenario in ("spreadsheet_date", "pdf_date"):
    table = actions.copy()

    if scenario == "pdf_date":
        mask = table["event_id"].eq("E09")
        for column in ("start_inclusive", "end_inclusive"):
            table.loc[mask, column] = table.loc[
                mask, column
            ].str.replace("2017-10-11", "2017-10-10", regex=False)

    starts = pd.to_datetime(table["start_inclusive"])
    ends = pd.to_datetime(table["end_inclusive"])

    assert starts.le(ends).all()
    assert starts.ge(recording_start).all()
    assert ends.le(recording_end).all()

    table.to_csv(OUT / f"actions_{scenario}.csv", index=False)

    # Event intervals are unions of their component actions.
    # E07's two intervals overlap, so min/max is appropriate here.
    events = (
        table.groupby("event_id", sort=True)
        .agg(
            start_inclusive=("start_inclusive", "min"),
            end_inclusive=("end_inclusive", "max"),
        )
        .reset_index()
    )
    events.to_csv(OUT / f"events_{scenario}.csv", index=False)

    print(f"\nSCENARIO: {scenario}")
    print(events.to_string(index=False))

policy = {
    "status": "provisional documentary reconciliation",
    "source_files": [
        "attack_description.xlsx",
        "table_WADI.pdf",
    ],
    "event_count": 15,
    "action_count": 16,
    "interval_convention": "inclusive start and inclusive end",
    "endpoint_sensitivity": (
        "Also evaluate end-exclusive intervals when reporting metrics."
    ),
    "attack_9_date": (
        "Unresolved; retain both scenarios and report sensitivity."
    ),
    "attack_7_end": (
        "Spreadsheet component actions extend to 15:00:32; "
        "PDF summary ends at 14:59:55. Retain this difference "
        "for annotation sensitivity analysis."
    ),
    "post_attack_effects": (
        "Not automatically labelled as attack; distinguish "
        "documented intervention intervals from recovery effects."
    ),
    "normal_outside_intervals": (
        "Outside documented intervals does not prove physical normality."
    ),
    "detector_results_used_to_choose_annotations": False,
}

(OUT / "annotation_policy.json").write_text(
    json.dumps(policy, indent=2) + "\n",
    encoding="utf-8",
)

print(f"\nSaved to: {OUT}")
print("Original annotations and process data remain unchanged.")
print("No sample-level labels generated yet.")
