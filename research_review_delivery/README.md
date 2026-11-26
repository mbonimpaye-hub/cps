# Research-design review and saved-evidence audit

Start with RESEARCH_DESIGN_REVIEW.md. It consolidates the results reported in
the conversation, states what remains unvalidated and provides a concrete
evaluation-contract table for discussion with the co-author/supervisor.

To check the corresponding records on your Mac, download
`cps_research_review_v1.zip` into Downloads and run:

```bash
python -m zipfile -e "$HOME/Downloads/cps_research_review_v1.zip" "$HOME/AdaptationGovernance"
python "$HOME/AdaptationGovernance/research_review_delivery/collect_research_audit.py"
```

The collector creates a timestamped directory and audit ZIP beneath
`~/AdaptationGovernance/outputs/research_records/`. It copies saved research
tables/plans/logs, checks expected table sizes and aggregates existing detector
alerts into four-hour blocks. It does not train or score models, read raw process
datasets, or evaluate reserved tests. Block aggregation uses your installed
pandas/parquet reader. Missing tables or aggregation errors are reported rather
than hidden. Earlier saved files are unchanged; this is not a complete backup.

Paste the audit output, or attach its generated audit ZIP, for a source-artifact
review. No raw dataset upload is required. The scientific design review can
proceed independently of arranging a meeting; no email or external message is
sent by this package.
