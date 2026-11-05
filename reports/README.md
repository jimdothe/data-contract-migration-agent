# Measurement index

## November 4 review followups

- [Changes, verification and remaining boundaries](migration-review-followups.md)
- [Fresh unchanged 320-case catalog measurement](migration-review-rules320.json)
- [Five unknown-reference disagreements, without relabeling](migration-review-unknown-audit.json)
- [Separate pinned public-project smoke check](migration-review-external.json)

The corrected runtime retains the same catalog score and records its own source
identity. The new public-project check is an inspected tutorial fixture, not
blind customer evaluation. Earlier measurements below remain preserved.

## Current migration checkpoint

- [Human-readable measurement and limitations](migration-refocus.md)
- [320-case metrics and frozen provenance](migration-verified-widening-final.json)
- [Verification and packaging audit](migration-refocus-verification.json)
- [Exact measured source snapshot](source-snapshots/migration-risk-d6ee5942c87f-portable-source.tar.gz)

These describe the measured deterministic application on a tuned, project-authored
catalog. They are not independent LLM accuracy, official Spider results or blind
customer validation. Source and policy fingerprints identify the measured
checkpoint, not every subsequent packaging/documentation commit.
Statements about local or uncommitted status inside the frozen records describe
their measurement-time state, not the current GitHub publication status.

## Historical and evaluator artifacts

`catalog-oracle.json` holds evaluator-derived outcomes, not agent observations.
`catalog-preparation.json` and the historical build lock preserve fixture identity.
Intermediate migration reports remain for the audit trail; inspect integrity
flags and the current checkpoint report before quoting a result. A failed or
invalid-provenance attempt is not a release measurement.

The BIRD-prefixed reports and older source archives concern the separate
text-to-SQL experiments. Their results do not establish migration-risk accuracy.
Original measurement records may contain historical workstation paths. Those
paths are provenance, not portable configuration or customer credentials; they
are retained rather than silently rewriting frozen results.

Full raw local runs live under ignored `.runs/`, and original database downloads
live under ignored `.data/`; neither is bundled with this public source repo.
The source archives contain code/configuration only, not datasets or model weights.
