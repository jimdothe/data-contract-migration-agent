"""Regenerate public JSON Schema files after changing the Pydantic contracts."""

import json

from dcma.contracts import Assessment, ChangeRequest
from dcma.workspace import ROOT

for model, filename in (
    (ChangeRequest, "change-request.schema.json"),
    (Assessment, "assessment.schema.json"),
):
    (ROOT / "schemas" / filename).write_text(json.dumps(model.model_json_schema(), indent=2) + "\n")
