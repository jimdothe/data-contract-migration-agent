"""Export only public, reproducible fields from the synthetic rules investigations."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from dcma.agent import run_agent
from dcma.contracts import ChangeRequest
from dcma.demo import MODELS, build_project
from dcma.investigation import Investigation
from dcma.workspace import ROOT, Workspace


def examples():
    with TemporaryDirectory() as directory:
        project = build_project(Path(directory) / "fixture")
        for key in ("rename", "widen", "nullable", "constraint"):
            path = ROOT / "examples" / "changes" / f"{key}.json"
            change = ChangeRequest.model_validate_json(path.read_text())
            result = run_agent(Investigation(Workspace(project), change), "rules")
            review = result["review"]
            yield {
                "change": change.model_dump(exclude_none=True),
                "verdict": review["verdict"],
                "source": review["source_constraint_status"],
                "checks": review["required_checks"],
                "findings": result["assessment"]["findings"],
            }


if __name__ == "__main__":
    data = {"models": MODELS, "scenarios": list(examples())}
    (ROOT / "demo" / "cases.json").write_text(json.dumps(data, indent=2) + "\n")
