"""Exercise the local Compose service with the public rename example."""

import json
import time
from pathlib import Path
from urllib.request import Request, urlopen


def api(path, body=None):
    request = Request(
        "http://127.0.0.1:8863/api/" + path,
        data=json.dumps(body).encode() if body else None,
        headers={"X-DCMA-Client": "1", "Content-Type": "application/json"},
    )
    with urlopen(request, timeout=5) as response:
        return json.load(response)


def main():
    proposal = json.loads(Path("examples/changes/rename.json").read_text())
    job = api("investigations", {"request": proposal})
    for _ in range(100):
        job = api("investigations/" + job["id"])
        if job["status"] not in ("queued", "running"):
            break
        time.sleep(0.1)
    if job["status"] != "completed":
        raise RuntimeError("Demo investigation did not complete")
    review = job["result"]["review"]
    counts = review["classification_counts"]
    if (review["verdict"], counts["confirmed_breaking"], counts["compatible"]) != ("block", 2, 1):
        raise RuntimeError("Unexpected rename review")
    print("Rename blocked, 2 breaking models, 1 compatible model.")


if __name__ == "__main__":
    main()
