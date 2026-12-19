"""A disposable, synthetic subscription warehouse for local demos and CI."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb

from dcma.adapters import Database
from dcma.workspace import Project

MODELS = {
    "customer_revenue": """SELECT customer_id, SUM(amount) AS revenue
FROM main.subscriptions
GROUP BY customer_id""",
    "renewal_queue": """SELECT subscription_id, customer_id
FROM main.subscriptions
WHERE active""",
    "plan_totals": """SELECT plan, COUNT(*) AS subscriptions
FROM main.subscriptions
GROUP BY plan""",
}


def build_project(root: Path) -> Project:
    """Create real tables and minimal manifest/catalog fixtures in a fresh directory."""
    root = root.resolve()
    root.mkdir()
    (root / "models").mkdir()
    db = root / "demo.duckdb"
    source = "source.demo.subscriptions"
    manifest = {
        "nodes": {},
        "sources": {source: {"name": "subscriptions", "schema": "main", "database": "demo"}},
        "child_map": {source: []},
    }
    catalog = {"nodes": {}, "sources": {}}
    with duckdb.connect(str(db)) as con:
        con.execute("""CREATE TABLE subscriptions (
            customer_id INTEGER NOT NULL, subscription_id INTEGER NOT NULL,
            amount INTEGER NOT NULL, plan VARCHAR, active BOOLEAN, note VARCHAR
        )""")
        con.execute("""INSERT INTO subscriptions VALUES
            (10, 1, 25, 'Basic', true, NULL), (10, 2, 55, 'Plus', false, 'Trial'),
            (20, 3, 25, 'Basic', true, NULL)""")

        def describe(table):
            return {
                "metadata": {"name": table, "schema": "main", "database": "demo"},
                "columns": {
                    col: {"name": col, "type": dtype, "index": i}
                    for i, (col, dtype, *_) in enumerate(
                        con.execute(f"DESCRIBE {table}").fetchall(), 1
                    )
                },
            }

        catalog["sources"][source] = describe("subscriptions")
        for name, sql in MODELS.items():
            uid = f"model.demo.{name}"
            path = f"models/{name}.sql"
            (root / path).write_text(sql + "\n")
            con.execute(f"CREATE TABLE {name} AS {sql}")
            catalog["nodes"][uid] = describe(name)
            manifest["child_map"][source].append(uid)
            manifest["nodes"][uid] = {
                "unique_id": uid,
                "resource_type": "model",
                "name": name,
                "alias": name,
                "schema": "main",
                "database": "demo",
                "original_file_path": path,
                "raw_code": sql,
                "compiled_code": sql,
                "depends_on": {"nodes": [source]},
            }
    for name, data in (("manifest", manifest), ("catalog", catalog)):
        (root / f"{name}.json").write_text(json.dumps(data))
    return Project(
        "demo", root, root / "manifest.json", root / "catalog.json", Database("duckdb://" + str(db))
    )


def create_demo():
    """Keep the warehouse and job history private to this app instance."""
    from dcma.api import create_app

    directory = TemporaryDirectory(prefix="dcma-")
    root = Path(directory.name)
    project = build_project(root / "warehouse")
    app = create_app(projects={"demo": project}, store_path=root / "history.sqlite3")
    app.state.demo_directory = directory
    return app


def main():
    import uvicorn

    uvicorn.run(create_demo(), host="127.0.0.1", port=8863)


if __name__ == "__main__":
    main()
