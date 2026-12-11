"""Iceberg schema-evolution rules and Hive Metastore migration readiness."""

from __future__ import annotations

import json
import subprocess
import sys
import time

import pytest

from dcma.acquire import ROOT
from dcma.contracts import ChangeRequest
from dcma.iceberg import (
    HiveTable,
    allowed_promotion,
    assess_hive_export,
    assess_hive_table,
    check_schema_evolution,
    combined_verdict,
    engine_to_iceberg,
    hive_to_iceberg_type,
    parse_table_metadata,
)


def metadata(version=2, fields=None, identifier=(), partition=(), sort=()):
    fields = fields or [
        {"id": 1, "name": "subscription_id", "required": True, "type": "int"},
        {"id": 2, "name": "customer_id", "required": False, "type": "int"},
        {"id": 3, "name": "amount", "required": False, "type": "decimal(9,2)"},
        {"id": 4, "name": "ratio", "required": False, "type": "float"},
        {"id": 5, "name": "plan", "required": False, "type": "string"},
        {"id": 6, "name": "tags", "required": False,
         "type": {"type": "list", "element-id": 7, "element": "string", "element-required": False}},
    ]  # fmt: skip
    return {
        "format-version": version,
        "table-uuid": "9c12d441-03fe-4693-9a96-a0705ddf69c1",
        "location": "s3://warehouse/main/subscription_periods",
        "current-schema-id": 1,
        "schemas": [
            {"schema-id": 0, "type": "struct", "fields": []},
            {"schema-id": 1, "type": "struct", "fields": fields,
             "identifier-field-ids": list(identifier)},
        ],
        "default-spec-id": 0,
        "partition-specs": [
            {"spec-id": 0, "fields": [
                {"source-id": s, "field-id": 1000 + i, "name": f"p{i}", "transform": "identity"}
                for i, s in enumerate(partition)
            ]}
        ],
        "default-sort-order-id": 1 if sort else 0,
        "sort-orders": [
            {"order-id": 0, "fields": []},
            {"order-id": 1, "fields": [
                {"source-id": s, "transform": "identity", "direction": "asc",
                 "null-order": "nulls-first"} for s in sort
            ]},
        ],
    }  # fmt: skip


def request(kind, column="customer_id", **change):
    return ChangeRequest(
        request_id="r1",
        project_id="mrr001",
        table="subscription_periods",
        column=column,
        kind=kind,
        **change,
    )


def check(kind, column="customer_id", table=None, **change):
    return check_schema_evolution(
        request(kind, column, **change), table or parse_table_metadata(metadata())
    )


# --- metadata parsing --------------------------------------------------------


def test_parses_current_schema_partition_and_sort_sources():
    table = parse_table_metadata(metadata(identifier=[1], partition=[2], sort=[5]))
    assert table.format_version == 2
    assert [f.name for f in table.fields][:2] == ["subscription_id", "customer_id"]
    assert table.field("tags").type == "list"
    assert table.identifier_field_ids == [1]
    assert table.partition_source_ids == [2]
    assert table.sort_source_ids == [5]


def test_rejects_metadata_without_current_schema():
    raw = metadata()
    raw["current-schema-id"] = 9
    with pytest.raises(ValueError, match="current-schema-id"):
        parse_table_metadata(raw)


def test_missing_column_is_an_error_not_a_verdict():
    with pytest.raises(ValueError, match="not a top-level field"):
        check("rename", column="missing", new_name="other")


# --- type rules --------------------------------------------------------------


@pytest.mark.parametrize(
    ("current", "proposed", "allowed"),
    [
        ("int", "long", True),
        ("float", "double", True),
        ("decimal(9,2)", "decimal(18,2)", True),
        ("decimal(9,2)", "decimal(18,3)", False),
        ("decimal(9,2)", "decimal(9,2)", False),
        ("decimal(9,2)", "decimal(39,2)", False),
        ("long", "int", False),
        ("int", "string", False),
        ("date", "timestamp", False),
    ],
)
def test_allowed_promotions_follow_v2_spec(current, proposed, allowed):
    assert allowed_promotion(current, proposed) is allowed


@pytest.mark.parametrize(
    ("engine", "dialect", "expected"),
    [
        ("BIGINT", "duckdb", "long"),
        ("INTEGER", "postgres", "int"),
        ("DOUBLE", "duckdb", "double"),
        ("FLOAT", "postgres", "double"),
        ("TIMESTAMP", "duckdb", "timestamp"),
        ("TIMESTAMPTZ", "duckdb", "timestamptz"),
        ("TEXT", "postgres", "string"),
        ("DECIMAL(18,2)", "duckdb", "decimal(18,2)"),
        ("SMALLINT", "duckdb", None),
        ("VARCHAR(10)", "postgres", None),
    ],
)
def test_engine_types_map_to_iceberg_only_when_exact(engine, dialect, expected):
    assert engine_to_iceberg(engine, dialect)[0] == expected


# --- schema-evolution gate ---------------------------------------------------


def test_rename_is_metadata_only_because_columns_are_tracked_by_id():
    result = check("rename", new_name="subscriber_customer_id")
    assert result["table_change"] == "metadata_only"
    assert result["data_files_rewritten"] is False
    assert result["gate"] == "within_scope_compatible"


def test_rename_onto_existing_field_is_rejected():
    assert check("rename", new_name="plan")["gate"] == "block"


def test_int_to_bigint_is_an_allowed_promotion():
    result = check("type", new_type="BIGINT")
    assert (result["table_change"], result["proposed_type"]) == ("metadata_only", "long")


def test_decimal_precision_widening_is_allowed_and_scale_change_is_not():
    assert check("type", "amount", new_type="DECIMAL(18,2)")["table_change"] == "metadata_only"
    assert check("type", "amount", new_type="DECIMAL(18,4)")["table_change"] == "rejected"


def test_int_to_string_is_rejected_and_needs_rewrite():
    result = check("type", new_type="VARCHAR")
    assert result["table_change"] == "rejected"
    assert result["data_files_rewritten"] is None
    assert "data rewrite" in result["reason"]


def test_same_iceberg_type_is_no_op():
    assert check("type", new_type="INTEGER")["table_change"] == "no_op"


def test_types_without_iceberg_equivalent_are_unknown():
    assert check("type", new_type="SMALLINT")["table_change"] == "unknown"
    assert check("type", "tags", new_type="VARCHAR")["table_change"] == "unknown"


def test_promotion_on_partition_source_needs_review():
    table = parse_table_metadata(metadata(partition=[2]))
    assert check("type", new_type="BIGINT", table=table)["gate"] == "review_required"


def test_v3_tables_do_not_get_confident_rejections():
    table = parse_table_metadata(metadata(version=3))
    assert check("type", new_type="VARCHAR", table=table)["table_change"] == "unknown"
    assert check("type", new_type="BIGINT", table=table)["table_change"] == "metadata_only"


def test_nullability_rules():
    assert check("nullability", nullable=True)["table_change"] == "no_op"
    assert check("nullability", "subscription_id", nullable=True)["table_change"] == (
        "metadata_only"
    )
    assert check("nullability", nullable=False)["table_change"] == "rejected"
    table = parse_table_metadata(metadata(identifier=[1]))
    identifier = check("nullability", "subscription_id", table=table, nullable=True)
    assert identifier["table_change"] == "rejected"
    assert "Identifier" in identifier["reason"]


def test_catalog_type_mismatch_fails_closed():
    result = check_schema_evolution(
        request("type", new_type="BIGINT"),
        parse_table_metadata(metadata()),
        source_type="VARCHAR",
    )
    assert result["table_change"] == "unknown"
    assert "refresh dbt artifacts" in result["reason"]


@pytest.mark.parametrize(
    ("review", "gate", "expected"),
    [
        ("within_scope_compatible", "within_scope_compatible", "within_scope_compatible"),
        ("within_scope_compatible", "block", "block"),
        ("review_required", "within_scope_compatible", "review_required"),
        ("block", "review_required", "block"),
    ],
)
def test_combined_verdict_is_the_stricter_one(review, gate, expected):
    assert combined_verdict(review, gate) == expected


# --- Hive Metastore readiness ------------------------------------------------


@pytest.mark.parametrize(
    ("hive", "iceberg", "conversion"),
    [
        ("INT", "int", "same"),
        ("bigint", "long", "same"),
        ("tinyint", "int", "promoted"),
        ("smallint", "int", "promoted"),
        ("varchar(64)", "string", "promoted"),
        ("char(2)", "string", "promoted"),
        ("decimal", "decimal(10,0)", "same"),
        ("decimal(12, 2)", "decimal(12,2)", "same"),
        ("timestamp with local time zone", "timestamptz", "same"),
        ("array<struct<a:int,b:map<string,smallint>>>", "list", "promoted"),
        ("map<string,array<bigint>>", "map", "same"),
        ("uniontype<int,string>", None, "unsupported"),
        ("struct<a:int,u:uniontype<int,string>>", None, "unsupported"),
        ("interval_day_time", None, "unsupported"),
    ],
)
def test_hive_types_map_to_iceberg(hive, iceberg, conversion):
    mapped, kind, _note = hive_to_iceberg_type(hive)
    assert (mapped, kind) == (iceberg, conversion)


PARQUET = "org.apache.hadoop.hive.ql.io.parquet.MapredParquetInputFormat"
TEXT = "org.apache.hadoop.mapred.TextInputFormat"


def hive_table(name="orders", cols=(("id", "bigint"),), input_format=PARQUET, **extra):
    return {
        "dbName": "sales",
        "tableName": name,
        "tableType": extra.pop("tableType", "EXTERNAL_TABLE"),
        "owner": "etl",  # unrelated export fields are ignored
        "parameters": extra.pop("parameters", {}),
        "partitionKeys": [{"name": n, "type": t} for n, t in extra.pop("partitions", [])],
        "sd": {
            "cols": [{"name": n, "type": t, "comment": None} for n, t in cols],
            "inputFormat": input_format,
            "serdeInfo": {"serializationLib": extra.pop("serde", None)},
            "numBuckets": extra.pop("numBuckets", -1),
            "bucketCols": extra.pop("bucketCols", []),
            "location": "s3://lake/sales/orders",
        },
    }


def assess(**kwargs):
    return assess_hive_table(HiveTable.model_validate(hive_table(**kwargs)))


def test_parquet_table_is_ready_in_place():
    result = assess(partitions=[("dt", "string")])
    assert (result["status"], result["migration_path"]) == ("ready", "in_place")
    assert result["columns"][-1]["partition_key"] is True
    assert [i["code"] for i in result["issues"]] == ["PARTITION_KEYS"]


def test_promoted_columns_are_reported():
    result = assess(cols=[("id", "bigint"), ("qty", "smallint"), ("sku", "varchar(20)")])
    assert result["status"] == "ready_with_type_changes"
    assert [c["column"] for c in result["implied_type_changes"]] == ["qty", "sku"]


def test_text_and_csv_tables_need_rewrite():
    assert assess(input_format=TEXT)["status"] == "rewrite_required"
    csv = assess(input_format=TEXT, serde="org.apache.hadoop.hive.serde2.OpenCSVSerde")
    assert csv["storage_format"] == "csv"
    assert csv["migration_path"] == "rewrite"


def test_acid_table_needs_rewrite_even_as_orc():
    result = assess(
        input_format="org.apache.hadoop.hive.ql.io.orc.OrcInputFormat",
        parameters={"transactional": "true"},
    )
    assert result["storage_format"] == "orc"
    assert result["status"] == "rewrite_required"
    assert "HIVE_ACID" in {i["code"] for i in result["issues"]}


def test_unsupported_column_blocks():
    result = assess(cols=[("id", "bigint"), ("u", "uniontype<int,string>")])
    assert (result["status"], result["migration_path"]) == ("blocked", "none")


def test_unknown_format_is_not_called_ready():
    assert assess(input_format="com.example.CustomInputFormat")["status"] == "unknown"


def test_bucketed_table_is_flagged_for_review():
    result = assess(numBuckets=8, bucketCols=["id"])
    assert result["status"] == "ready"
    assert "HIVE_BUCKETING" in {i["code"] for i in result["issues"]}


def test_views_and_existing_iceberg_tables_are_skipped():
    assert assess(tableType="VIRTUAL_VIEW", input_format=None)["status"] == "not_applicable"
    already = assess(parameters={"table_type": "ICEBERG"})
    assert already["status"] == "already_iceberg"


def test_downstream_requests_are_valid_type_change_requests():
    table = HiveTable.model_validate(
        hive_table(cols=[("qty", "tinyint"), ("sku", "char(3)"), ("tags", "array<smallint>")])
    )
    result = assess_hive_table(table, project_id="sales_dbt", dialect="spark")
    requests = [ChangeRequest.model_validate(r) for r in result["downstream_requests"]]
    assert [(r.column, r.new_type) for r in requests] == [("qty", "INT"), ("sku", "STRING")]
    assert all(r.schema_name == "sales" and r.table == "orders" for r in requests)


def test_export_summary_counts_statuses():
    raw = {
        "tables": [
            hive_table("a"),
            hive_table("b", input_format=TEXT),
            hive_table("c", cols=[("x", "smallint")]),
        ]
    }
    report = assess_hive_export(raw)
    assert report["status_counts"] == {
        "ready": 1,
        "ready_with_type_changes": 1,
        "rewrite_required": 1,
    }


def test_export_rejects_duplicates_and_empty_exports():
    with pytest.raises(ValueError, match="more than once"):
        assess_hive_export({"tables": [hive_table(), hive_table()]})
    with pytest.raises(ValueError, match="no tables"):
        assess_hive_export({"tables": []})


def test_readiness_cli_writes_report(tmp_path):
    export = tmp_path / "hms.json"
    export.write_text(json.dumps({"tables": [hive_table(cols=[("qty", "smallint")])]}))
    output = tmp_path / "report.json"
    subprocess.run(
        [sys.executable, "-m", "dcma.cli", "iceberg-readiness", "--hms-export", str(export),
         "--project-id", "sales_dbt", "--output", str(output)],
        check=True,
    )  # fmt: skip
    report = json.loads(output.read_text())
    assert report["tables"][0]["downstream_requests"][0]["new_type"] == "INT"


# --- PyIceberg catalog and the dbt review together ---------------------------


def test_reads_live_metadata_through_pyiceberg(tmp_path, monkeypatch):
    pytest.importorskip("pyiceberg")
    pytest.importorskip("pyarrow")
    from pyiceberg.catalog.sql import SqlCatalog
    from pyiceberg.partitioning import PartitionField, PartitionSpec
    from pyiceberg.schema import Schema
    from pyiceberg.transforms import IdentityTransform
    from pyiceberg.types import IntegerType, NestedField, StringType

    from dcma import iceberg

    warehouse = tmp_path / "warehouse"
    warehouse.mkdir()
    properties = {"uri": f"sqlite:///{tmp_path / 'catalog.db'}", "warehouse": f"file://{warehouse}"}
    catalog = SqlCatalog("local", **properties)
    catalog.create_namespace("main")
    schema = Schema(
        NestedField(1, "subscription_id", IntegerType(), required=True),
        NestedField(2, "customer_id", IntegerType(), required=False),
        NestedField(3, "plan", StringType(), required=False),
        identifier_field_ids=[1],
    )
    spec = PartitionSpec(PartitionField(3, 1000, IdentityTransform(), "plan"))
    catalog.create_table("main.subscription_periods", schema, partition_spec=spec)
    monkeypatch.setattr(
        "pyiceberg.catalog.load_catalog", lambda name: SqlCatalog(name, **properties)
    )

    table = iceberg.load_catalog_table("local", "main.subscription_periods")
    assert table.format_version == 2
    assert table.identifier_field_ids == [1]
    assert table.partition_source_ids == [3]
    assert check("type", new_type="BIGINT", table=table)["table_change"] == "metadata_only"
    assert check("type", "plan", table=table, new_type="BIGINT")["table_change"] == "rejected"


def test_combines_with_dbt_review_on_mrr_fixture(tmp_path):
    if not (ROOT / ".data/baselines/mrr001/provenance.json").exists():
        pytest.skip("Run python -m dcma.acquire and python -m dcma.prepare first")
    from dcma.agent import run_agent
    from dcma.cli import attach_iceberg_check
    from dcma.investigation import Investigation
    from dcma.workspace import Project, Workspace

    fields = [
        {"id": 1, "name": "subscription_id", "required": True, "type": "int"},
        {"id": 2, "name": "customer_id", "required": False, "type": "int"},
        {"id": 3, "name": "start_date", "required": False, "type": "date"},
        {"id": 4, "name": "end_date", "required": False, "type": "date"},
        {"id": 5, "name": "monthly_amount", "required": False, "type": "int"},
    ]
    table = parse_table_metadata(metadata(fields=fields))
    results = {}
    for kind, change in (("rename", {"new_name": "subscriber_customer_id"}),
                         ("type", {"new_type": "VARCHAR"})):  # fmt: skip
        change_request = request(kind, **change)
        workspace = Workspace(Project.benchmark("mrr001"), deadline=time.monotonic() + 120)
        result = run_agent(Investigation(workspace, change_request), "rules")
        attach_iceberg_check(result, workspace, change_request, table)
        results[kind] = result

    rename = results["rename"]
    assert rename["table_format_check"]["table_change"] == "metadata_only"
    # Iceberg accepts the rename, but downstream SQL that uses the old name still breaks.
    assert rename["review"]["verdict"] == "block"
    assert rename["combined_verdict"] == "block"
    retype = results["type"]
    assert retype["table_format_check"]["table_change"] == "rejected"
    assert retype["combined_verdict"] == "block"
