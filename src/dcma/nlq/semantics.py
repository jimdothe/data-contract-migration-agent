"""Conservative request-to-SQL checks, not an answer-correctness oracle.

``check_semantics(request, sql, schemas, plan=None)`` is pure and performs no
database, filesystem, network, or model calls. ``schemas`` contains inspected
runtime table records keyed by actual table name, with a ``columns`` list. Only
column names and explicit nullability are used. The optional model-authored plan
is validated but is never an independent source of business requirements.

The JSON-safe result contains ``checks``, ``issues``, exact request/evidence
spans, and up to four ``literal_probes`` for parameterized exact-value lookups.
Issue severities are ``contradiction`` or ``needs_review``. ``status='unknown'``
means parsing, supported scope, or resource bounds prevented checking, not that
the query is acceptable. A ``no_detected_contradiction`` result is deliberately
not a clean bill of semantic health: ``semantic_correctness_verified`` is always
False. Neither this checker nor its output authorizes SQL execution.

Rules intentionally cover a small, explicit subset of English requirements.
They do not infer benchmark labels, consume reference SQL, or manufacture tests.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import TYPE_CHECKING

from pydantic import ValidationError

from dcma.nlq.contracts import QueryRequest

if TYPE_CHECKING:
    from dcma.nlq.agent import SQLPlan

# Match the existing workflow's SQL character limit and SQLite tool byte limit.
_MAX_SQL_CHARS = 30_000
_MAX_SQL_BYTES = 100_000
_MAX_TOKENS = 8192
_MAX_DEPTH = 64
_MAX_NODES = 4096
_MAX_TABLES = 128
_MAX_COLUMNS = 4096
_MAX_PROBES = 4
_MAX_ISSUES = 24
_MAX_SPANS = 32
_MAX_FRAGMENT = 400
_NUMBER_WORDS = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
}
_NUMBER = r"(?:[1-9][0-9]?|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)"
_FLOOR = re.compile(
    r"\bfloor\s*\(|\bround(?:ed|ing)?\s+down\b|"
    r"\bround(?:ed|ing)?\b[^.!?;\n]{0,48}\bdown\s+to\s+(?:the\s+)?"
    r"(?:nearest\s+)?(?:integer|whole\s+number)\b",
    re.IGNORECASE,
)
_NEAREST = re.compile(
    r"\bround(?:ed|ing)?\s+(?:to\s+)?(?:the\s+)?nearest\s+(?:integer|whole\s+number)\b",
    re.IGNORECASE,
)
_TIES = re.compile(
    r"\b(?:including(?:\s+all)?|include(?:\s+all)?|with)\s+ties\b|"
    r"\ball\b[^.!?;\n]{0,64}\btied\s+for\s+(?:the\s+)?"
    r"(?:highest|lowest|maximum|minimum|top|first)\b|"
    r"\b(?:all|every)\s+(?:(?:the|of|those|rows?|items?|entities|people|players|teams|records|ones)\s+){0,3}tied\b|"
    r"\bif\b[^.!?;\n]{0,80}\b(?:tie|ties|tied)\b"
    r"[^.!?;\n]{0,80}\b(?:list|return|include|show)\s+(?:them\s+)?all\b",
    re.IGNORECASE,
)
_ARITY = re.compile(
    rf"\b(?:return|select|output|show|list|provide)\s+(?:exactly|only)\s+"
    rf"(?P<count>{_NUMBER})\s+(?:columns?|fields?|outputs?)\b",
    re.IGNORECASE,
)
_GRAIN = re.compile(r"\bone\s+row\s+(?:per|for\s+each)\s+", re.IGNORECASE)
_ORDINAL = re.compile(
    r"\b(?P<ordinal>first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|\d{1,3}(?:st|nd|rd|th))"
    r"[-\s]+(?:highest|lowest|largest|smallest)\b",
    re.IGNORECASE,
)
_ORDINAL_VALUES = {
    word: value
    for value, word in enumerate(
        (
            "first",
            "second",
            "third",
            "fourth",
            "fifth",
            "sixth",
            "seventh",
            "eighth",
            "ninth",
            "tenth",
        ),
        1,
    )
}
_SCALAR = re.compile(
    r"\b(?:return|output|provide|give|show)\s+(?:(?:just|only)\s+)?"
    r"(?:a\s+single\s+(?:number|value)|one\s+(?:number|value)|a\s+number)\b|"
    r"\bas\s+(?:a\s+single|one)\s+(?:number|value)\b",
    re.IGNORECASE,
)
_RATIO = re.compile(r"\b(?:percentage|percent|proportion|ratio|fraction|share)\b", re.IGNORECASE)
_QUOTED = re.compile(
    r"(?<!\w)'(?:''|[^'])*'|\"(?:\"\"|[^\"])*\"|`[^`]*`|\[[^\]]*\]|“[^”]*”|‘[^’]*’"
)
_ROW_DENOMINATOR = re.compile(
    r"\b(?:use\s+)?(?:the\s+)?(?:total\s+number\s+of\s+rows|total\s+row\s+count|"
    r"all\s+rows)\s+as\s+(?:the\s+)?denominator\b|"
    r"\bdenominator\s+(?:must|should)\s+(?:be|count|include)\s+(?:the\s+)?"
    r"(?:total\s+number\s+of\s+rows|total\s+row\s+count|all\s+rows)\b",
    re.IGNORECASE,
)
_NUMERIC_TEXT = re.compile(r"[+-]?(?:\d+(?:[.,]\d+)*|\.\d+)(?:[eE][+-]?\d+)?%?")
_DATE_TEXT = re.compile(r"\d{4}[-/]\d{1,2}(?:[-/]\d{1,2})?(?:[ T].*)?")


def _empty_result() -> dict:
    return {
        "version": 1,
        "status": "no_detected_contradiction",
        "checks": [],
        "issues": [],
        "evidence": [],
        "literal_probes": [],
        "literal_probes_truncated": False,
        "review_required": False,
        "semantic_correctness_verified": False,
        "plan_used_as_requirement_source": False,
        "limitations": [
            "Checks cover only explicit supported request constraints, not general intent.",
            "Compilation, execution, plans, citations and value matches do not prove correctness.",
            "Join cardinality, units, dates, NULL behavior and ambiguous language may need review.",
        ],
    }


def _unknown(result: dict, code: str, message: str) -> dict:
    result["status"] = "unknown"
    result["review_required"] = True
    issue = {"code": code, "severity": "needs_review", "message": message, "evidence": []}
    result["issues"].append(issue)
    result["checks"].append({"code": code, "status": "unknown", "evidence": []})
    return result


def _negated(text: str, start: int) -> bool:
    clause = re.split(r"[.;!?\n,]", text[max(0, start - 64) : start])[-1]
    return bool(
        re.search(r"\b(?:not|never|without|don't|no)\s+(?:\w+\s+){0,3}$", clause, re.IGNORECASE)
    )


def _schema_index(schemas: dict) -> dict:
    if not isinstance(schemas, dict) or len(schemas) > _MAX_TABLES:
        raise ValueError("Expected bounded inspected runtime schemas")
    result, column_count = {}, 0
    for table, record in schemas.items():
        if (
            not isinstance(table, str)
            or not 1 <= len(table.encode()) <= 512
            or "\x00" in table
            or not isinstance(record, dict)
            or not isinstance(record.get("columns"), list)
            or table.casefold() in result
        ):
            raise ValueError("Invalid runtime table identity")
        columns = {}
        column_count += len(record["columns"])
        if column_count > _MAX_COLUMNS:
            raise ValueError("Runtime schema exceeds the column bound")
        for column in record["columns"]:
            name = column.get("name") if isinstance(column, dict) else None
            if (
                not isinstance(name, str)
                or not 1 <= len(name.encode()) <= 512
                or "\x00" in name
                or name.casefold() in columns
            ):
                raise ValueError("Invalid runtime column identity")
            columns[name.casefold()] = {
                "name": name,
                "nullable": column.get("nullable")
                if type(column.get("nullable")) is bool
                else None,
            }
        result[table.casefold()] = {"name": table, "columns": columns}
    return result


def _parse_sql(sql: str):
    import sqlglot
    from sqlglot import exp
    from sqlglot.tokens import TokenType

    if (
        not isinstance(sql, str)
        or not sql.strip()
        or "\x00" in sql
        or len(sql) > _MAX_SQL_CHARS
        or len(sql.encode()) > _MAX_SQL_BYTES
    ):
        raise ValueError("SQL is outside the existing bounded SELECT input contract")
    tokens = sqlglot.tokenize(sql, read="sqlite")
    if len(tokens) > _MAX_TOKENS:
        raise ValueError("SQL token bound exceeded")
    depth = 0
    for token in tokens:
        if token.token_type == TokenType.RECURSIVE:
            raise NotImplementedError("Recursive queries require separate semantic review")
        if token.token_type == TokenType.L_PAREN:
            depth += 1
            if depth > _MAX_DEPTH:
                raise ValueError("SQL nesting bound exceeded")
        elif token.token_type == TokenType.R_PAREN:
            depth -= 1
    statements = [node for node in sqlglot.parse(sql, read="sqlite") if node is not None]
    if len(statements) != 1 or not isinstance(statements[0], exp.Select):
        raise NotImplementedError("Checker supports one SELECT/CTE, not writes or set operations")
    parsed = statements[0]
    count, stack = 0, [(parsed, 0)]
    while stack:
        node, depth = stack.pop()
        count += 1
        if count > _MAX_NODES or depth > _MAX_DEPTH:
            raise ValueError("SQL AST complexity bound exceeded")
        if isinstance(node, (exp.DDL, exp.DML, exp.Into, exp.Command)):
            raise NotImplementedError("Administrative and mutation syntax is unsupported")
        stack.extend((child, depth + 1) for child in node.iter_expressions())
    return parsed, count


def check_semantics(
    request: QueryRequest | dict,
    sql: str,
    schemas: dict,
    plan: SQLPlan | dict | None = None,
) -> dict:
    """Return bounded, independently sourced warnings/contradictions; never proof.

    ``literal_probes`` contains exact ``EQ`` predicates only, each with actual
    ``table``, ``column``, ``value`` and ``operator='eq'``. Derived/CTE columns,
    ambiguous unqualified names, negation, LIKE, numeric/year/date strings, and
    transformed expressions are not probeable. The caller remains responsible
    for safe parameterized lookups and interpreting missing values cautiously.
    """
    result = _empty_result()
    try:
        request = QueryRequest.model_validate(request)
        index = _schema_index(schemas)
    except (ValueError, TypeError, RecursionError):
        return _unknown(result, "INVALID_SEMANTIC_INPUT", "Request or runtime schema is invalid")
    if plan is not None:
        from dcma.nlq.agent import SQLPlan

        try:
            SQLPlan.model_validate(plan)
        except (ValidationError, ValueError, TypeError, RecursionError):
            result["issues"].append(
                {
                    "code": "INVALID_PLAN",
                    "severity": "needs_review",
                    "message": "The optional model-authored plan is invalid; it supplied no requirements",
                    "evidence": [],
                }
            )
    try:
        from sqlglot import exp
        from sqlglot.optimizer.scope import traverse_scope

        parsed, node_count = _parse_sql(sql)
        scopes = {id(scope.expression): scope for scope in traverse_scope(parsed)}
    except ImportError:
        return _unknown(result, "PARSER_UNAVAILABLE", "SQL parser is unavailable")
    except NotImplementedError:
        return _unknown(
            result, "UNSUPPORTED_SQL_SCOPE", "SQL is outside this checker's supported scope"
        )
    except Exception:  # noqa: BLE001 - parser diagnostics may expose untrusted data or recurse
        return _unknown(
            result, "SQL_PARSE_OR_LIMIT", "SQL could not be checked within parser/resource bounds"
        )

    def span(source, start, end):
        text = getattr(request, source)
        item = {"source": source, "start": start, "end": end, "text": text[start:end]}
        if item not in result["evidence"] and len(result["evidence"]) < _MAX_SPANS:
            result["evidence"].append(item)
        return item

    def matches(pattern):
        found = []
        for source in ("question", "evidence"):
            text = getattr(request, source)
            quoted_ranges = [(match.start(), match.end()) for match in _QUOTED.finditer(text)]
            # Mask complete quoted values while preserving source offsets. Merely
            # checking the match start would let "if label='tie', list all" invent
            # a tie policy from the quoted categorical value inside the clause.
            visible = list(text)
            for start, end in quoted_ranges:
                visible[start:end] = " " * (end - start)
            for match in pattern.finditer("".join(visible)):
                if not _negated(text, match.start()):
                    found.append((source, match))
                if len(found) >= 8:
                    return found
        return found

    def citations(found):
        return [span(source, match.start(), match.end()) for source, match in found]

    def fragment(node):
        # The normalized AST fragment is not claimed to be a byte span of SQL.
        return {"source": "candidate_sql_ast", "text": node.sql(dialect="sqlite")[:_MAX_FRAGMENT]}

    def record(code, state="not_applicable", evidence=None, message=None, nodes=()):
        cited = evidence or []
        check = {"code": code, "status": state, "evidence": cited}
        if nodes:
            check["sql_evidence"] = [fragment(node) for node in nodes][:4]
        result["checks"].append(check)
        if state in {"contradiction", "needs_review"} and len(result["issues"]) < _MAX_ISSUES:
            result["issues"].append(
                {
                    "code": code,
                    "severity": state,
                    "message": message or code,
                    "evidence": cited,
                    "sql_evidence": check.get("sql_evidence", []),
                }
            )

    def nearest_select(node):
        parent = node.parent
        while parent is not None and not isinstance(parent, exp.Select):
            parent = parent.parent
        return parent

    def windowed(node):
        parent = node.parent
        while parent is not None and parent is not parsed:
            if isinstance(parent, exp.Window):
                return True
            parent = parent.parent
        return False

    def resolve(column):
        scope = scopes.get(id(nearest_select(column)))
        if scope is None:
            return None
        sources = scope.sources
        if not column.table and any(
            not isinstance(source, exp.Table) for source in sources.values()
        ):
            # A derived source may expose this name; never guess its columns.
            return None
        if column.table:
            sources = {
                key: value
                for key, value in sources.items()
                if key.casefold() == column.table.casefold()
            }
        candidates = []
        for source in sources.values():
            if not isinstance(source, exp.Table) or source.db not in {"", "main"} or source.catalog:
                continue
            table = index.get(source.name.casefold())
            entry = table["columns"].get(column.name.casefold()) if table else None
            if entry:
                candidates.append((table["name"], entry))
        return candidates[0] if len(candidates) == 1 else None

    projections = parsed.expressions
    arity = None if any(node.is_star for node in projections) else len(projections)
    output_nodes = [
        node
        for projection in projections
        for node in projection.walk()
        if nearest_select(node) is parsed
    ]
    aggregates = [
        node
        for node in output_nodes
        if isinstance(node, exp.AggFunc)
        and not windowed(node)
        # SQLite's two-or-more-argument MIN/MAX are scalar functions.
        and not (isinstance(node, (exp.Min, exp.Max)) and node.expressions)
    ]
    scalar_aggregate = bool(aggregates) and parsed.args.get("group") is None
    result["ast_summary"] = {
        "nodes": node_count,
        "outer_output_count": arity,
        "scalar_aggregate": scalar_aggregate,
    }

    floors, nearest = matches(_FLOOR), matches(_NEAREST)
    rounds = [node for node in output_nodes if isinstance(node, exp.Round)]
    floor_nodes = [node for node in output_nodes if isinstance(node, exp.Floor)]
    sole_output = projections[0] if arity == 1 else None
    while isinstance(sole_output, (exp.Alias, exp.Paren)):
        sole_output = sole_output.this
    directly_rounded = isinstance(sole_output, exp.Round)
    if floors and nearest:
        record(
            "CONFLICTING_ROUNDING_REQUIREMENTS",
            "needs_review",
            citations(floors + nearest),
            "Request/evidence contains both floor and nearest-rounding language",
        )
    elif floors and rounds and not floor_nodes:
        record(
            "FLOOR_VS_ROUND",
            "contradiction" if directly_rounded else "needs_review",
            citations(floors),
            "Explicit rounding down conflicts with ROUND on the sole output; multiple-output binding needs review"
            if directly_rounded
            else "Request asks for rounding down, but ROUND appears and the target output is not uniquely bound",
            rounds,
        )
    elif floors and not floor_nodes:
        record(
            "FLOOR_IMPLEMENTATION_UNVERIFIED",
            "needs_review",
            citations(floors),
            "Explicit rounding down was requested; no FLOOR expression was identified (equivalent implementations may exist)",
        )
    else:
        record(
            "EXPLICIT_FLOOR",
            "consistent" if floors else "not_applicable",
            citations(floors),
            nodes=floor_nodes,
        )

    ties = [
        (source, match)
        for source, match in matches(_TIES)
        if not re.search(
            r"\b(?:not|no|never|without|don't|aren't|isn't|weren't|wasn't|doesn't|didn't)\s+(?:\w+\s+){0,2}tie(?:d|s)?\b",
            match[0],
            re.IGNORECASE,
        )
    ]
    limit = parsed.args.get("limit")
    limit_expression = limit.expression if limit is not None else None
    unlimited = (
        isinstance(limit_expression, exp.Neg)
        and isinstance(limit_expression.this, exp.Literal)
        and limit_expression.this.this.isdigit()
        and int(limit_expression.this.this) > 0
        and parsed.args.get("offset") is None
    )
    root_scope = scopes.get(id(parsed))
    direct_base_rows = bool(root_scope and root_scope.sources) and all(
        isinstance(source, exp.Table) for source in root_scope.sources.values()
    )
    fixed_cutoff = (
        isinstance(limit_expression, exp.Literal)
        and not limit_expression.is_string
        and limit_expression.this.isdigit()
    )
    if ties and limit is not None and not unlimited:
        hard = (
            fixed_cutoff
            and direct_base_rows
            and not scalar_aggregate
            and parsed.args.get("group") is None
            and parsed.args.get("distinct") is None
        )
        record(
            "TIES_WITH_FIXED_LIMIT",
            "contradiction" if hard else "needs_review",
            citations(ties),
            "A fixed outer LIMIT can discard explicitly requested tied rows; scalar aggregation needs target review",
            [limit],
        )
    else:
        record("EXPLICIT_TIES", "consistent" if ties else "not_applicable", citations(ties))

    ordinals = matches(_ORDINAL)
    ordinal_values = {
        _ORDINAL_VALUES.get(
            match["ordinal"].casefold(),
            int(re.match(r"\d+", match["ordinal"])[0]) if match["ordinal"][0].isdigit() else 0,
        )
        for _, match in ordinals
    }
    ordinal_values.discard(0)
    if len(ordinal_values) == 1 and next(iter(ordinal_values)) > 1:
        nth = next(iter(ordinal_values))
        flat_ordered_rows = (
            direct_base_rows
            and not scalar_aggregate
            and parsed.args.get("order") is not None
            and parsed.args.get("group") is None
            and parsed.args.get("distinct") is None
            and parsed.args.get("where") is None
            and len(list(parsed.find_all(exp.Select))) == 1
            and not any(isinstance(node, exp.Window) for node in parsed.walk())
            and not any(
                re.search(
                    r"\b(?:first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|\d{1,3}(?:st|nd|rd|th))\s+(?:and|or|,)\s*(?:the\s+)?$",
                    getattr(request, source)[max(0, match.start() - 48) : match.start()],
                    re.IGNORECASE,
                )
                for source, match in ordinals
            )
        )
        if (
            flat_ordered_rows
            and fixed_cutoff
            and int(limit_expression.this) >= 1
            and parsed.args.get("offset") is None
            and not ties
        ):
            record(
                "ORDINAL_LIMIT_IS_PREFIX",
                "contradiction",
                citations(ordinals),
                "An explicit nth-highest/lowest request is answered by a plain ordered prefix without OFFSET or ranking filters, not the nth position",
                [limit],
            )
        else:
            record(
                "EXPLICIT_ORDINAL",
                "needs_review",
                citations(ordinals),
                f"Ordinal position {nth} is explicit; ranking population, ties and offset/filter semantics still require review",
            )
    elif ordinals and ordinal_values != {1}:
        record(
            "EXPLICIT_ORDINAL",
            "needs_review",
            citations(ordinals),
            "Several ordinal positions or an unsupported ordinal were mentioned; target binding requires review",
        )
    else:
        record("EXPLICIT_ORDINAL")

    counts = [
        (source, match)
        for source, match in matches(_ARITY)
        if not re.match(
            r"\s+(?:per|for\s+each)\b", getattr(request, source)[match.end() :], re.IGNORECASE
        )
    ]
    expected = {
        _NUMBER_WORDS.get(
            match["count"].casefold(), int(match["count"]) if match["count"].isdigit() else 0
        )
        for _, match in counts
    }
    if len(expected) > 1:
        record(
            "CONFLICTING_OUTPUT_COUNTS",
            "needs_review",
            citations(counts),
            "Request/evidence specifies different output column counts",
        )
    elif expected and arity is None:
        record(
            "OUTPUT_COUNT_UNRESOLVED",
            "needs_review",
            citations(counts),
            "SELECT star expansion prevents an independent output-count check",
        )
    elif expected and arity != next(iter(expected)):
        record(
            "EXPLICIT_OUTPUT_COUNT",
            "contradiction",
            citations(counts),
            "Outer SELECT projection count differs from the explicitly requested column count",
            projections[:4],
        )
    else:
        record(
            "EXPLICIT_OUTPUT_COUNT",
            "consistent" if expected else "not_applicable",
            citations(counts),
        )

    scalar = [
        (source, match)
        for source, match in matches(_SCALAR)
        if re.search(r"\b(?:just|only|single|one)\b", match[0], re.IGNORECASE)
        and not re.match(
            r"\s+(?:per|for\s+each|and|then)\b",
            getattr(request, source)[match.end() :],
            re.IGNORECASE,
        )
    ]
    if scalar and arity != 1:
        record(
            "SCALAR_OUTPUT_COUNT",
            "needs_review" if arity is None else "contradiction",
            citations(scalar),
            "A single number/value is explicitly requested, but outer output arity is unresolved or greater than one",
            projections[:4],
        )
    else:
        record(
            "SCALAR_OUTPUT_COUNT", "consistent" if scalar else "not_applicable", citations(scalar)
        )

    grain_evidence = []
    names = [entry["name"] for table in index.values() for entry in table["columns"].values()]
    name_counts = Counter(name.casefold() for name in names)
    for source, match in matches(_GRAIN):
        text = getattr(request, source)
        tail = text[match.end() : match.end() + 520]
        choices = []
        for name in names:
            if name_counts[name.casefold()] != 1:
                continue
            for spelling in (name, f'"{name}"', f"`{name}`", f"[{name}]"):
                if tail[: len(spelling)].casefold() == spelling.casefold() and (
                    len(tail) == len(spelling) or not tail[len(spelling)].isalnum()
                ):
                    choices.append(spelling)
        if choices:
            chosen = max(choices, key=len)
            grain_evidence.append(span(source, match.start(), match.end() + len(chosen)))
    if grain_evidence and scalar_aggregate and parsed.args.get("where") is None:
        record(
            "PER_KEY_GRAIN_COLLAPSED",
            "contradiction",
            grain_evidence,
            "An explicit one-row-per-column request is collapsed into a scalar aggregate without GROUP BY",
            aggregates[:4],
        )
    else:
        record(
            "EXPLICIT_AGGREGATE_GRAIN",
            "not_applicable" if not grain_evidence else "needs_review",
            grain_evidence,
            "Per-key grain declaration was identified; group/window/join semantics still need review"
            if grain_evidence
            else None,
        )

    divisions = [node for node in output_nodes if isinstance(node, exp.Div)]
    ratio_evidence = matches(_RATIO)

    def unwrap(node):
        while isinstance(node, (exp.Paren, exp.Cast, exp.TryCast, exp.Nullif)):
            if isinstance(node, exp.Nullif) and not (
                isinstance(node.expression, exp.Literal)
                and not node.expression.is_string
                and re.fullmatch(r"0+(?:\.0+)?", node.expression.this)
            ):
                break
            node = node.this
        return node

    def normalized(node):
        return node.sql(dialect="sqlite", normalize=True)

    where_terms = set()
    where = parsed.args.get("where")
    stack = [where.this] if where is not None else []
    while stack:
        term = unwrap(stack.pop())
        if isinstance(term, exp.And):
            stack.extend((term.this, term.expression))
        else:
            where_terms.add(normalized(term))
    degenerate = []
    if ratio_evidence:
        for division in divisions:
            numerator, denominator = unwrap(division.this), unwrap(division.expression)
            while isinstance(numerator, exp.Mul):
                if isinstance(numerator.this, exp.Literal) and not numerator.this.is_string:
                    numerator = unwrap(numerator.expression)
                elif (
                    isinstance(numerator.expression, exp.Literal)
                    and not numerator.expression.is_string
                ):
                    numerator = unwrap(numerator.this)
                else:
                    break
            if not isinstance(numerator, exp.Count) or not isinstance(denominator, exp.Count):
                continue
            same = normalized(numerator) == normalized(denominator)
            conditional_all_rows = False
            case = numerator.this
            if (
                isinstance(denominator.this, exp.Star)
                and isinstance(case, exp.Case)
                and case.this is None
                and len(case.args.get("ifs", [])) == 1
            ):
                branch = case.args["ifs"][0]
                constant_true = isinstance(branch.args.get("true"), exp.Literal)
                default = case.args.get("default")
                constant_default = isinstance(default, exp.Literal)
                implied = normalized(unwrap(branch.this)) in where_terms
                conditional_all_rows = constant_true and (constant_default or implied)
            if same or conditional_all_rows:
                degenerate.append(division)
    if degenerate:
        record(
            "DEGENERATE_RATIO",
            "needs_review",
            citations(ratio_evidence),
            "Whenever its denominator is nonzero, this COUNT ratio collapses to one (or the surrounding scale): identical counts, or a conditional count already implied by WHERE. This may be intentional; review the denominator population",
            degenerate[:4],
        )
    else:
        record("DEGENERATE_RATIO")

    denominators = matches(_ROW_DENOMINATOR)
    if denominators and len(divisions) == 1:
        denominator = divisions[0].expression
        while isinstance(denominator, (exp.Paren, exp.Cast, exp.TryCast, exp.Nullif)):
            denominator = denominator.this
        if isinstance(denominator, exp.Count) and isinstance(denominator.this, exp.Distinct):
            record(
                "ROW_DENOMINATOR_IS_DISTINCT",
                "needs_review",
                citations(denominators),
                "COUNT(DISTINCT ...) may differ from total rows; uniqueness/cardinality equivalence must be checked",
                [denominator],
            )
        elif isinstance(denominator, exp.Count) and isinstance(denominator.this, exp.Column):
            binding = resolve(denominator.this)
            record(
                "ROW_DENOMINATOR_NULL_EXCLUSION",
                "contradiction"
                if binding
                and binding[1]["nullable"] is True
                and direct_base_rows
                and parsed.args.get("where") is None
                and parsed.args.get("joins") is None
                else "needs_review",
                citations(denominators),
                "COUNT(column) excludes NULLs; the requested denominator counts all rows (nonnull/equivalence requires review)",
                [denominator],
            )
        else:
            record(
                "ROW_DENOMINATOR_SCOPE",
                "needs_review",
                citations(denominators),
                "Total-row denominator was requested; filters, joins and scope cannot be certified from this rule",
                [denominator],
            )
    else:
        record(
            "EXPLICIT_ROW_DENOMINATOR",
            "needs_review" if denominators else "not_applicable",
            citations(denominators),
            "The requested denominator cannot be uniquely associated with one division"
            if denominators
            else None,
        )

    seen = set()
    for equality in parsed.find_all(exp.EQ):
        column, literal = equality.this, equality.expression
        if isinstance(literal, exp.Column) and isinstance(column, exp.Literal):
            column, literal = literal, column
        if (
            not isinstance(column, exp.Column)
            or not isinstance(literal, exp.Literal)
            or not literal.is_string
        ):
            continue
        ancestor = equality.parent
        negated = False
        while ancestor is not None and not isinstance(ancestor, exp.Select):
            if isinstance(ancestor, exp.Not):
                negated = True
            ancestor = ancestor.parent
        value = literal.this
        if (
            negated
            or not isinstance(value, str)
            or not value.strip()
            or len(value) > 512
            or len(value.encode()) > 1024
            or _NUMERIC_TEXT.fullmatch(value.strip())
            or _DATE_TEXT.fullmatch(value.strip())
        ):
            continue
        binding = resolve(column)
        if binding is None:
            continue
        table, entry = binding
        identity = (table, entry["name"], value)
        if identity in seen:
            continue
        seen.add(identity)
        if len(result["literal_probes"]) >= _MAX_PROBES:
            result["literal_probes_truncated"] = True
            continue
        cited = []
        for source in ("question", "evidence"):
            match = re.search(
                r"(?<!\w)" + re.escape(value) + r"(?!\w)", getattr(request, source), re.IGNORECASE
            )
            if match:
                cited.append(span(source, match.start(), match.end()))
        result["literal_probes"].append(
            {
                "table": table,
                "column": entry["name"],
                "value": value,
                "operator": "eq",
                "evidence": cited,
                "sql_evidence": [fragment(equality)],
            }
        )
    if result["literal_probes"]:
        record(
            "LITERAL_VALUES_UNVERIFIED",
            "needs_review",
            message="Exact string predicates have lookup suggestions; no database value existence or meaning has been verified",
        )
    else:
        record("LITERAL_GROUNDING", "not_applicable")
    if result["literal_probes_truncated"]:
        record(
            "LITERAL_PROBE_LIMIT",
            "needs_review",
            message="Additional text predicates exceed the four-probe suggestion bound",
        )
    result["review_required"] = bool(result["issues"])
    if any(issue["severity"] == "contradiction" for issue in result["issues"]):
        result["status"] = "contradiction"
    elif result["issues"]:
        result["status"] = "needs_review"
    return result
