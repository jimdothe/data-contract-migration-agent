"use strict";

const byId = (id) => document.getElementById(id);
const titles = {
  rename: "Rename column",
  widen: "Widen integer",
  nullable: "Allow nulls",
  constraint: "Require values",
};
const labels = {
  confirmed_breaking: "Breaking",
  potentially_breaking: "At risk",
  compatible: "Compatible",
  unknown: "Unknown",
};
const verdicts = {
  block: "Block change",
  review_required: "Review required",
  within_scope_compatible: "Compatible in scope",
};

function node(tag, text, cls) {
  const el = document.createElement(tag);
  el.textContent = text;
  if (cls) el.className = cls;
  return el;
}

function showFinding(data, scenario, finding, active) {
  for (const button of byId("models").children)
    button.setAttribute("aria-pressed", button === active);
  const ref = finding.evidence[0];
  byId("file").textContent = ref.path + "  ·  L" + ref.start_line;
  const code = data.models[finding.model].split("\n");
  byId("sql").replaceChildren(
    ...code.map((line, index) => {
      const cited = finding.evidence.some(
        (e) => e.start_line <= index + 1 && e.end_line >= index + 1,
      );
      const row = node("span", "", cited ? "cited" : "");
      row.append(node("i", String(index + 1)), line);
      return row;
    }),
  );
  // These explanations are specific to the three models in this recorded example.
  // Keep the original engine output in the downloadable results.
  const reason = {
    rename: {
      customer_revenue:
        "The SELECT and GROUP BY clauses still use customer_id. Update both references, then check whether consumers need the original output name.",
      renewal_queue:
        "The queue selects customer_id by name. The filter on active still works, but DuckDB cannot resolve the renamed column.",
      plan_totals:
        "This query counts rows by plan. Renaming customer_id changes neither the grouping key nor the row count.",
    },
    widen: {
      renewal_queue:
        "The subscription ID widens from INTEGER to BIGINT. The policy permits this change because the schema check passed and the current results matched. Check external consumers that require a fixed type.",
    },
    constraint: {
      source:
        "The source contains a NULL in note. The new constraint fails before any model runs, even though this SQL never reads note.",
    },
  }[scenario];
  byId("reason").textContent =
    reason?.[finding.model] ?? reason?.source ?? finding.reason;
}

function showCase(data, result, active) {
  for (const button of byId("scenarios").children)
    button.setAttribute("aria-pressed", button === active);
  const { change, findings, verdict, source, checks } = result;
  const target =
    change.new_name ||
    change.new_type ||
    (change.nullable ? "NULL allowed" : "NOT NULL");
  byId("change").textContent = change.column + " → " + target;
  byId("source").textContent = change.schema_name + "." + change.table;
  byId("gate").className = verdict;
  byId("gate").textContent = verdicts[verdict];
  const compatible = findings.filter(
    (f) => f.classification === "compatible",
  ).length;
  byId("count").textContent =
    source === "violated"
      ? "Source contains nulls"
      : compatible + " of " + findings.length + " models compatible";
  byId("checks").replaceChildren(...checks.map((line) => node("li", line)));
  const buttons = findings.map((f) => {
    const button = node("button", "");
    button.append(
      node("span", f.model),
      node("b", labels[f.classification], f.classification),
    );
    button.onclick = () => showFinding(data, change.request_id, f, button);
    return button;
  });
  byId("models").replaceChildren(...buttons);
  const idx = findings.findIndex(
    (f) =>
      f.classification !== "compatible" ||
      data.models[f.model].includes(change.column),
  );
  buttons[Math.max(0, idx)].click();
}

async function init() {
  const response = await fetch("./cases.json");
  if (!response.ok) throw new Error("Could not load demo data");
  const data = await response.json();
  const choices = data.scenarios.map((result, i) => {
    const key = result.change.request_id;
    const btn = node("button", titles[key]);
    const number = node("span", "0" + (i + 1));
    number.setAttribute("aria-hidden", "true");
    btn.prepend(number);
    btn.onclick = () => {
      history.replaceState(null, "", "#" + key);
      showCase(data, result, btn);
    };
    return btn;
  });
  byId("scenarios").replaceChildren(...choices);
  const start = data.scenarios.findIndex(
    (item) => item.change.request_id === location.hash.slice(1),
  );
  choices[Math.max(start, 0)].click();
  byId("loading").hidden = true;
  byId("workspace").hidden = false;
}

init().catch(() => {
  byId("loading").textContent =
    "Could not load the examples. Reload the page or download the results below.";
});
