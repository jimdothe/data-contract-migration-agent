"use strict";
const $ = id => document.getElementById(id);
let projects = [], currentReport = null, activeJob = null, modelProfile = null, busy = false, columnsVersion = 0;
function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}
function definitionList(id, entries) {
  $(id).replaceChildren(...entries.flatMap(([name, value]) => [element("dt", name), element("dd", String(value))]));
}
async function api(path, options = {}) {
  const headers = {"X-DCMA-Client": "1", ...options.headers};
  if ($("token").value) headers.Authorization = "Bearer " + $("token").value;
  const response = await fetch(path, {...options, headers});
  let data;
  try { data = await response.json(); }
  catch { throw new Error("The server returned an unreadable response. Check the local server."); }
  if (!response.ok) throw new Error(typeof data.detail === "string" ? data.detail : "Request rejected. Check the source and proposed value.");
  return data;
}
function showError(error) { $("error").textContent = error.message; $("error").hidden = false; }
function selectedProject() { return projects.find(project => project.id === $("project").value); }
function updateSubmit() {
  const available = Boolean(selectedProject()?.metadata_status === "ready" && $("column").value);
  const model = $("strategy").value !== "rules";
  $("submit").disabled = busy || !available || (model && (!modelProfile?.configured || !$("consent").checked));
}
function resetConsent() { $("consent").checked = false; updateSubmit(); }
async function updateSources() {
  resetConsent(); $("source").replaceChildren(); $("column").replaceChildren();
  const project = selectedProject();
  $("project-status").textContent = project?.metadata_status === "ready"
    ? `${project.models.length} registered models · Source names and types checked against the live catalog when submitted.`
    : (project?.metadata_message || "No project is available.");
  if (project?.compatibility_policy?.description) $("project-status").textContent +=
    " Compatibility policy: " + project.compatibility_policy.description;
  (project?.sources || []).forEach((source, index) => {
    const option = element("option", source.schema + "." + source.table); option.value = index; $("source").append(option);
  });
  if (project?.sources.length) await updateColumns();
  else { updateInfo(); updateSubmit(); }
}
async function updateColumns() {
  const version = ++columnsVersion;
  resetConsent(); $("column").replaceChildren(); updateInfo();
  const project = selectedProject(), source = project?.sources[Number($("source").value)];
  if (!source) { updateSubmit(); return; }
  try {
    const data = await api(`/api/projects/${encodeURIComponent(project.id)}/columns?schema=${encodeURIComponent(source.schema)}&table=${encodeURIComponent(source.table)}`);
    if (version !== columnsVersion) return;
    data.columns.forEach(column => {
      const option = element("option", column.name); option.value = column.name;
      option.dataset.info = column.type + " · " + (column.nullable ? "Nullable" : "NOT NULL"); $("column").append(option);
    });
    updateInfo();
  } finally { if (version === columnsVersion) updateSubmit(); }
}
function updateInfo() { $("column-info").textContent = $("column").selectedOptions[0]?.dataset.info || ""; }
function updateKind() {
  const nullability = $("kind").value === "nullability";
  $("value-label").hidden = nullability; $("nullable-label").hidden = !nullability; $("new-value").required = !nullability;
  $("value-label").firstChild.textContent = $("kind").value === "type" ? "New database type" : "New column name";
  $("new-value").placeholder = $("kind").value === "type" ? "e.g. VARCHAR or BIGINT" : "e.g. customer_key";
  resetConsent();
}
function schemaVerification(result, modelName) {
  const details = element("details"), probe = result.checks?.schema_probe;
  const facts = probe?.models && Object.prototype.hasOwnProperty.call(probe.models, modelName)
    ? probe.models[modelName] : null;
  const statuses = ["baseline_invalid", "unsupported", "binding_failure", "schema_changed", "schema_unchanged", "blocked"];
  const recorded = facts && statuses.includes(facts.status);
  details.append(element("summary", "Schema-only verification · " + (recorded ? facts.status.replaceAll("_", " ") : "not checked")));
  details.append(element("p", "Binding and output shape only: no customer rows copied or model query results/value checks executed. This is not migration approval."));
  if (!recorded) {
    details.append(element("p", "No schema-only check is recorded for this model. Historical or missing evidence must not be interpreted as a successful check."));
    return details;
  }
  details.append(element("p", "Probe completion: " + (probe.supported === true ? "completed within supported scope" : "incomplete or unsupported")));
  if (typeof facts.reason === "string") details.append(element("p", facts.reason));
  const buildFailure = facts.build_failed === true ? "Flagged — this model or a required parent cannot bind."
    : facts.build_failed === false ? "Not flagged — a changed output contract is not automatically a parent build failure."
    : "Not recorded.";
  details.append(element("p", "Binding/build-failure evidence: " + buildFailure));
  const changes = Array.isArray(facts.output_changes) ? facts.output_changes : [];
  if (changes.length) {
    details.append(element("p", "Recorded output-contract changes (position · before → after):"));
    const list = element("ul");
    const describe = column => column && typeof column.name === "string" && typeof column.type === "string"
      ? `${column.name}: ${column.type}` : "[absent / not recorded]";
    changes.forEach(change => list.append(element("li", `${change.position ?? "?"} · ${describe(change.before)} → ${describe(change.after)}`)));
    details.append(list);
  } else details.append(element("p", "No output changes recorded. This alone does not establish value or behavioral compatibility."));
  return details;
}
function valueVerification(result, modelName) {
  const details = element("details"), probe = result.checks?.value_probe;
  const facts = probe?.models && Object.prototype.hasOwnProperty.call(probe.models, modelName)
    ? probe.models[modelName] : null;
  const statuses = ["equal", "changed", "incomplete", "unsupported", "baseline_invalid", "independent"];
  const recorded = facts && statuses.includes(facts.status) && typeof facts.completed === "boolean"
    && (facts.difference_exists === null || typeof facts.difference_exists === "boolean");
  const consistent = recorded && (facts.status !== "equal" || (facts.completed && facts.difference_exists === false))
    && (facts.status !== "changed" || (facts.completed && facts.difference_exists === true));
  details.append(element("summary", "Current-value verification · " + (consistent ? facts.status.replaceAll("_", " ") : "not verified")));
  details.append(element("p", "Separate from schema-only binding: registered queries compare current-row results read-only inside the database. No migration, row copy or raw result rows are returned. Future data and fixed external type contracts remain unverified."));
  if (!consistent) {
    details.append(element("p", "No complete, consistent value-check evidence is recorded here. Historical, missing or malformed facts are not proof of equality."));
    return details;
  }
  if (typeof facts.reason === "string") details.append(element("p", facts.reason));
  details.append(element("p", "Check completed: " + (facts.completed ? "yes" : "no")));
  details.append(element("p", "Current-result difference exists: " + (facts.difference_exists === true ? "yes" : facts.difference_exists === false ? "no difference witness found" : "unknown / not checked")));
  if (facts.status === "independent") details.append(element("p", "Independent within the registered graph; this is not a value-equivalence claim for an unperformed query."));
  return details;
}
function render(result) {
  currentReport = result;
  const assessment = result.assessment, review = result.review;
  $("empty-state").hidden = true; $("report").hidden = false;
  $("conclusion").textContent = assessment.conclusion;
  const request = assessment.request;
  const change = request.kind === "rename" ? `rename to ${request.new_name}`
    : request.kind === "type" ? `change type to ${request.new_type}`
    : request.nullable ? "allow NULL values" : "require NOT NULL";
  $("change-summary").textContent = `${request.project_id} / ${request.schema_name}.${request.table}.${request.column} → ${change}`;
  const counts = review?.classification_counts;
  $("review-summary").hidden = !review;
  $("review-verdict").textContent = review?.verdict.replaceAll("_", " ") || "Historical assessment · review unavailable";
  $("review-action").textContent = review?.recommended_action || "This historical record predates deterministic review gates.";
  const sourceStatuses = {
    not_applicable: "Not applicable to this change",
    not_checked: "Not checked / historical record — not evidence of constraint compatibility",
    satisfied: "Current source satisfies NOT NULL; future ingestion remains unproven",
    violated: "Current source violates NOT NULL — deployment blocked",
    incomplete: "Incomplete source check — engineer review required"
  };
  $("source-constraint-status").textContent = "Source constraint check (separate from model impacts): " +
    (sourceStatuses[review?.source_constraint_status] || sourceStatuses.not_checked);
  const metrics = counts ? [
    [counts.confirmed_breaking, "Confirmed breaking"], [counts.potentially_breaking, "Potential impact"],
    [counts.unknown, "Unresolved"], [counts.compatible, "Compatible in scope"]
  ] : [[assessment.findings.length, "Models assessed"], ["—", "Review counts unavailable"]];
  $("metrics").replaceChildren(...metrics.map(([value, title]) => {
    const node = element("div", undefined, "metric"); node.append(element("strong", String(value)), element("small", title)); return node;
  }));
  $("required-checks").replaceChildren(...(review?.required_checks || ["Re-run this assessment to generate current review gates."]).map(text => element("li", text)));
  $("findings").replaceChildren();
  assessment.findings.forEach(finding => {
    const card = element("article", undefined, "finding"), head = element("div", undefined, "finding-head");
    const labels = ["confirmed_breaking", "potentially_breaking", "compatible", "unknown"];
    const classification = labels.includes(finding.classification) ? finding.classification : "unknown";
    head.append(element("strong", finding.model), element("span", classification === "compatible" ? "compatible in scope" : classification.replaceAll("_", " "), "classification " + classification));
    card.append(head, element("p", finding.reason), element("div", finding.dependency_path.join(" → ") || "No dependency path in the selected dbt graph", "path"));
    const evidence = element("details"); evidence.append(element("summary", "Cited SQL · authentic source lines, not proof of all semantics"));
    finding.evidence.forEach(citation => evidence.append(element("p", `${citation.path}:${citation.start_line}–${citation.end_line}`, "citation-title"), element("pre", citation.quote)));
    card.append(evidence, schemaVerification(result, finding.model), valueVerification(result, finding.model)); $("findings").append(card);
  });
  $("limitations").replaceChildren(...(review?.limitations || assessment.coverage.limitations).map(text => element("li", text)));
  definitionList("provenance", [
    ["Coverage", assessment.coverage.scope], ["Inspected models", assessment.coverage.inspected_models.length],
    ["Manifest SHA-256", assessment.manifest_sha256], ["Database fingerprint", assessment.baseline_database_sha256],
    ["Recorded compatibility policy", result.compatibility_policy?.name || "Not recorded in this historical run"],
    ["Migration execution", "Not authorized or performed"]
  ]);
  const m = result.metrics || {}, provider = m.provider_metadata || {};
  definitionList("run-metrics", [
    ["Strategy", m.strategy || "not recorded"], ["Elapsed", `${m.seconds ?? "unknown"} seconds`],
    ["Tool calls", m.tool_calls ?? "unknown"], ["Input / output tokens", `${m.input_tokens ?? 0} / ${m.output_tokens ?? 0}`],
    ["Usage complete", m.usage_complete === undefined ? "not recorded" : String(m.usage_complete)],
    ["Provider / model", provider.provider ? `${provider.provider} / ${provider.model}` : "No model / not recorded"],
    ["Evidence context", m.evidence_mode || m.context_mode || "Full required model inspections"],
    ["Classification policy", m.classification_policy || "Deterministic assessment rules"]
  ]);
  $("trace").replaceChildren(...(result.trace || []).map(event => element("li", `${event.seconds ?? "?"}s · ${event.kind}${event.tool ? " · " + event.tool : ""}${event.model ? " · " + event.model : ""}`)));
}
async function history() {
  const data = await api("/api/investigations"); $("history").replaceChildren();
  if (!data.investigations.length) $("history").append(element("p", "No investigations yet.", "hint"));
  data.investigations.forEach(job => {
    const button = element("button", undefined, "history-item"); button.type = "button";
    const request = job.request.request;
    button.append(element("span", `${request.project_id} / ${request.column} · ${request.kind}`), element("span", job.status));
    button.addEventListener("click", () => {
      activeJob = job.id; $("error").hidden = true; $("report").hidden = true; $("empty-state").hidden = true;
      poll(job.id).catch(showError);
    }); $("history").append(button);
  });
}
async function poll(id) {
  const job = await api("/api/investigations/" + encodeURIComponent(id));
  if (activeJob !== id) return;
  $("status").textContent = job.status === "completed" ? "Assessment complete · review required" : job.status;
  if (job.status === "completed") { busy = false; $("progress").hidden = true; render(job.result); updateSubmit(); await history(); return; }
  if (["failed", "interrupted"].includes(job.status)) {
    busy = false; $("progress").hidden = true; updateSubmit(); showError(new Error(job.error || "Investigation did not complete.")); await history(); return;
  }
  busy = true; $("submit").disabled = true; $("progress").hidden = false;
  const latest = job.events.at(-1);
  $("progress").textContent = latest ? `${latest.kind.replaceAll("_", " ")}${latest.tool ? " · " + latest.tool : ""}${latest.model ? " · " + latest.model : ""}` : "Queued for investigation…";
  setTimeout(() => poll(id).catch(error => { busy = false; updateSubmit(); showError(error); }), 800);
}
async function connect() {
  $("error").hidden = true; $("submit").disabled = true;
  const data = await api("/api/projects"); projects = data.projects; modelProfile = data.model_profile;
  $("project").replaceChildren(...projects.map(project => {
    const option = element("option", project.id + " · " + project.engine + (project.metadata_status === "ready" ? "" : " · metadata unavailable")); option.value = project.id; return option;
  }));
  for (const option of $("strategy").options) if (option.value !== "rules") option.disabled = !data.llm_configured;
  $("llm-status").textContent = data.llm_configured
    ? "Rules mode uses no model. Optional local-model runs require consent; availability has not been probed."
    : "Rules mode is independent of model configuration. Correct the server model settings to enable local-model runs.";
  definitionList("profile-values", [
    ["Provider", modelProfile?.provider || "not configured"], ["Model", modelProfile?.model || "not configured"],
    ["Context tokens", modelProfile?.num_ctx ?? "unknown"], ["Thinking", modelProfile?.think ? "enabled" : "disabled"],
    ["Per-request / run deadline", `${modelProfile?.max_request_seconds ?? "?"}s / ${modelProfile?.max_seconds ?? "?"}s`],
    ["Output / total token caps", `${modelProfile?.max_output_tokens ?? "?"} / ${modelProfile?.max_tokens ?? "?"}`],
    ["Staged evidence context", "Lineage-first retrieval; required model inspections still run"],
    ["Configuration", modelProfile?.configured ? "Valid · not probed" : (modelProfile?.configuration_errors || []).join(" ")]
  ]);
  if (!projects.length) throw new Error("No projects are registered on the server. Register dbt artifacts server-side; browser paths and connection strings are not accepted.");
  await updateSources(); await history();
}
$("project").addEventListener("change", () => updateSources().catch(showError));
$("source").addEventListener("change", () => updateColumns().catch(showError));
$("column").addEventListener("change", () => { updateInfo(); resetConsent(); });
$("kind").addEventListener("change", updateKind);
$("new-value").addEventListener("input", resetConsent); $("nullable").addEventListener("change", resetConsent);
$("strategy").addEventListener("change", () => {
  $("consent-label").hidden = $("strategy").value === "rules";
  $("consent").required = $("strategy").value !== "rules"; resetConsent();
});
$("consent").addEventListener("change", updateSubmit);
$("reconnect").addEventListener("click", () => connect().catch(showError));
$("request-form").addEventListener("submit", async event => {
  event.preventDefault(); if (busy) return;
  busy = true; $("error").hidden = true; $("report").hidden = true; $("empty-state").hidden = true; $("submit").disabled = true;
  const project = selectedProject(), source = project?.sources[Number($("source").value)];
  if (!source) { busy = false; showError(new Error("Select a registered source with available metadata.")); updateSubmit(); return; }
  const request = {request_id: crypto.randomUUID(), project_id: project.id, schema_name: source.schema, table: source.table, column: $("column").value, kind: $("kind").value};
  if (request.kind === "rename") request.new_name = $("new-value").value.trim();
  if (request.kind === "type") request.new_type = $("new-value").value.trim();
  if (request.kind === "nullability") request.nullable = $("nullable").value === "true";
  try {
    const job = await api("/api/investigations", {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({request, strategy: $("strategy").value, consent_to_model: $("consent").checked})});
    $("consent").checked = false; activeJob = job.id; await poll(job.id);
  } catch (error) { busy = false; updateSubmit(); showError(error); }
});
$("download").addEventListener("click", () => {
  if (!currentReport) return;
  const url = URL.createObjectURL(new Blob([JSON.stringify(currentReport, null, 2)], {type: "application/json"}));
  const link = element("a"); link.href = url; link.download = "migration-risk-assessment.json"; link.click(); setTimeout(() => URL.revokeObjectURL(url), 1000);
});
connect().catch(showError);
