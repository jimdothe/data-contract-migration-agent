"use strict";

const $ = (id) => document.getElementById(id);
const state = {databases: [], configured: false, activeId: null, job: null, polling: null};

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined && text !== null) node.textContent = String(text);
  if (className) node.className = className;
  return node;
}

function notify(message, error = false) {
  $("notice").textContent = message;
  $("notice").className = "notice" + (error ? " error" : "");
  $("notice").hidden = !message;
}

async function api(path, options = {}) {
  const headers = {"X-DCMA-Client": "1", ...options.headers};
  if ($("token").value) headers.Authorization = "Bearer " + $("token").value;
  if (options.body) headers["Content-Type"] = "application/json";
  const response = await fetch(path, {...options, headers});
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) {
    let message = typeof payload.detail === "string" ? payload.detail : "Request could not be completed.";
    if (response.status === 401) message = "This server requires a token. Open Server authentication in the sidebar, enter DCMA_TOKEN, and reconnect.";
    throw new Error(message);
  }
  return payload;
}

function updateRunButton() {
  const running = Boolean(state.job && ["queued", "running"].includes(state.job.status));
  $("run").disabled = !state.configured || !$("database").value || !$("consent").checked || !$("question").value.trim() || running;
  $("run").replaceChildren(document.createTextNode(running ? "Running…" : "Run question "));
  if (!running) $("run").append(element("span", "↗"));
}

async function initialize() {
  notify("");
  try {
    const data = await api("/api/databases");
    state.databases = data.databases;
    state.configured = data.llm_configured;
    const previous = $("database").value;
    $("database").replaceChildren();
    if (!data.databases.length) $("database").append(new Option("No databases registered", ""));
    for (const db of data.databases) $("database").append(new Option(db.label, db.id));
    if (data.databases.some((db) => db.id === previous)) $("database").value = previous;
    $("setup").hidden = data.databases.length > 0;
    $("database-info").textContent = data.databases.length ? "SQLite · read-only access" : "Register a database to begin.";
    const settings = data.model_settings || {};
    const selectedModel = settings.model ? " · " + settings.model : "";
    if (settings.local_endpoint) {
      $("consent-text").textContent = "I allow the configured local Ollama server to receive this question, evidence, database schema, and selected row values.";
      $("model-status").textContent = data.llm_configured ? "Local Ollama configured" + selectedModel + ". Uses local compute; no hosted API key required. Availability is checked when a run starts." : settings.configuration_error || "Set NLQ_PROVIDER=ollama and configure OLLAMA_MODEL and a loopback OLLAMA_HOST on the server.";
    } else {
      $("consent-text").textContent = "I allow the configured model provider to receive this question, evidence, database schema, and selected row values.";
      $("model-status").textContent = data.llm_configured ? "Model configured" + selectedModel + " · hosted runs may incur provider charges." : settings.configuration_error || "Set NLQ_PROVIDER=ollama for local inference, or OPENAI_MODEL and OPENAI_API_KEY for OpenAI.";
    }
    $("model-status").className = "helper model-status" + (data.llm_configured ? " ready" : "");
    const verification = data.verification_settings || {};
    const retrieval = data.retrieval_settings || {};
    const workflowParts = ["Server workflow: " + (data.workflow || "legacy"), "metadata: " + (data.grounding || "none")];
    workflowParts.push("response: " + (settings.response_mode || "decision"), "thinking: " + (settings.think ? "on" : "off"));
    if (settings.max_request_seconds !== undefined && settings.max_request_seconds !== null) workflowParts.push("request deadline: " + settings.max_request_seconds + "s");
    if (data.workflow === "verified") {
      workflowParts.push((verification.context_mode || "full") + " context", String(verification.candidate_count || 1) + " candidate(s)", "policy: " + (verification.semantic_policy || "enforce"), "value probes: " + String(verification.value_probe_limit ?? 2), "one shared run budget");
    }
    if (retrieval.backend) workflowParts.push("retrieval: " + retrieval.backend);
    $("workflow-status").textContent = workflowParts.join(" · ") + ". Semantic checks are not proof of answer correctness.";
    if (data.setup_error) notify(data.setup_error, true);
    await Promise.all([loadSchema(), loadHistory()]);
  } catch (error) {
    notify(error.message, true);
    $("database").replaceChildren(new Option("Connection unavailable", ""));
    $("model-status").textContent = "Cannot read server configuration.";
  }
  updateRunButton();
}

async function loadSchema() {
  const id = $("database").value;
  $("schema").replaceChildren();
  $("table-count").textContent = "—";
  if (!id) {
    $("schema").append(element("p", "Select a database to inspect its tables.", "muted"));
    return;
  }
  $("schema").append(element("p", "Inspecting database…", "muted"));
  try {
    const data = await api("/api/databases/" + encodeURIComponent(id) + "/schema");
    if ($("database").value !== id) return;
    $("schema").replaceChildren();
    $("table-count").textContent = data.tables.length;
    for (const table of data.tables) {
      const details = element("details");
      details.append(element("summary", table.name));
      const columns = element("ul");
      const description = table.columns;
      for (const column of (Array.isArray(description) ? description : description.columns || [])) {
        const item = element("li");
        item.append(element("span", column.name + (column.primary_key_position || column.primary_key || column.pk ? " · PK" : "")));
        item.append(element("code", column.type || column.data_type || ""));
        columns.append(item);
      }
      details.append(columns);
      $("schema").append(details);
    }
    if (!data.tables.length) $("schema").append(element("p", "No user tables found.", "muted"));
  } catch (error) {
    $("schema").replaceChildren(element("p", error.message, "muted"));
  }
}

async function loadHistory() {
  const data = await api("/api/history");
  $("history").replaceChildren();
  if (!data.queries.length) $("history").append(element("p", "Your local runs will appear here.", "muted empty-history"));
  for (const job of data.queries) {
    const button = element("button", null, "history-item");
    button.type = "button";
    const copy = element("span");
    copy.append(element("span", job.request.request.question, "history-question"));
    copy.append(element("span", job.request.request.database_id + " · " + new Date(job.created * 1000).toLocaleString() + " · " + (job.request.strategy === "agent" ? "agent" : "single-pass"), "history-meta"));
    button.append(copy, element("span", job.status, "status-pill " + job.status));
    button.addEventListener("click", () => openJob(job.id));
    $("history").append(button);
  }
}

function showMetrics(metrics) {
  $("run-metrics").replaceChildren();
  if (!metrics) return;
  const entries = [];
  if (metrics.seconds !== undefined) entries.push([Number(metrics.seconds).toFixed(2) + "s", "elapsed"]);
  if (metrics.tool_calls !== undefined) entries.push([metrics.tool_calls, "tool calls"]);
  if (metrics.input_tokens !== undefined && metrics.output_tokens !== undefined) entries.push([(metrics.input_tokens + metrics.output_tokens).toLocaleString() + (metrics.usage_unavailable_calls ? "+" : ""), metrics.usage_unavailable_calls ? "known text tokens · incomplete usage" : "reported text tokens"]);
  if (metrics.embedding_input_tokens) entries.push([Number(metrics.embedding_input_tokens).toLocaleString() + (metrics.embedding_usage_unavailable_calls ? "+" : ""), "embedding input tokens"]);
  if (metrics.workflow) entries.push([metrics.workflow, "workflow"]);
  if (metrics.model) entries.push([metrics.model, "model"]);
  for (const [value, name] of entries) {
    const metric = element("div", null, "metric");
    metric.append(element("strong", value), document.createTextNode(name));
    $("run-metrics").append(metric);
  }
}

function showExecution(execution) {
  $("results-card").hidden = !execution;
  $("result-table").replaceChildren();
  if (!execution) return;
  const rows = execution.rows || [];
  const columns = execution.columns || [];
  $("row-count").textContent = rows.length + " PREVIEW ROW" + (rows.length === 1 ? "" : "S");
  const table = element("table");
  const header = element("tr");
  for (const column of columns) {
    const th = element("th", typeof column === "string" ? column : column.name);
    th.scope = "col";
    header.append(th);
  }
  const thead = element("thead");
  thead.append(header);
  const body = element("tbody");
  for (const row of rows) {
    const tr = element("tr");
    for (const value of Array.isArray(row) ? row : columns.map((name) => row[name])) {
      const cell = element("td", value === null ? "NULL" : typeof value === "object" ? JSON.stringify(value) : value, value === null ? "null-cell" : "");
      tr.append(cell);
    }
    body.append(tr);
  }
  table.append(thead, body);
  $("result-table").append(table);
  $("truncation").textContent = execution.truncated ? "Preview truncated. Additional rows were not returned to this interface. A preview is not the complete query result." : rows.length ? "Bounded execution preview. Review SQL semantics before relying on this answer." : "The query executed successfully and returned no rows.";
}

function reviewText(value) {
  return value && typeof value === "object" ? JSON.stringify(value, null, 2) : String(value ?? "");
}

function showSemanticReview(metrics, status) {
  const review = metrics && metrics.semantic_review;
  $("semantic-review").hidden = !review || typeof review !== "object";
  $("semantic-issues").replaceChildren();
  $("candidate-summaries").replaceChildren();
  $("semantic-details").textContent = "";
  if (!review || typeof review !== "object") return;
  const selected = review.selected_candidate_id;
  const parts = [status === "abstained" ? "Review needed · no answer accepted" : review.review_required ? "Review requested · selected SQL remains unverified" : "Evidence checks completed · answer remains unverified"];
  if (review.policy) parts.push("policy: " + review.policy);
  if (review.context_mode) parts.push("context: " + review.context_mode);
  if (review.candidates_generated !== undefined) parts.push("candidates generated: " + review.candidates_generated + (review.candidate_count_requested !== undefined ? " / " + review.candidate_count_requested + " requested" : ""));
  if (review.pool_complete === false) parts.push("candidate pool incomplete · shared budget or failure");
  if (selected !== undefined && selected !== null) parts.push("selected candidate: " + selected);
  $("semantic-summary").textContent = parts.join(" · ");
  const issues = Array.isArray(review.issues) ? review.issues : [];
  for (const issue of issues) {
    const item = element("li", null, "semantic-issue");
    if (issue && typeof issue === "object") {
      item.append(element("strong", [issue.severity, issue.code].filter(Boolean).join(" · ") || "Review finding"));
      if (issue.message) item.append(element("p", issue.message));
      const evidence = Object.fromEntries(Object.entries(issue).filter(([key]) => !["code", "severity", "message"].includes(key)));
      if (Object.keys(evidence).length) item.append(element("pre", reviewText(evidence)));
    } else item.append(element("p", reviewText(issue)));
    $("semantic-issues").append(item);
  }
  if (!issues.length) $("semantic-issues").append(element("li", "No issues were reported by these checks. This does not establish semantic correctness.", "muted"));
  for (const candidate of Array.isArray(review.candidates) ? review.candidates : []) {
    const details = element("details", null, "candidate-summary");
    const title = candidate && typeof candidate === "object" ? "Candidate " + String(candidate.id ?? "—") + (candidate.id === selected ? " · selected" : "") + (candidate.status ? " · " + candidate.status : "") : "Candidate details";
    details.append(element("summary", title), element("pre", reviewText(candidate)));
    $("candidate-summaries").append(details);
  }
  $("semantic-details").textContent = JSON.stringify(review, null, 2);
}

function renderJob(job) {
  state.job = job;
  $("run-panel").hidden = false;
  const result = job.result;
  const status = result ? result.status : job.status;
  const hasReview = Boolean(result && result.metrics && result.metrics.semantic_review);
  const needsClarification = Boolean(result && (status === "abstained" || result.metrics?.semantic_review?.review_required === true));
  $("clarify-retry").hidden = !needsClarification;
  $("clarify-guidance").hidden = !needsClarification;
  $("run-status").textContent = status === "completed" ? "Executed · unverified" : status === "abstained" && hasReview ? "Needs review · abstained" : status;
  $("run-status").className = "status-pill " + status;
  $("run-error").textContent = job.error || (result && result.error) || "";
  $("run-error").hidden = !$("run-error").textContent;
  $("sql").textContent = (result && result.sql) || (status === "abstained" ? "No SQL submitted. The agent requested clarification or could not answer safely." : "Waiting for a query…");
  $("copy-sql").disabled = !(result && result.sql);
  $("export").disabled = !result;
  $("explanation").textContent = (result && result.explanation) || "";
  $("explanation").hidden = !$("explanation").textContent;
  $("assumptions").replaceChildren();
  for (const assumption of (result && result.assumptions) || []) $("assumptions").append(element("li", assumption));
  $("assumptions").hidden = !$("assumptions").children.length;
  showMetrics(result && result.metrics);
  showExecution(result && result.execution);
  showSemanticReview(result && result.metrics, status);
  const events = job.events.length ? job.events : (result && result.trace) || [];
  $("event-count").textContent = events.length;
  $("trace").replaceChildren();
  for (const event of events) {
    const item = element("li");
    item.append(element("strong", event.kind.replaceAll("_", " ")));
    if (event.tool) item.append(document.createTextNode(" · " + event.tool));
    if (event.seconds !== undefined) item.append(document.createTextNode(" · " + Number(event.seconds).toFixed(2) + "s"));
    const detail = Object.fromEntries(Object.entries(event).filter(([key]) => !["kind", "sequence", "seconds", "tool"].includes(key)));
    if (Object.keys(detail).length) {
      const disclosure = element("details");
      disclosure.append(element("summary", "Tool details"), element("pre", JSON.stringify(detail, null, 2)));
      item.append(disclosure);
    }
    $("trace").append(item);
  }
  if (!events.length) $("trace").append(element("li", "Queued. Waiting for an execution worker."));
  updateRunButton();
}

function clarifyAndRetry() {
  const job = state.job;
  const result = job && job.result;
  if (!result || !(result.status === "abstained" || result.metrics?.semantic_review?.review_required === true)) return;
  const request = job.request?.request || result.request;
  if (!request || typeof request.question !== "string") return;
  $("question").value = request.question;
  $("evidence").value = request.evidence || "";
  if (job.request?.strategy) $("strategy").value = job.request.strategy;
  const registered = state.databases.some((database) => database.id === request.database_id);
  if (registered) {
    const changed = $("database").value !== request.database_id;
    $("database").value = request.database_id;
    if (changed) loadSchema();
  } else {
    $("database").value = "";
    loadSchema();
  }
  $("consent").checked = false;
  if ($("evidence").parentElement) $("evidence").parentElement.open = true;
  notify("Add the missing business definition or clarify intent, then submit a new run" + (registered ? "" : ". The original database is no longer registered; explicitly select an approved database before retrying."));
  updateRunButton();
  $("evidence").focus();
  $("evidence").setSelectionRange($("evidence").value.length, $("evidence").value.length);
  $("evidence").scrollIntoView({behavior: "smooth", block: "center"});
}

async function poll(id) {
  if (state.activeId !== id) return;
  try {
    const job = await api("/api/queries/" + encodeURIComponent(id));
    if (state.activeId !== id) return;
    renderJob(job);
    if (["queued", "running"].includes(job.status)) state.polling = setTimeout(() => poll(id), 800);
    else await loadHistory();
  } catch (error) {
    notify(error.message + " Refresh the run from history to retry.", true);
    // A connection failure must not masquerade as a completed or failed query.
    $("run-status").textContent = "Connection interrupted";
  }
}

async function openJob(id) {
  if (state.polling) clearTimeout(state.polling);
  state.activeId = id;
  await poll(id);
  if (state.job && state.job.id === id) {
    const request = state.job.request.request;
    $("question").value = request.question;
    $("evidence").value = request.evidence || "";
    $("strategy").value = state.job.request.strategy;
    if (state.databases.some((db) => db.id === request.database_id)) {
      $("database").value = request.database_id;
      await loadSchema();
    }
    $("run-panel").scrollIntoView({behavior: "smooth", block: "start"});
  }
  updateRunButton();
}

$("query-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  if ($("run").disabled) return;
  notify("");
  $("run").disabled = true;
  try {
    const job = await api("/api/queries", {method: "POST", body: JSON.stringify({request: {database_id: $("database").value, question: $("question").value, evidence: $("evidence").value}, strategy: $("strategy").value, consent_to_model: $("consent").checked})});
    if (state.polling) clearTimeout(state.polling);
    state.activeId = job.id;
    renderJob({...job, events: [], result: null, error: null});
    await Promise.all([poll(job.id), loadHistory()]);
  } catch (error) {
    notify(error.message, true);
    updateRunButton();
  }
});
$("database").addEventListener("change", () => {loadSchema(); updateRunButton();});
$("question").addEventListener("input", updateRunButton);
$("consent").addEventListener("change", updateRunButton);
$("reconnect").addEventListener("click", initialize);
$("clarify-retry").addEventListener("click", clarifyAndRetry);
$("refresh-history").addEventListener("click", () => loadHistory().catch((error) => notify(error.message, true)));
$("copy-sql").addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(state.job.result.sql);
    $("copy-sql").textContent = "Copied";
    setTimeout(() => {$("copy-sql").textContent = "Copy SQL";}, 1500);
  } catch {
    notify("Clipboard unavailable. Select and copy the SQL directly.");
  }
});
$("export").addEventListener("click", () => {
  const blob = new Blob([JSON.stringify(state.job, null, 2)], {type: "application/json"});
  const url = URL.createObjectURL(blob);
  const link = element("a");
  link.href = url;
  link.download = "bird-sql-run-" + state.job.id + ".json";
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});
initialize();
