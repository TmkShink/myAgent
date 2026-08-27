const $ = (selector) => document.querySelector(selector);
const state = {
  active: false,
  activeSession: null,
  selectedSession: null,
  workspace: "",
  filePath: ".",
  currentAssistant: null,
  toolCards: [],
  approval: null,
  traeModels: [],
  directoryPath: "",
  directoryParent: null,
};

async function api(path, options = {}) {
  const response = await fetch(path, {
    ...options,
    headers: { "Content-Type": "application/json", "X-Craft-Client": "web", ...(options.headers || {}) },
  });
  const payload = await response.json();
  if (!response.ok) throw new Error(payload.error || `HTTP ${response.status}`);
  return payload;
}

function showToast(message) {
  const toast = $("#toast");
  toast.textContent = message;
  toast.classList.remove("hidden");
  clearTimeout(showToast.timer);
  showToast.timer = setTimeout(() => toast.classList.add("hidden"), 4500);
}

function setActive(active) {
  state.active = active;
  $("#cancel-run").disabled = !active;
  $("#send").disabled = active;
  $("#provider").disabled = active;
  $("#trae-model").disabled = active;
  $("#custom-model").disabled = active;
  $("#run-mode").disabled = active;
  $("#permission").disabled = active;
  $("#reasoning").disabled = active;
  $("#max-turns").disabled = active;
  $("#choose-workspace").disabled = active;
  $("#workspace").disabled = active;
  $("#phase").textContent = active ? "running" : "idle";
}

function showMessages() {
  $("#welcome").classList.add("hidden");
  $("#messages").classList.add("active");
}

function clearConversation() {
  $("#messages").replaceChildren();
  $("#welcome").classList.remove("hidden");
  $("#messages").classList.remove("active");
  state.currentAssistant = null;
  state.toolCards = [];
  state.selectedSession = null;
  $("#session-title").textContent = "新会话";
  $("#run-subtitle").textContent = "准备就绪";
  $("#phase").textContent = "idle";
  $("#metric-turn").textContent = "0";
  $("#metric-input").textContent = "0";
  $("#metric-output").textContent = "0";
  renderPlan([]);
  document.querySelectorAll(".session-item.active").forEach((item) => item.classList.remove("active"));
}

function appendMessage(role, content, streaming = false) {
  showMessages();
  const item = document.createElement("article");
  item.className = `message ${role}${streaming ? " streaming" : ""}`;
  const label = document.createElement("div");
  label.className = "message-label";
  label.textContent = role === "user" ? "You" : "CraftAgent";
  const body = document.createElement("div");
  body.className = "message-content";
  body.textContent = content || "";
  item.append(label, body);
  $("#messages").append(item);
  scrollConversation();
  return item;
}

function appendTool(name, argumentsValue) {
  showMessages();
  const card = document.createElement("article");
  card.className = "tool-card";
  const head = document.createElement("div");
  head.className = "tool-head";
  const title = document.createElement("span");
  title.textContent = `› ${name}`;
  const status = document.createElement("span");
  status.className = "tool-state";
  status.textContent = "RUNNING";
  head.append(title, status);
  const pre = document.createElement("pre");
  pre.textContent = JSON.stringify(argumentsValue || {}, null, 2);
  card.append(head, pre);
  $("#messages").append(card);
  const record = { name, card, status, pre, finished: false };
  state.toolCards.push(record);
  scrollConversation();
  return record;
}

function finishTool(name, success, summary) {
  const record = [...state.toolCards].reverse().find((tool) => tool.name === name && !tool.finished);
  if (!record) return;
  record.finished = true;
  record.status.textContent = success ? "DONE" : "FAILED";
  record.status.classList.add(success ? "ok" : "fail");
  if (summary) record.pre.textContent += `\n\n${summary}`;
}

function appendResult(success, summary, reason) {
  if (state.currentAssistant) state.currentAssistant.classList.remove("streaming");
  const banner = document.createElement("div");
  banner.className = `result-banner${success ? "" : " fail"}`;
  const title = document.createElement("strong");
  title.textContent = success ? "TASK COMPLETED" : "TASK STOPPED";
  const text = document.createElement("span");
  text.textContent = `${summary || "No summary"} · ${reason || "finished"}`;
  banner.append(title, text);
  $("#messages").append(banner);
  scrollConversation();
}

function scrollConversation() {
  const panel = $(".conversation-panel");
  requestAnimationFrame(() => { panel.scrollTop = panel.scrollHeight; });
}

function renderPlan(plan = []) {
  const root = $("#plan");
  root.replaceChildren();
  const completed = plan.filter((item) => item.status === "completed").length;
  $("#plan-count").textContent = `${completed}/${plan.length}`;
  if (!plan.length) {
    const empty = document.createElement("div");
    empty.className = "muted";
    empty.textContent = "Agent 创建计划后会显示在这里。";
    root.append(empty);
    return;
  }
  for (const item of plan) {
    const element = document.createElement("div");
    element.className = `plan-item ${item.status}`;
    element.textContent = item.step;
    if (item.evidence) {
      const evidence = document.createElement("span");
      evidence.className = "plan-evidence";
      evidence.textContent = item.evidence;
      element.append(evidence);
    }
    root.append(element);
  }
}

function renderStatus(status) {
  setActive(Boolean(status.active));
  $("#phase").textContent = status.phase || (status.active ? "running" : "idle");
  $("#metric-turn").textContent = status.turn || 0;
  $("#metric-input").textContent = compactNumber(status.input_tokens || 0);
  $("#metric-output").textContent = compactNumber(status.output_tokens || 0);
  renderPlan(status.plan || []);
  if (status.session_id) state.activeSession = status.session_id;
}

function compactNumber(value) {
  return value >= 1000 ? `${(value / 1000).toFixed(value >= 10000 ? 0 : 1)}k` : String(value);
}

async function refreshSessions() {
  const { sessions } = await api("/api/sessions");
  const root = $("#sessions");
  root.replaceChildren();
  if (!sessions.length) {
    const empty = document.createElement("div");
    empty.className = "muted";
    empty.textContent = "还没有会话。";
    root.append(empty);
    return;
  }
  for (const session of sessions) {
    const button = document.createElement("button");
    button.className = `session-item${state.selectedSession === session.session_id ? " active" : ""}`;
    const title = document.createElement("strong");
    title.textContent = session.summary || session.session_id.slice(0, 12);
    const meta = document.createElement("span");
    const phase = document.createElement("em");
    phase.textContent = session.phase;
    phase.style.fontStyle = "normal";
    const time = document.createElement("time");
    time.textContent = new Date(session.updated_at).toLocaleDateString(undefined, { month: "short", day: "numeric" });
    meta.append(phase, time);
    button.append(title, meta);
    button.addEventListener("click", () => loadSession(session.session_id));
    root.append(button);
  }
}

async function loadSession(sessionId) {
  if (state.active && sessionId !== state.activeSession) {
    showToast("当前任务运行中，请先停止后再切换会话。");
    return;
  }
  const { session } = await api(`/api/sessions/${encodeURIComponent(sessionId)}`);
  state.selectedSession = sessionId;
  state.currentAssistant = null;
  state.toolCards = [];
  $("#messages").replaceChildren();
  showMessages();
  $("#session-title").textContent = session.current_task || session.summary || sessionId.slice(0, 12);
  $("#run-subtitle").textContent = `${session.provider || "provider"} · ${session.model || "model"}`;
  if (session.provider) $("#provider").value = session.provider;
  if (session.permission_mode) $("#permission").value = session.permission_mode;
  if (session.run_mode) $("#run-mode").value = session.run_mode;
  updateModelOptions(session.model || null);
  $("#phase").textContent = session.phase;
  $("#metric-turn").textContent = session.turn;
  $("#metric-input").textContent = compactNumber(session.input_tokens);
  $("#metric-output").textContent = compactNumber(session.output_tokens);
  renderPlan(session.plan);
  for (const item of session.timeline || []) {
    if (item.type === "message" && item.content) appendMessage(item.role, item.content);
    else if (item.type === "tool_started") appendTool(item.name, item.arguments);
    else if (item.type === "tool_finished") finishTool(item.name, item.success, item.summary);
  }
  if (session.summary) appendResult(session.phase === "done", session.summary, session.phase);
  await refreshSessions();
}

async function loadFiles(path = ".") {
  const payload = await api(`/api/files?path=${encodeURIComponent(path)}`);
  state.filePath = payload.path;
  const root = $("#files");
  root.replaceChildren();
  for (const item of payload.items) {
    const button = document.createElement("button");
    button.className = `file-item${item.directory ? " directory" : ""}`;
    const icon = document.createElement("span");
    icon.className = "file-icon";
    icon.textContent = item.directory ? "▸" : "·";
    const name = document.createElement("span");
    name.textContent = item.name;
    button.append(icon, name);
    if (item.directory) button.addEventListener("click", () => loadFiles(item.path));
    root.append(button);
  }
}

function parentPath(path) {
  if (!path || path === ".") return ".";
  const parts = path.split("/").filter(Boolean);
  parts.pop();
  return parts.join("/") || ".";
}

async function loadDirectories(path = "") {
  const payload = await api(`/api/directories?path=${encodeURIComponent(path)}`);
  state.directoryPath = payload.path;
  state.directoryParent = payload.parent;
  $("#workspace-path-input").value = payload.path;
  $("#directory-parent").disabled = !payload.parent;
  const root = $("#directory-list");
  root.replaceChildren();
  if (!payload.directories.length) {
    const empty = document.createElement("div");
    empty.className = "muted";
    empty.textContent = "这个目录下没有可访问的子文件夹。";
    root.append(empty);
    return;
  }
  for (const directory of payload.directories) {
    const button = document.createElement("button");
    button.className = "directory-item";
    const icon = document.createElement("span");
    icon.textContent = "▸";
    const name = document.createElement("span");
    name.textContent = directory.name;
    button.append(icon, name);
    button.addEventListener("click", () => loadDirectories(directory.path).catch((error) => showToast(error.message)));
    root.append(button);
  }
}

async function openWorkspacePicker() {
  if (state.active) {
    showToast("请先停止当前任务，再切换工作区。");
    return;
  }
  $("#workspace-modal").classList.remove("hidden");
  try {
    await loadDirectories(state.workspace);
  } catch (error) {
    showToast(error.message);
  }
}

async function activateWorkspace(workspace) {
  if (!workspace || workspace === state.workspace) return;
  state.workspace = workspace;
  state.filePath = ".";
  state.activeSession = null;
  $("#workspace").textContent = workspace;
  $("#workspace").title = `切换工作区 · ${workspace}`;
  clearConversation();
  await Promise.all([refreshSessions(), loadFiles(".")]);
}

async function confirmWorkspace() {
  const path = $("#workspace-path-input").value.trim() || state.directoryPath;
  const result = await api("/api/workspace", { method: "POST", body: JSON.stringify({ path }) });
  $("#workspace-modal").classList.add("hidden");
  await activateWorkspace(result.workspace);
  showToast(`工作区已切换到 ${result.workspace}`);
}

function selectedModel() {
  return $("#provider").value === "trae" ? $("#trae-model").value : $("#custom-model").value.trim();
}

function updateModelOptions(preferredModel = null) {
  const traeSelect = $("#trae-model");
  const customInput = $("#custom-model");
  const isTrae = $("#provider").value === "trae";
  traeSelect.classList.toggle("hidden", !isTrae);
  customInput.classList.toggle("hidden", isTrae);
  if (isTrae) {
    const previous = preferredModel || traeSelect.value;
    traeSelect.replaceChildren();
    for (const item of state.traeModels) {
      const option = document.createElement("option");
      option.value = item.model;
      const context = item.context_window ? `${Math.round(item.context_window / 1000)}k` : "?";
      option.textContent = `${item.model} · ${context}`;
      traeSelect.append(option);
    }
    const fallback = state.traeModels.some((item) => item.model === "DeepSeek-V4-Flash")
      ? "DeepSeek-V4-Flash"
      : (state.traeModels[0]?.model || "");
    traeSelect.value = state.traeModels.some((item) => item.model === previous) ? previous : fallback;
  } else {
    customInput.value = preferredModel || customInput.value || "gpt-4.1-mini";
  }
}

function handleEvent(event) {
  const { type, data } = event;
  if (type === "run_started") {
    state.activeSession = data.session_id;
    state.selectedSession = data.session_id;
    setActive(true);
    showMessages();
    $("#session-title").textContent = data.task || "继续会话";
    $("#run-subtitle").textContent = `${data.provider} · ${data.model}`;
    $("#phase").textContent = "starting";
  } else if (type === "model_delta") {
    if (!state.currentAssistant || !state.currentAssistant.classList.contains("streaming")) {
      state.currentAssistant = appendMessage("assistant", "", true);
    }
    state.currentAssistant.querySelector(".message-content").textContent += data.text;
    scrollConversation();
  } else if (type === "tool_started") {
    if (state.currentAssistant) state.currentAssistant.classList.remove("streaming");
    state.currentAssistant = null;
    appendTool(data.name, data.arguments);
  } else if (type === "tool_finished") {
    finishTool(data.name, data.success, data.summary);
  } else if (type === "approval_requested") {
    state.approval = data.approval_id;
    $("#approval-tool").textContent = data.tool;
    $("#approval-reason").textContent = data.reason;
    $("#approval-modal").classList.remove("hidden");
  } else if (type === "approval_resolved") {
    if (state.approval === data.approval_id) $("#approval-modal").classList.add("hidden");
  } else if (type === "run_finished") {
    setActive(false);
    state.currentAssistant?.classList.remove("streaming");
    appendResult(data.success, data.summary, data.reason);
    renderStatus({ ...data.state, active: false, session_id: data.session_id });
    refreshSessions().catch((error) => showToast(error.message));
  } else if (type === "run_failed") {
    setActive(false);
    appendResult(false, data.error, "runtime_error");
    showToast(data.error);
  } else if (type === "workspace_changed") {
    activateWorkspace(data.workspace).catch((error) => showToast(error.message));
  }
}

async function resolveApproval(approved) {
  if (!state.approval) return;
  try {
    await api(`/api/approvals/${encodeURIComponent(state.approval)}`, { method: "POST", body: JSON.stringify({ approved }) });
  } catch (error) {
    showToast(error.message);
  } finally {
    state.approval = null;
    $("#approval-modal").classList.add("hidden");
  }
}

async function submitTask(event) {
  event.preventDefault();
  const task = $("#task").value.trim();
  if (!task || state.active) return;
  if (!state.selectedSession) clearConversation();
  appendMessage("user", task);
  $("#task").value = "";
  resizeTextarea();
  try {
    const payload = {
      task,
      provider: $("#provider").value,
      model: selectedModel(),
      run_mode: $("#run-mode").value,
      permission_mode: $("#permission").value,
      reasoning_effort: $("#reasoning").value || null,
      max_turns: Number($("#max-turns").value),
      trace: true,
      session_id: state.selectedSession || null,
    };
    const result = await api("/api/runs", { method: "POST", body: JSON.stringify(payload) });
    state.activeSession = result.session_id;
    state.selectedSession = result.session_id;
    setActive(true);
  } catch (error) {
    setActive(false);
    appendResult(false, error.message, "request_error");
    showToast(error.message);
  }
}

function resizeTextarea() {
  const textarea = $("#task");
  textarea.style.height = "auto";
  textarea.style.height = `${Math.min(textarea.scrollHeight, 160)}px`;
}

async function bootstrap() {
  try {
    const data = await api("/api/bootstrap");
    state.workspace = data.workspace;
    state.traeModels = data.trae_models || [];
    $("#workspace").textContent = data.workspace;
    $("#workspace").title = `切换工作区 · ${data.workspace}`;
    $("#provider").value = data.defaults.provider || "trae";
    updateModelOptions(data.defaults.model || null);
    renderStatus(data.status);
    await Promise.all([refreshSessions(), loadFiles(".")]);
  } catch (error) {
    showToast(error.message);
  }

  const stream = new EventSource("/api/events");
  stream.onopen = () => $("#connection-dot").classList.add("live");
  stream.onerror = () => $("#connection-dot").classList.remove("live");
  stream.onmessage = (message) => {
    try { handleEvent(JSON.parse(message.data)); } catch (error) { console.error(error); }
  };

  setInterval(async () => {
    try {
      const status = await api("/api/status");
      if (status.active || !state.selectedSession) renderStatus(status);
    } catch (_) { /* SSE reconnect handles it */ }
  }, 2500);
}

$("#composer").addEventListener("submit", submitTask);
$("#task").addEventListener("input", resizeTextarea);
$("#task").addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    $("#composer").requestSubmit();
  }
});
$("#provider").addEventListener("change", () => updateModelOptions());
$("#new-session").addEventListener("click", () => { if (!state.active) clearConversation(); });
$("#refresh-sessions").addEventListener("click", () => refreshSessions().catch((error) => showToast(error.message)));
$("#files-up").addEventListener("click", () => loadFiles(parentPath(state.filePath)).catch((error) => showToast(error.message)));
$("#choose-workspace").addEventListener("click", openWorkspacePicker);
$("#workspace").addEventListener("click", openWorkspacePicker);
$("#cancel-workspace").addEventListener("click", () => $("#workspace-modal").classList.add("hidden"));
$("#directory-home").addEventListener("click", () => loadDirectories("").catch((error) => showToast(error.message)));
$("#directory-parent").addEventListener("click", () => {
  if (state.directoryParent) loadDirectories(state.directoryParent).catch((error) => showToast(error.message));
});
$("#workspace-path-form").addEventListener("submit", (event) => {
  event.preventDefault();
  loadDirectories($("#workspace-path-input").value.trim()).catch((error) => showToast(error.message));
});
$("#confirm-workspace").addEventListener("click", () => confirmWorkspace().catch((error) => showToast(error.message)));
$("#cancel-run").addEventListener("click", async () => {
  try { await api("/api/cancel", { method: "POST", body: "{}" }); } catch (error) { showToast(error.message); }
});
$("#allow-approval").addEventListener("click", () => resolveApproval(true));
$("#deny-approval").addEventListener("click", () => resolveApproval(false));
document.querySelectorAll("[data-prompt]").forEach((button) => button.addEventListener("click", () => {
  $("#task").value = button.dataset.prompt;
  resizeTextarea();
  $("#task").focus();
}));

bootstrap();
