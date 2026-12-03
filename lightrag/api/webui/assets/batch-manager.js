(function () {
  "use strict";

  const config = window.__LIGHTRAG_CONFIG__ || {};
  const prefix = config.apiPrefix || "";
  const tokenKey = "LIGHTRAG-API-TOKEN";
  const stateLabels = {
    ready: "就绪（常驻）",
    running: "运行中",
    starting: "启动中",
    stopping: "停止中",
    stopped: "已停止",
    unprovisioned: "未启动",
    failed: "失败",
    stale: "配置待重启",
  };

  const $ = (id) => document.getElementById(id);
  const cards = $("batches");
  const message = $("message");
  const refreshButton = $("refresh");
  let busy = false;
  let refreshTimer;


  function headers() {
    const token = localStorage.getItem(tokenKey);
    return {
      "Content-Type": "application/json",
      ...(token ? { Authorization: `Bearer ${token}` } : {}),
    };
  }

  async function request(path, method = "GET", body) {
    const response = await fetch(`${prefix}/data-batches${path}`, {
      method,
      headers: headers(),
      body: body === undefined ? undefined : JSON.stringify(body),
    });
    if (!response.ok) {
      const body = await response.json().catch(() => null);
      throw new Error(`${response.status}: ${Array.isArray(body?.detail)
        ? body.detail.map((issue) => (issue.loc || []).join(".") + ": " + issue.msg).join(" | ")
        : typeof body?.detail === "object" && body.detail
          ? JSON.stringify(body.detail)
          : body?.detail || response.statusText}`);
    }
    const newToken = response.headers.get("X-New-Token");
    if (newToken) localStorage.setItem(tokenKey, newToken);
    return response.json();
  }

  function showMessage(text, isError = false) {
    message.hidden = !text;
    message.textContent = text || "";
    message.className = isError ? "message error" : "message";
  }

  function stateOf(runtime) {
    return runtime.configuration_stale ? "stale" : runtime.state || "unprovisioned";
  }

  function stateText(state) {
    return stateLabels[state] || state;
  }

  function escapeHtml(value) {
    return String(value ?? "").replace(/[&<>"']/g, (char) => ({
      "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
    }[char]));
  }

  function card(batch, runtime) {
    const state = stateOf(runtime);
    const active = runtime.active_revision || batch.active || "-";
    const runtimeRevision = runtime.config_revision_id || "-";
    const disabled = busy || ["starting", "stopping"].includes(runtime.state);
    const startDisabled = disabled || !["stopped", "unprovisioned", "failed"].includes(runtime.state);
    const stopDisabled = disabled || ["stopped", "unprovisioned"].includes(runtime.state);
    const restartDisabled = disabled || runtime.state === "unprovisioned";
    return `<article class="card" data-batch="${escapeHtml(batch.id)}">
      <div class="card-head"><div><h2>${escapeHtml(batch.name || batch.workspace || batch.id)}</h2><div class="id">${escapeHtml(batch.id)}</div></div><span class="state ${escapeHtml(state)}">${escapeHtml(stateText(state))}</span></div>
      <div class="meta"><div>运行时版本<strong>${escapeHtml(runtimeRevision)}</strong></div><div>当前配置<strong>${escapeHtml(active)}</strong></div></div>
      ${runtime.configuration_stale ? '<p class="hint" style="color:#b91c1c">运行时仍使用旧配置，重启后才会加载当前配置。</p>' : ""}
      <div class="actions">
        <button data-action="start" ${startDisabled ? "disabled" : ""}>启动</button>
        <button data-action="stop" class="danger" ${stopDisabled ? "disabled" : ""}>停止</button>
        <button data-action="restart" class="primary" ${restartDisabled ? "disabled" : ""}>重启</button>
        <button data-action="configuration">进入配置</button>
        <button data-action="topics" ${!["ready", "running"].includes(runtime.state) ? "disabled" : ""}>讨论整理</button>
      </div>
    </article>`;
  }

  async function load() {
    if (busy) return;
    try {
      const list = await request("");
      const items = await Promise.all(list.items.map(async (batch) => [batch, await request(`/${encodeURIComponent(batch.id)}/runtime`)]));
      cards.innerHTML = items.length ? items.map(([batch, runtime]) => card(batch, runtime)).join("") : '<div class="empty">暂无可管理批次</div>';
      $("last-refresh").textContent = `最近刷新：${new Date().toLocaleTimeString()}`;
      showMessage("");
      bindActions();
    } catch (error) {
      showMessage(String(error), true);
    }
  }

  async function waitUntilStopped(batchId) {
    const deadline = Date.now() + 60000;
    while (Date.now() < deadline) {
      const runtime = await request(`/${encodeURIComponent(batchId)}/runtime`);
      if (["stopped", "unprovisioned", "failed"].includes(runtime.state)) return runtime;
      await new Promise((resolve) => setTimeout(resolve, 1000));
    }
    throw new Error("停止运行时超时，请刷新状态后再操作");
  }

  async function runAction(batchId, action) {
    if (busy) return;
    busy = true;
    refreshButton.disabled = true;
    try {
      const encoded = encodeURIComponent(batchId);
      if (action === "topics") {
        window.location.href = `${prefix}/webui/?tab=topics&corpusBatch=${encoded}#/`;
        return;
      }
      if (action === "configuration") {
        window.location.href = `${prefix}/batch-settings/configuration/${encoded}/`;
        return;
      }
      if (action === "stop") {
        if (!window.confirm("停止批次运行时不会删除索引或文档数据，确定继续吗？")) return;
        await request(`/${encoded}/runtime/stop`, "POST");
      } else if (action === "start") {
        await request(`/${encoded}/runtime/start`, "POST");
      } else if (action === "restart") {
        if (!window.confirm("重启会先停止旧进程，再按当前配置启动。不会删除索引或文档数据，确定继续吗？")) return;
        await request(`/${encoded}/runtime/stop`, "POST");
        await waitUntilStopped(batchId);
        await request(`/${encoded}/runtime/start`, "POST");
      }
      await load();
    } catch (error) {
      showMessage(String(error), true);
    } finally {
      busy = false;
      refreshButton.disabled = false;
      await load();
    }
  }

  function bindActions() {
    cards.querySelectorAll("[data-action]").forEach((button) => {
      button.addEventListener("click", () => runAction(button.closest("[data-batch]").dataset.batch, button.dataset.action));
    });
  }

  async function loadModels() {
    const button = $("create-submit");
    button.disabled = true;
    try {
      const options = await request("/model-options");
      const embeddingLocations = {
        "workspace-embedding-v1": "H200",
        "windows-embedding-v1": "5060",
      };
      const rerankerLocations = { "": "H200", "windows-reranker-v1": "5060" };
      $("embedding-choice").replaceChildren(...options.embedding.map((option) =>
        new Option([option.model, `${option.dimensions} 维`, embeddingLocations[option.id]].filter(Boolean).join(" · "),
          option.id, option.default, option.default)));
      $("reranker-choice").replaceChildren(...options.reranker.map((option) =>
        new Option([option.model, rerankerLocations[option.id]].filter(Boolean).join(" · "), option.id)));
      button.disabled = options.embedding.length === 0;
      $("create-message").textContent = "";
    } catch (error) {
      $("create-message").textContent = String(error);
    }
  }

  let createAttempt;
  $("create-batch").addEventListener("submit", async (event) => {
    event.preventDefault();
    const button = $("create-submit");
    const name = $("batch-name").value.trim();
    const embedding = $("embedding-choice").value;
    const reranker = $("reranker-choice").value;
    if (!name || !embedding || button.disabled) return;
    const payload = { name, embedding_profile: embedding, ...(reranker ? { reranker_profile: reranker } : {}) };
    const fingerprint = JSON.stringify(payload);
    if (createAttempt?.fingerprint !== fingerprint) {
      const random = Array.from(crypto.getRandomValues(new Uint8Array(16)),
        (byte) => byte.toString(16).padStart(2, "0")).join("");
      createAttempt = { fingerprint, id: `batch-${random}` };
    }
    button.disabled = true;
    try {
      await request("", "POST", { ...payload, request_id: createAttempt.id });
      createAttempt = undefined;
      $("batch-name").value = "";
      $("create-message").textContent = "批次已创建";
      await load();
    } catch (error) {
      $("create-message").textContent = String(error);
    } finally {
      button.disabled = false;
    }
  });

  refreshButton.addEventListener("click", load);
  load();
  loadModels();
  refreshTimer = window.setInterval(load, 5000);
  window.addEventListener("beforeunload", () => window.clearInterval(refreshTimer));
})();
