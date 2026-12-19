"use strict";

const state = {
  bootstrap: null,
  screen: 1,
  source: "image",
  chartRows: [],
  chartLoaded: false,
  chartTitle: "",
  rawSourceText: "",
  imageFile: null,
  imageUrl: "",
  recognizing: false,
  analyzing: false,
  hasResult: false,
  lastSearchHits: [],
};

function $(id) {
  return document.getElementById(id);
}

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function renderSimpleMarkdown(md) {
  const safe = escapeHtml(md || "");
  const lines = safe.split(/\r?\n/);
  let html = "";
  let inTable = false;
  let inList = false;

  const inlineFmt = (s) =>
    s
      .replace(/`([^`]+)`/g, "<code>$1</code>")
      .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
      .replace(/(⟦[^⟧]+⟧)/g, "<code>$1</code>");

  for (const rawLine of lines) {
    const line = rawLine.trimEnd();
    if (line.startsWith("|") && line.endsWith("|")) {
      if (inList) {
        html += "</ul>";
        inList = false;
      }
      const cells = line.slice(1, -1).split("|").map((c) => c.trim());
      if (cells.every((c) => /^:?-+:?$/.test(c))) continue;
      if (!inTable) {
        html += "<table><thead><tr>" + cells.map((c) => `<th>${inlineFmt(c)}</th>`).join("") + "</tr></thead><tbody>";
        inTable = true;
      } else {
        html += "<tr>" + cells.map((c) => `<td>${inlineFmt(c)}</td>`).join("") + "</tr>";
      }
      continue;
    }
    if (inTable) {
      html += "</tbody></table>";
      inTable = false;
    }

    if (/^###\s+/.test(line)) {
      if (inList) { html += "</ul>"; inList = false; }
      html += `<h3>${inlineFmt(line.replace(/^###\s+/, ""))}</h3>`;
    } else if (/^##\s+/.test(line)) {
      if (inList) { html += "</ul>"; inList = false; }
      html += `<h2>${inlineFmt(line.replace(/^##\s+/, ""))}</h2>`;
    } else if (/^#\s+/.test(line)) {
      if (inList) { html += "</ul>"; inList = false; }
      html += `<h1>${inlineFmt(line.replace(/^#\s+/, ""))}</h1>`;
    } else if (/^[-*]\s+/.test(line)) {
      if (!inList) { html += "<ul>"; inList = true; }
      html += `<li>${inlineFmt(line.replace(/^[-*]\s+/, ""))}</li>`;
    } else if (!line.trim()) {
      if (inList) { html += "</ul>"; inList = false; }
      html += "<br/>";
    } else {
      if (inList) { html += "</ul>"; inList = false; }
      html += `<p style="margin:4px 0">${inlineFmt(line)}</p>`;
    }
  }
  if (inList) html += "</ul>";
  if (inTable) html += "</tbody></table>";
  return html;
}

function showToast(msg, kind = "ok") {
  const box = $("toast-container");
  const el = document.createElement("div");
  el.className = `toast ${kind}`;
  el.textContent = msg;
  box.appendChild(el);
  setTimeout(() => el.remove(), 3600);
}

// 每個瀏覽器一組隨機訪客 ID：公開網頁版用來區分「我的紀錄」，本機版不影響
const VISITOR_ID = (() => {
  const make = () =>
    (crypto.randomUUID ? crypto.randomUUID() : `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 12)}`);
  try {
    let id = localStorage.getItem("liuyao_visitor_id");
    if (!id || !/^[A-Za-z0-9-]{8,64}$/.test(id)) {
      id = make();
      localStorage.setItem("liuyao_visitor_id", id);
    }
    return id;
  } catch {
    return make(); // 無法使用 localStorage 時，本次分頁內有效
  }
})();

async function apiJson(url, options = {}) {
  const res = await fetch(url, {
    ...options,
    headers: { "Content-Type": "application/json", "X-Visitor-Id": VISITOR_ID, ...(options.headers || {}) },
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data.detail || data.message || `HTTP ${res.status}`);
  }
  return data;
}

function saveUiPref(key, val) {
  try { localStorage.setItem(`liuyao_${key}`, JSON.stringify(val)); } catch {}
}

function loadUiPref(key, fallback) {
  try {
    const raw = localStorage.getItem(`liuyao_${key}`);
    return raw !== null ? JSON.parse(raw) : fallback;
  } catch {
    return fallback;
  }
}

function switchTab(tabId) {
  document.querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b.dataset.tab === tabId));
  document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === tabId));
  saveUiPref("active_tab", tabId);
}

function renderQuotesTable(cval, evidence) {
  const tbody = $("quotes-tbody");
  tbody.innerHTML = "";
  const rows = [];
  if (cval && cval.matched_references && cval.matched_references.length) {
    for (const m of cval.matched_references) {
      rows.push([m.chunk_id, m.reference, m.verified_literal ? "逐字吻合" : "待核查", m.quote]);
    }
  } else if (evidence && evidence.length) {
    for (const ev of evidence) {
      rows.push([ev.chunk_id, ev.reference, ev.source_category, ev.quote || ev.text.slice(0, 260)]);
    }
  }
  if (!rows.length) {
    tbody.innerHTML = '<tr><td colspan="4" class="muted-placeholder">本次無引用教材片段。</td></tr>';
    return;
  }
  for (const r of rows) {
    const tr = document.createElement("tr");
    tr.innerHTML = `<td><code>${escapeHtml(r[0])}</code></td><td>${escapeHtml(r[1])}</td><td>${escapeHtml(r[2])}</td><td>${escapeHtml(r[3])}</td>`;
    tbody.appendChild(tr);
  }
}

function renderSteps(ruleNotes, confusable, steps) {
  const box = $("steps-container");
  box.innerHTML = "";
  if ((ruleNotes && ruleNotes.length) || (confusable && confusable.length)) {
    const div = document.createElement("div");
    div.className = "step-card";
    div.innerHTML = `<div class="step-header">Tool｜確定性規則與形近字檢查</div><pre class="verbatim-box">${escapeHtml([...(ruleNotes || []), ...(confusable || [])].join("\n"))}</pre>`;
    box.appendChild(div);
  }
  for (const st of steps || []) {
    const div = document.createElement("div");
    div.className = "step-card";
    div.innerHTML = `
      <div class="step-header">${escapeHtml(st.stage)}｜${escapeHtml(st.role)}（${st.elapsed_sec}s / LLM ${st.llm_calls} 次）</div>
      <div class="hint-text mb-xs">${escapeHtml(st.summary)}</div>
      <div class="markdown-body">${renderSimpleMarkdown(st.content)}</div>
    `;
    box.appendChild(div);
  }
}

// ───────────── 問卦解讀：四步驟引導流程 ─────────────

// AI 讀圖最常出錯、一定要人工對照的欄位
const MUST_CHECK_FIELDS = ["卦名", "卦宮", "世應", "動爻"];
const FIELD_HINTS = {
  動爻: "畫 X 或 O 的那一爻，由下往上數（最下面是初爻）",
  世應: "標「世」「應」的兩爻，由下往上數",
  卦名: "例：天火同人 之 乾為天",
  卦宮: "例：離宮",
  日干支: "例：甲子",
  月建: "例：寅月",
  旬空標示: "例：戌亥",
  伏神: "例：財 卯木（伏於二爻下）",
};

function setSource(src) {
  state.source = src;
  document.querySelectorAll("#box-chart .choice").forEach((b) => {
    const on = b.dataset.src === src;
    b.classList.toggle("active", on);
    b.setAttribute("aria-checked", on ? "true" : "false");
  });
  $("src-image").hidden = src !== "image";
  $("src-text").hidden = src !== "text";
  $("src-none").hidden = src !== "none";
  if (src === "none") clearChart();
  updateUI();
}

function pendingRows() {
  return state.chartRows.filter((r) => r[2] === "待確認");
}

function clearChart() {
  state.chartRows = [];
  state.chartLoaded = false;
  state.chartTitle = "";
  state.rawSourceText = "";
  renderReview();
}

function loadChart(chart, { fromImage = false } = {}) {
  state.chartTitle = chart.title || "";
  state.rawSourceText = chart.raw_source_text || "";
  const uncertain = new Set(chart.uncertain_fields || []);
  const rows = [];
  for (const [k, v] of Object.entries(chart.visible_fields || {})) {
    let val = v == null ? "" : String(v);
    let st = uncertain.has(k) || val.includes("待確認") ? "待確認" : "可見";
    if (val.trim() === "待確認") val = "";
    if (fromImage && MUST_CHECK_FIELDS.includes(k)) st = "待確認";
    rows.push([k, val, st]);
  }
  for (const k of uncertain) {
    if (!rows.some((r) => r[0] === k)) rows.push([k, "", "待確認"]);
  }
  state.chartRows = rows;
  state.chartLoaded = rows.length > 0;
  renderReview();
}

function renderReview() {
  const box = $("box-review");
  box.hidden = !state.chartLoaded;
  const list = $("review-list");
  list.innerHTML = "";

  const img = $("review-img");
  img.hidden = !(state.imageUrl && state.source === "image");
  if (!img.hidden) img.src = state.imageUrl;

  state.chartRows.forEach((row, idx) => {
    const need = row[2] === "待確認";
    const div = document.createElement("div");
    div.className = `rv-row ${need ? "need" : "ok"}`;
    const hint = FIELD_HINTS[row[0]] || "";
    div.innerHTML = `
      <input class="rv-chk" type="checkbox" data-chk="${idx}" ${need ? "" : "checked"}
        aria-label="${escapeHtml(row[0] || "此欄")} 正確" title="正確就打勾" />
      <input class="rv-name" type="text" data-idx="${idx}" data-col="0" value="${escapeHtml(row[0])}" aria-label="欄位名稱" />
      <input class="rv-val" type="text" data-idx="${idx}" data-col="1" value="${escapeHtml(row[1])}"
        placeholder="${escapeHtml(hint || "照截圖填寫，沒有就留空")}" aria-label="${escapeHtml(row[0])} 的值" />
      <button type="button" class="btn btn-xs btn-ghost" data-del="${idx}" title="刪除這欄" aria-label="刪除 ${escapeHtml(row[0])}">×</button>
    `;
    list.appendChild(div);
  });

  list.querySelectorAll("input.rv-chk").forEach((el) => {
    el.addEventListener("change", () => {
      state.chartRows[Number(el.dataset.chk)][2] = el.checked ? "可見" : "待確認";
      el.closest(".rv-row").className = `rv-row ${el.checked ? "ok" : "need"}`;
      updateHitlBanner();
      updateUI();
    });
  });

  list.querySelectorAll("input.rv-name, input.rv-val").forEach((el) => {
    el.addEventListener("input", (e) => {
      const i = Number(e.target.dataset.idx);
      state.chartRows[i][Number(e.target.dataset.col)] = e.target.value;
    });
    el.addEventListener("change", (e) => {
      const i = Number(e.target.dataset.idx);
      // 使用者親手改過值 = 已人工確認（不重繪，避免 Tab 後焦點跑掉）
      if (Number(e.target.dataset.col) === 1) {
        state.chartRows[i][2] = "可見";
        const rowEl = e.target.closest(".rv-row");
        rowEl.className = "rv-row ok";
        rowEl.querySelector(".rv-chk").checked = true;
      }
      updateHitlBanner();
      updateUI();
    });
  });
  list.querySelectorAll("button[data-del]").forEach((b) => {
    b.addEventListener("click", () => {
      state.chartRows.splice(Number(b.dataset.del), 1);
      if (!state.chartRows.length) state.chartLoaded = false;
      renderReview();
    });
  });

  updateHitlBanner();
  updateUI();
}

function updateHitlBanner() {
  const banner = $("hitl-banner");
  const pend = pendingRows();
  $("chk-confirmed").checked = state.chartLoaded && pend.length === 0;
  // 核對視窗底部
  const q = $("q-input").value.trim();
  const go = $("btn-rd-go");
  go.disabled = pend.length > 0;
  go.textContent = pend.length
    ? `還有 ${pend.length} 項沒打勾`
    : q ? "確認無誤，開始解讀" : "確認卦盤（接著寫問題）";
  $("rd-count").textContent = `${state.chartRows.length - pend.length} / ${state.chartRows.length} 項已確認`;

  if (!state.chartLoaded) return;
  if (pend.length) {
    banner.className = "banner banner-warn";
    banner.innerHTML = `還有 <strong>${pend.length} 項</strong>沒確認，按下面的按鈕打開核對視窗。`;
    $("btn-open-review").textContent = "打開核對視窗";
  } else {
    banner.className = "banner banner-ok";
    banner.textContent = `卦盤已確認 ✓（${state.chartRows.length} 項）`;
    $("btn-open-review").textContent = "再看一次／修改";
  }
}

function openReview() {
  if (!state.chartLoaded) return;
  const dlg = $("review-dialog");
  if (!dlg.open) dlg.showModal();
  updateUI();
  // 焦點放在第一個還沒打勾的欄位
  const firstNeed = dlg.querySelector(".rv-row.need .rv-val");
  (firstNeed || $("btn-rd-go")).focus();
}

function closeReview() {
  const dlg = $("review-dialog");
  if (dlg.open) dlg.close();
}

function confirmReviewAndGo() {
  if (pendingRows().length) return;
  closeReview();
  if (!$("q-input").value.trim()) {
    showScreen(1);
    showToast("卦盤已確認，請寫下你的問題", "ok");
    return;
  }
  runAnalyze();
}

function handlePaste(e) {
  if (!$("tab-analyze").classList.contains("active")) return;
  const items = [...(e.clipboardData?.items || [])];
  const imgItem = items.find((it) => it.kind === "file" && it.type.startsWith("image/"));
  if (!imgItem) return; // 一般文字照常貼上
  e.preventDefault();
  const file = imgItem.getAsFile();
  if (!file) return;
  if (state.analyzing) return;
  if (state.screen !== 2) showScreen(2);
  setSource("image");
  setImage(new File([file], file.name || "pasted.png", { type: file.type }));
  showToast("已貼上截圖，正在讀取…", "ok");
}

function buildChartPayload() {
  if (!state.chartLoaded || state.source === "none") return null;
  const visible = {};
  const uncertain = [];
  for (const [kRaw, vRaw, st] of state.chartRows) {
    const k = String(kRaw || "").trim();
    const v = String(vRaw || "").trim();
    if (!k) continue;
    if (st === "待確認") uncertain.push(k);
    if (v) visible[k] = v;
  }
  if (!Object.keys(visible).length && !uncertain.length) return null;
  return {
    title: state.chartTitle || "使用者核對排盤",
    visible_fields: visible,
    uncertain_fields: [...new Set(uncertain)],
    confirmed: uncertain.length === 0,
    raw_source_text: state.rawSourceText || "",
  };
}

function updateUI() {
  const q = $("q-input").value.trim();
  const pend = pendingRows().length;
  const btn = $("btn-analyze");
  let hint = "";
  let disabled = false;

  if (state.analyzing) {
    disabled = true;
    hint = "解讀中，請稍候…";
  } else if (!q) {
    disabled = true;
    hint = "先在第 1 步寫下你的問題";
  } else if (state.recognizing) {
    disabled = true;
    hint = "正在讀取截圖，好了就能繼續";
  } else if (state.chartLoaded && pend > 0) {
    disabled = true;
    hint = `第 3 步還有 ${pend} 項要確認`;
  } else if (state.source === "image" && !state.chartLoaded) {
    hint = "還沒上傳截圖：會只根據問題回答（也可以先上傳）";
  } else if (state.source === "text" && !state.chartLoaded) {
    hint = "還沒讀取排盤文字：會只根據問題回答";
  }
  btn.disabled = disabled;
  btn.textContent = state.analyzing ? "解讀中…" : "開始解讀";
  $("analyze-hint").textContent = hint;

  $("btn-to-2").disabled = !q;

  // 步驟指示：目前所在畫面為 active，可回到已完成的步驟
  const chartStepDone = state.chartLoaded || state.source === "none";
  const done = {
    1: Boolean(q),
    2: chartStepDone,
    3: state.chartLoaded && pend === 0,
    4: state.hasResult && !state.analyzing,
  };
  const current = $("review-dialog").open ? 3 : state.screen;
  const reachable = {
    1: true,
    2: Boolean(q),
    3: state.chartLoaded,
    4: state.hasResult || state.analyzing,
  };
  document.querySelectorAll("#stepper li").forEach((li) => {
    const n = Number(li.dataset.step);
    li.classList.toggle("done", done[n] && n !== current);
    li.classList.toggle("active", n === current);
    li.classList.toggle("skipped", n === 3 && state.source === "none");
    const b = li.querySelector("button");
    b.disabled = !reachable[n] || n === current;
    if (n === current) b.setAttribute("aria-current", "step");
    else b.removeAttribute("aria-current");
  });
}

function showScreen(n) {
  state.screen = n;
  for (const id of [1, 2, 4]) $(`screen-${id}`).hidden = id !== n;
  const q = $("q-input").value.trim();
  $("q-echo").textContent = q ? `問題：${q}` : "";
  $("q-echo-4").textContent = q ? `問題：${q}` : "";
  updateUI();
  window.scrollTo({ top: 0, behavior: "smooth" });
  if (n === 1) $("q-input").focus();
}

function gotoStep(n) {
  if (n === 3) {
    if (state.screen !== 2) showScreen(2);
    openReview();
  } else {
    showScreen(n);
  }
}

function startOver() {
  $("q-input").value = "";
  saveUiPref("q_draft", "");
  clearChart();
  if (state.imageUrl) URL.revokeObjectURL(state.imageUrl);
  state.imageFile = null;
  state.imageUrl = "";
  $("img-preview").hidden = true;
  $("drop-empty").hidden = false;
  $("img-status").hidden = true;
  $("text-status").hidden = true;
  $("raw-chart-text").value = "";
  state.hasResult = false;
  setSource("image");
  showScreen(1);
}

function friendlyError(msg) {
  const m = String(msg || "");
  if (/failed to fetch|networkerror|load failed/i.test(m))
    return "連不上程式。請確認啟動程式的黑色視窗（start_app.bat）還開著，再重新整理頁面。";
  if (/429|rate.?limit|tokens per minute|too large/i.test(m))
    return "AI 的免費額度暫時用完了。等 1 分鐘再按一次「開始解讀」就好。";
  if (/401|403|invalid.*key|api key|金鑰/i.test(m))
    return "AI 金鑰無效或沒有權限。請到上方「設定（AI 金鑰）」重新填寫並按「測試連線」。";
  if (/timeout|timed out/i.test(m))
    return "AI 回應太久沒有完成。請再試一次；若一直發生，可在進階選項改用「快速」。";
  return `出了點問題：${m}`;
}

function setImage(file) {
  if (!file) return;
  if (!file.type.startsWith("image/")) {
    showToast("請選擇圖片檔（jpg、png）", "warn");
    return;
  }
  if (state.imageUrl) URL.revokeObjectURL(state.imageUrl);
  state.imageFile = file;
  state.imageUrl = URL.createObjectURL(file);
  $("img-preview").src = state.imageUrl;
  $("img-preview").hidden = false;
  $("drop-empty").hidden = true;
  recognizeImage();
}

async function recognizeImage() {
  const status = $("img-status");
  status.hidden = false;
  status.className = "banner banner-neutral";
  status.textContent = "正在讀取截圖…（大約 5～20 秒）";
  state.recognizing = true;
  clearChart();
  updateUI();
  const fd = new FormData();
  fd.append("file", state.imageFile);
  fd.append("question", $("q-input").value);
  fd.append("session_api_key", $("quick-api-key").value);
  try {
    const res = await fetch("/api/chart/extract-image", {
      method: "POST",
      body: fd,
      headers: { "X-Visitor-Id": VISITOR_ID },
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
    loadChart(data.chart, { fromImage: true });
    if (data.is_offline) {
      status.className = "banner banner-warn";
      status.innerHTML =
        "目前是<strong>離線模式</strong>，AI 不能讀圖。請在第 3 步照截圖手動填寫，" +
        "或到「設定（AI 金鑰）」加入金鑰後重新選擇圖片。";
    } else {
      status.className = "banner banner-ok";
      status.textContent = "讀好了！請在跳出的視窗核對。點上面的截圖可以換一張。";
    }
    openReview();
  } catch (err) {
    status.className = "banner banner-err";
    status.textContent = `讀圖失敗。${friendlyError(err.message)} 也可以改用「貼上排盤文字」。`;
  } finally {
    state.recognizing = false;
    updateUI();
  }
}

async function parseText() {
  const rawText = $("raw-chart-text").value;
  const status = $("text-status");
  status.hidden = false;
  if (!rawText.trim()) {
    status.className = "banner banner-warn";
    status.textContent = "請先把排盤文字貼進上面的框框。";
    return;
  }
  try {
    const data = await apiJson("/api/chart/parse-text", {
      method: "POST",
      body: JSON.stringify({ raw_text: rawText, save_to_db: true }),
    });
    loadChart(data.chart);
    const pend = pendingRows().length;
    status.className = pend ? "banner banner-warn" : "banner banner-ok";
    status.textContent = pend
      ? `讀好了，但有 ${pend} 項讀不出來，請在跳出的視窗補上。`
      : "讀好了！請在跳出的視窗快速看一眼是否正確。";
    openReview();
  } catch (err) {
    status.className = "banner banner-err";
    status.textContent = `讀取失敗。${friendlyError(err.message)}`;
  }
}

function showAnswer(finalAnswer) {
  const text = String(finalAnswer || "");
  const m = text.match(/【結論】\s*([\s\S]*?)(?=\n\s*【|$)/);
  const cbox = $("conclusion-box");
  let rest = text;
  if (m && m[1].trim()) {
    cbox.hidden = false;
    cbox.innerHTML = `<div class="conclusion-label">結論</div>${renderSimpleMarkdown(m[1].trim())}`;
    rest = text.replace(m[0], "").trim();
  } else {
    cbox.hidden = true;
  }
  const fa = $("final-answer");
  fa.classList.remove("muted-placeholder");
  fa.innerHTML = rest ? `<div class="detail-label">詳細說明</div>${renderSimpleMarkdown(rest)}` : "";
}

async function runAnalyze() {
  const question = $("q-input").value.trim();
  if (!question) return;
  const mode = document.querySelector('input[name="mode"]:checked')?.value || "3agent";
  const chart = buildChartPayload();

  state.analyzing = true;
  showScreen(4);
  $("error-box").hidden = true;
  $("conclusion-box").hidden = true;
  $("final-answer").innerHTML = "";
  $("analyze-meta").textContent = "";
  $("result-nav").hidden = true;
  $("progress-box").hidden = false;
  const t0 = Date.now();
  const tick = () => {
    const s = Math.round((Date.now() - t0) / 1000);
    $("progress-sub").textContent = `已等待 ${s} 秒・免費方案通常需要 30～70 秒，請不要關閉頁面`;
  };
  tick();
  const timer = setInterval(tick, 1000);

  try {
    const data = await apiJson("/api/analyze", {
      method: "POST",
      body: JSON.stringify({
        question,
        mode,
        chart,
        has_image: Boolean(state.imageFile && state.source === "image"),
        top_k: Number($("topk-input").value || 5),
        session_api_key: $("quick-api-key").value,
      }),
    });
    const r = data.result;
    const cval = r.citation_validation;
    showAnswer(r.final_answer);
    const offline = r.provider === "offline";
    $("analyze-meta").textContent =
      `用時 ${r.elapsed_sec} 秒・${offline ? "離線模式（只整理教材，不做 AI 解讀）" : `AI：${r.provider}`}` +
      (cval ? `・引用核對${cval.ok ? "通過" : "未通過"}` : "");
    if (r.needs_confirmation) {
      const eb = $("error-box");
      eb.hidden = false;
      eb.className = "banner banner-warn";
      eb.textContent = "卦盤還有欄位沒確認，所以先暫停。請回到第 3 步確認後再按一次「開始解讀」。";
    }
    renderQuotesTable(cval, r.evidence);
    renderSteps(r.rule_notes, r.confusable_alerts, r.steps);
    state.hasResult = true;
    refreshHistory();
  } catch (err) {
    const eb = $("error-box");
    eb.hidden = false;
    eb.className = "banner banner-err";
    eb.textContent = friendlyError(err.message);
  } finally {
    clearInterval(timer);
    $("progress-box").hidden = true;
    $("result-nav").hidden = false;
    state.analyzing = false;
    updateUI();
  }
}

function updateStatusStrip(boot) {
  const st = String(boot.llm_status || "");
  const offline = !st || st.startsWith("離線");
  const strip = $("status-strip");
  if (offline) {
    strip.className = "status-strip status-warn";
    strip.innerHTML = 'AI：離線模式（不能讀圖、不做解讀）・<a href="#" id="go-settings">加入金鑰</a>';
    $("go-settings").addEventListener("click", (e) => {
      e.preventDefault();
      switchTab("tab-settings");
    });
  } else {
    const m = st.match(/線上模式｜([^｜]+)/);
    strip.className = "status-strip status-ok";
    strip.textContent = `AI：已連線 ${m ? m[1] : ""}`;
  }
  strip.title = st;
}

async function refreshHistory() {
  try {
    const data = await apiJson("/api/history?limit=15");
    $("history-count").textContent = String(data.count ?? data.items.length);
    const tbody = $("history-tbody");
    tbody.innerHTML = "";
    if (!data.items.length) {
      tbody.innerHTML = '<tr><td colspan="5" class="muted-placeholder">還沒有紀錄。</td></tr>';
      return;
    }
    const modeName = { "1agent": "快速", "3agent": "標準", "5agent": "詳盡" };
    for (const item of data.items) {
      const tr = document.createElement("tr");
      const local = new Date(item.created_at);
      tr.innerHTML = `
        <td>${escapeHtml(isNaN(local) ? String(item.created_at).slice(0, 16) : local.toLocaleString("zh-TW", { hour12: false }).slice(0, -3))}</td>
        <td>${escapeHtml(modeName[item.mode] || item.mode)}</td>
        <td>${escapeHtml(item.question.slice(0, 40))}</td>
        <td>${item.citation_ok ? "✓" : "—"}</td>
        <td class="nowrap">
          <button type="button" class="btn btn-xs" data-load-rec="${item.id}">打開</button>
          <button type="button" class="btn btn-xs btn-ghost" data-del-rec="${item.id}" aria-label="刪除">×</button>
        </td>
      `;
      tbody.appendChild(tr);
    }
    tbody.querySelectorAll("button[data-load-rec]").forEach((b) => {
      b.addEventListener("click", async () => {
        const rec = await apiJson(`/api/history/${b.dataset.loadRec}`);
        $("q-input").value = rec.question;
        $("error-box").hidden = true;
        showAnswer(rec.final_answer);
        $("analyze-meta").textContent = `以前的紀錄・用時 ${rec.elapsed_sec} 秒・${rec.provider}`;
        renderQuotesTable(null, rec.evidence);
        renderSteps([], [], rec.steps);
        state.hasResult = true;
        $("progress-box").hidden = true;
        $("result-nav").hidden = false;
        showScreen(4);
      });
    });
    tbody.querySelectorAll("button[data-del-rec]").forEach((b) => {
      b.addEventListener("click", async () => {
        if (!confirm("確定要刪除這筆紀錄嗎？刪除後無法復原。")) return;
        await apiJson(`/api/history/${b.dataset.delRec}`, { method: "DELETE" });
        await refreshHistory();
        showToast("已刪除", "ok");
      });
    });
  } catch (err) {
    showToast(`讀取紀錄失敗：${friendlyError(err.message)}`, "err");
  }
}

// ───────────── 封面：輸入個人金鑰 ─────────────

function guessProviderFromKey(k) {
  if (k.startsWith("AIza") || k.startsWith("AQ.")) return "gemini";
  if (k.startsWith("gsk_")) return "groq";
  if (k.startsWith("sk-or-")) return "openrouter";
  if (k.startsWith("sk-")) return "openai";
  return null;
}

function enterApp(statusText) {
  const cover = $("cover");
  if (!cover) return;
  if (statusText) {
    $("status-strip").className = "status-strip status-ok";
    $("status-strip").textContent = statusText;
  }
  cover.classList.add("leaving");
  const done = () => {
    cover.remove();
    if (state.screen === 1) $("q-input").focus();
  };
  const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  if (reduce) done();
  else setTimeout(done, 650);
}

function setupCover(boot) {
  const online = boot && !String(boot.llm_status || "").startsWith("離線");
  $("cover-use-saved").hidden = !online;
  $("cover-offline").hidden = online;
  const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  setTimeout(() => $("cover-key")?.focus(), reduce ? 0 : 2300);

  $("cover-eye").addEventListener("click", () => {
    const inp = $("cover-key");
    const show = inp.type === "password";
    inp.type = show ? "text" : "password";
    $("cover-eye").textContent = show ? "隱藏" : "顯示";
    $("cover-eye").setAttribute("aria-pressed", String(show));
    $("cover-eye").setAttribute("aria-label", show ? "隱藏金鑰" : "顯示金鑰");
  });
  $("cover-key").addEventListener("input", () => {
    $("cover-msg").textContent = "";
    $("cover-msg").className = "cover-msg";
  });

  $("cover-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const key = $("cover-key").value.trim();
    const msg = $("cover-msg");
    const setMsg = (t, kind = "") => {
      msg.textContent = t;
      msg.className = `cover-msg ${kind}`;
    };
    if (!key) {
      setMsg("請貼上金鑰，或選下面其他方式。", "err");
      return;
    }
    const provider = guessProviderFromKey(key);
    if (!provider || !(boot?.presets || {})[provider]) {
      setMsg("看不出這是哪家的金鑰，應該是 AIza… 或 gsk_… 開頭。", "err");
      return;
    }
    const p = boot.presets[provider];
    const btn = $("cover-start");
    btn.disabled = true;
    btn.textContent = "確認中…";
    setMsg("正在確認金鑰能不能用…");
    try {
      const res = await apiJson("/api/settings/test-connection", {
        method: "POST",
        body: JSON.stringify({
          provider,
          base_url: p.base_url || "",
          text_model: p.default_text_model || "",
          vision_model: p.default_vision_model || "",
          session_api_key: key,
        }),
      });
      if (!res.ok) {
        setMsg(
          res.diagnosis === "key_invalid_or_restricted"
            ? "這把金鑰無效或沒有權限，請再檢查一次。"
            : `金鑰連線失敗：${res.message || "請稍後再試"}`,
          "err"
        );
        return;
      }
      $("quick-api-key").value = key; // 之後每次讀圖、解讀都用這把（只在記憶體）
      $("cover-key").value = "";
      setMsg("可以用了！", "ok");
      enterApp(`AI：已連線 ${provider}（你的金鑰）`);
    } catch (err) {
      setMsg(friendlyError(err.message), "err");
    } finally {
      btn.disabled = false;
      btn.textContent = "開始";
    }
  });

  $("cover-use-saved").addEventListener("click", () => enterApp());
  $("cover-offline").addEventListener("click", () => enterApp());
}

async function init() {
  document.querySelectorAll(".tab-btn").forEach((b) => b.addEventListener("click", () => switchTab(b.dataset.tab)));
  switchTab(loadUiPref("active_tab", "tab-analyze"));

  let boot;
  try {
    boot = await apiJson("/api/bootstrap");
  } catch (err) {
    $("status-strip").className = "status-strip status-err";
    $("status-strip").textContent = friendlyError(err.message);
    $("cover-msg").textContent = friendlyError(err.message);
    $("cover-msg").className = "cover-msg err";
    return;
  }
  state.bootstrap = boot;
  updateStatusStrip(boot);
  setupCover(boot);
  if (boot.public_mode) {
    // 公開網頁版：伺服器設定不開放修改，金鑰一律由訪客在封面自行輸入
    $("btn-save-settings").disabled = true;
    $("btn-save-settings").title = "公開網頁版無法修改伺服器設定";
    $("cover-note").innerHTML =
      "這是公開網頁版：金鑰只留在你的瀏覽器分頁，不會存到伺服器；其他訪客看不到你的問答紀錄。<br />" +
      "免費取得：Google AI Studio（AIza…）或 Groq（gsk_…）。";
  }

  // 前端偏好
  const savedMode = loadUiPref("mode", boot.settings.mode || "3agent");
  const modeRadio = document.querySelector(`input[name="mode"][value="${savedMode}"]`);
  if (modeRadio) modeRadio.checked = true;
  document.querySelectorAll('input[name="mode"]').forEach((r) => {
    r.addEventListener("change", () => saveUiPref("mode", r.value));
  });
  $("topk-input").value = loadUiPref("top_k", boot.settings.top_k || 5);
  $("topk-input").addEventListener("change", () => saveUiPref("top_k", Number($("topk-input").value)));
  $("q-input").value = loadUiPref("q_draft", "");

  // 設定頁：服務商選單
  const sel = $("cfg-provider");
  sel.innerHTML = "";
  for (const [k, v] of Object.entries(boot.presets || {})) {
    const opt = document.createElement("option");
    opt.value = k;
    opt.textContent = v.label || k;
    sel.appendChild(opt);
  }
  sel.value = boot.settings.provider || "offline";
  $("cfg-base-url").value = boot.settings.base_url || "";
  $("cfg-text-model").value = boot.settings.text_model || "";
  $("cfg-vision-model").value = boot.settings.vision_model || "";
  $("cfg-backend").value = boot.settings.retrieval_backend || "bm25";
  $("cfg-port").value = boot.settings.port || 28107;
  $("cfg-repair").checked = Boolean(boot.settings.enable_citation_repair);
  const updateTokenNote = () => {
    const p = (boot.presets || {})[sel.value] || {};
    $("cfg-token-note").textContent = p.token_note || "";
  };
  updateTokenNote();
  sel.addEventListener("change", () => {
    const p = (boot.presets || {})[sel.value] || {};
    $("cfg-base-url").value = p.base_url || "";
    $("cfg-text-model").value = p.default_text_model || "";
    $("cfg-vision-model").value = p.default_vision_model || "";
    updateTokenNote();
  });
  $("env-kb-status").textContent = JSON.stringify(
    {
      env_keys_present: boot.env_status,
      retrieval_backend_note: boot.retrieval_backend_note,
      corpus_integrity: boot.integrity,
      sqlite_db: boot.db_stats,
    },
    null,
    2
  );

  // 步驟 1
  $("q-input").addEventListener("input", () => {
    saveUiPref("q_draft", $("q-input").value);
    updateHitlBanner();
    updateUI();
  });
  document.addEventListener("paste", handlePaste);

  // 步驟 2：來源切換
  document.querySelectorAll("#box-chart .choice").forEach((b) => {
    b.addEventListener("click", () => setSource(b.dataset.src));
  });
  $("img-file").addEventListener("change", (e) => {
    setImage(e.target.files[0]);
    e.target.value = "";
  });
  const dz = $("dropzone");
  ["dragenter", "dragover"].forEach((ev) =>
    dz.addEventListener(ev, (e) => {
      e.preventDefault();
      dz.classList.add("drag");
    })
  );
  ["dragleave", "drop"].forEach((ev) =>
    dz.addEventListener(ev, (e) => {
      e.preventDefault();
      dz.classList.remove("drag");
    })
  );
  dz.addEventListener("drop", (e) => setImage(e.dataTransfer.files[0]));
  $("btn-parse-text").addEventListener("click", parseText);

  // 步驟 3
  $("btn-add-field").addEventListener("click", () => {
    state.chartRows.push(["", "", "待確認"]);
    state.chartLoaded = true;
    renderReview();
    const names = $("review-list").querySelectorAll(".rv-name");
    names[names.length - 1]?.focus();
  });
  $("btn-confirm-all").addEventListener("click", () => {
    state.chartRows.forEach((r) => (r[2] = "可見"));
    renderReview();
  });
  $("btn-clear-chart").addEventListener("click", () => {
    clearChart();
    $("img-status").hidden = true;
    $("text-status").hidden = true;
    updateUI();
  });
  $("review-img").addEventListener("click", () => $("review-img").classList.toggle("zoomed"));
  $("btn-open-review").addEventListener("click", openReview);
  $("btn-rd-close").addEventListener("click", closeReview);
  $("btn-rd-later").addEventListener("click", closeReview);
  $("btn-rd-go").addEventListener("click", confirmReviewAndGo);

  // 範例
  const loadSample = (sid) => {
    const found = (state.bootstrap.sample_charts || []).find((x) => x.id === sid);
    if (!found) return;
    setSource("text");
    $("q-input").value = found.question;
    showScreen(2);
    loadChart(found.chart);
    updateUI();
    openReview();
  };
  $("btn-load-c1").addEventListener("click", () => loadSample("C1"));
  $("btn-load-c2").addEventListener("click", () => loadSample("C2"));
  $("btn-load-c4").addEventListener("click", () => loadSample("C4"));
  document.querySelectorAll("#adv-box .chip").forEach((c) => {
    c.addEventListener("click", () => {
      $("q-input").value = c.dataset.q;
      saveUiPref("q_draft", c.dataset.q);
      updateUI();
    });
  });

  // 分層導覽
  $("btn-to-2").addEventListener("click", () => showScreen(2));
  $("q-input").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && (e.ctrlKey || e.metaKey) && $("q-input").value.trim()) showScreen(2);
  });
  $("btn-back-1").addEventListener("click", () => showScreen(1));
  $("btn-back-2").addEventListener("click", () => showScreen(2));
  $("btn-new-q").addEventListener("click", startOver);
  document.querySelectorAll("#stepper button[data-goto]").forEach((b) => {
    b.addEventListener("click", () => gotoStep(Number(b.dataset.goto)));
  });
  $("review-dialog").addEventListener("close", updateUI);

  // 開始解讀
  $("btn-analyze").addEventListener("click", runAnalyze);
  $("btn-refresh-history").addEventListener("click", refreshHistory);

  setSource("image");
  showScreen(1);
  await refreshHistory();

  // Tab 2: 檢索
  $("btn-search").addEventListener("click", async () => {
    const q = $("search-query").value.trim();
    if (!q) {
      showToast("請輸入檢索關鍵詞", "warn");
      return;
    }
    const cats = [...document.querySelectorAll('#search-cats input[type="checkbox"]:checked')].map((x) => x.value);
    try {
      const data = await apiJson("/api/search", {
        method: "POST",
        body: JSON.stringify({ query: q, categories: cats, top_k: Number($("search-topk").value || 6) }),
      });
      const alertBox = $("search-alert");
      if (data.confusable_alerts.length) {
        alertBox.className = "banner banner-warn";
        alertBox.textContent = data.confusable_alerts.join("\n");
      } else {
        alertBox.className = "banner banner-neutral";
        alertBox.textContent = "（未觸發形近字特別警示；系統仍嚴格保留原文形體。）";
      }
      state.lastSearchHits = data.results || [];
      const tbody = $("search-tbody");
      tbody.innerHTML = "";
      if (!state.lastSearchHits.length) {
        tbody.innerHTML = '<tr><td colspan="6" class="muted-placeholder">查無相符教材段落。</td></tr>';
        $("search-full-text").textContent = "";
        return;
      }
      state.lastSearchHits.forEach((ev, idx) => {
        const tr = document.createElement("tr");
        tr.className = "clickable";
        tr.innerHTML = `
          <td><code>${escapeHtml(ev.chunk_id)}</code></td>
          <td>${escapeHtml(ev.source_title)}</td>
          <td>${escapeHtml(ev.page ?? "-")}</td>
          <td>${escapeHtml(ev.source_category)}</td>
          <td>${escapeHtml(ev.score)}</td>
          <td>${escapeHtml(ev.preview)}</td>
        `;
        tr.addEventListener("click", () => {
          $("search-full-text").textContent = `⟦${ev.chunk_id}⟧ ${ev.reference}\n\n${ev.text}`;
        });
        tbody.appendChild(tr);
        if (idx === 0) $("search-full-text").textContent = `⟦${ev.chunk_id}⟧ ${ev.reference}\n\n${ev.text}`;
      });
    } catch (err) {
      showToast(`檢索失敗：${err.message}`, "err");
    }
  });

  // Tab 3: 評測
  $("btn-run-eval").addEventListener("click", async () => {
    const modes = [...document.querySelectorAll('#eval-modes input[type="checkbox"]:checked')]
      .map((x) => x.value)
      .filter((v) => ["1agent", "3agent", "5agent"].includes(v));
    try {
      $("btn-run-eval").disabled = true;
      $("eval-paths").textContent = "評測執行中，請稍候…";
      const data = await apiJson("/api/eval/run", {
        method: "POST",
        body: JSON.stringify({
          modes: modes.length ? modes : ["1agent", "3agent", "5agent"],
          use_online: $("eval-use-online").checked,
          session_api_key: $("cfg-session-key").value || $("quick-api-key").value,
        }),
      });
      $("eval-paths").textContent = `報告已輸出：JSON=${data.json_path} ｜ Markdown=${data.md_path}`;
      $("eval-markdown").classList.remove("muted-placeholder");
      $("eval-markdown").innerHTML = renderSimpleMarkdown(data.markdown);

      const resMap = data.report.e2e_benchmark.results_by_mode;
      const refMode = resMap["3agent"] ? "3agent" : Object.keys(resMap)[0];
      const tbody = $("eval-tbody");
      tbody.innerHTML = "";
      for (const c of resMap[refMode].cases) {
        const flags = Object.entries(c.checks).map(([k, v]) => `${k}:${v ? "OK" : "FAIL"}`).join(", ");
        const tr = document.createElement("tr");
        tr.innerHTML = `
          <td><code>${escapeHtml(c.case_id)}</code></td>
          <td>${escapeHtml(c.category)}</td>
          <td>${escapeHtml(c.title)}</td>
          <td>${c.overall_pass ? "✅ 通過" : "❌ 未通過"}</td>
          <td>${c.llm_calls}</td>
          <td>${c.elapsed_sec}</td>
          <td><code>${escapeHtml(flags)}</code></td>
        `;
        tbody.appendChild(tr);
      }
      showToast("固定案例評測完成", "ok");
    } catch (err) {
      $("eval-paths").textContent = `評測失敗：${err.message}`;
      showToast(`評測失敗：${err.message}`, "err");
    } finally {
      $("btn-run-eval").disabled = false;
    }
  });

  // Tab 4: 儲存設定與連線診斷
  $("btn-save-settings").addEventListener("click", async () => {
    try {
      const data = await apiJson("/api/settings/save", {
        method: "POST",
        body: JSON.stringify({
          provider: $("cfg-provider").value,
          base_url: $("cfg-base-url").value,
          text_model: $("cfg-text-model").value,
          vision_model: $("cfg-vision-model").value,
          mode: document.querySelector('input[name="mode"]:checked')?.value || "3agent",
          top_k: Number($("topk-input").value || 5),
          retrieval_backend: $("cfg-backend").value,
          port: Number($("cfg-port").value || 28107),
          enable_citation_repair: $("cfg-repair").checked,
          session_api_key: $("cfg-session-key").value,
        }),
      });
      state.bootstrap.llm_status = data.llm_status;
      updateStatusStrip(state.bootstrap);
      showToast(`已原子寫入 ${data.saved_path}（金鑰未落盤）`, "ok");
    } catch (err) {
      showToast(`儲存失敗：${err.message}`, "err");
    }
  });

  $("btn-test-conn").addEventListener("click", async () => {
    const diagBox = $("conn-diag-box");
    const chipsBox = $("live-models-chips");
    diagBox.className = "banner banner-neutral";
    diagBox.textContent = "正在測試端點與偵測可用模型…";
    chipsBox.innerHTML = "";
    try {
      const res = await apiJson("/api/settings/test-connection", {
        method: "POST",
        body: JSON.stringify({
          provider: $("cfg-provider").value,
          base_url: $("cfg-base-url").value,
          text_model: $("cfg-text-model").value,
          vision_model: $("cfg-vision-model").value,
          session_api_key: $("cfg-session-key").value || $("quick-api-key").value,
        }),
      });
      diagBox.className = res.ok ? "banner banner-ok" : (res.diagnosis === "model_not_found_key_alive" ? "banner banner-warn" : "banner banner-err");
      diagBox.textContent = `[${res.diagnosis} / HTTP ${res.http_status ?? "-"}] ${res.message}`;
      if (res.auto_switched_model) $("cfg-text-model").value = res.auto_switched_model;
      if (res.models && res.models.length) {
        const label = document.createElement("span");
        label.className = "field-label";
        label.textContent = "伺服器回傳可用模型（點擊可直接填入文字模型）：";
        chipsBox.appendChild(label);
        for (const mid of res.models.slice(0, 18)) {
          const btn = document.createElement("button");
          btn.type = "button";
          btn.className = "chip";
          btn.textContent = mid === res.recommended_text_model ? `★ ${mid}` : mid;
          btn.addEventListener("click", () => {
            $("cfg-text-model").value = mid;
            showToast(`已套用文字模型：${mid}`, "ok");
          });
          chipsBox.appendChild(btn);
        }
      }
    } catch (err) {
      diagBox.className = "banner banner-err";
      diagBox.textContent = `測試請求失敗：${err.message}`;
    }
  });

  $("btn-check-kb").addEventListener("click", async () => {
    const data = await apiJson("/api/corpus/integrity");
    $("env-kb-status").textContent = JSON.stringify(data, null, 2);
    showToast("已重新核驗知識庫 SHA-256 與 SQLite 狀態", "ok");
  });
}

document.addEventListener("DOMContentLoaded", init);
