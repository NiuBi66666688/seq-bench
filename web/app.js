// Plain browser JavaScript; no build step and no external CDN.
const state = { runs: [], active: null };

const KIND_LABEL = {
  synthetic: "合成",
  real: "真实",
  "synthetic-fallback": "合成(降级)",
};

const KIND_CLASS = {
  synthetic: "synthetic",
  real: "real",
  "synthetic-fallback": "fallback",
};

function num(value, digits = 4) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) return "未测";
  return Number(value).toFixed(digits);
}

function el(tag, attrs = {}, text) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
  if (text !== undefined) node.textContent = text;
  return node;
}

async function fetchJson(url) {
  const response = await fetch(url, { cache: "no-store" });
  if (!response.ok) throw new Error(url + " -> HTTP " + response.status);
  return response.json();
}

async function loadBoard() {
  const data = await fetchJson("/api/leaderboard");
  state.runs = data.runs;
  document.getElementById("meta").textContent =
    data.count + " runs · db " + data.db;
  const tbody = document.querySelector("#board tbody");
  tbody.replaceChildren();
  document.getElementById("emptyHint").hidden = data.count > 0;

  data.runs.forEach((run, index) => {
    const tr = el("tr", { "data-id": String(run.id) });
    tr.append(
      el("td", {}, String(index + 1)),
      el("td", {}, run.model),
      el("td", {}, run.dataset),
    );
    const info = data.datasets[run.dataset] || {};
    const kind = info.kind || "synthetic";
    const badge = el("span", {
      class: "badge " + (KIND_CLASS[kind] || "synthetic"),
      title: info.source || "",
    }, KIND_LABEL[kind] || kind);
    const kindCell = el("td");
    kindCell.append(badge);
    tr.append(
      kindCell,
      el("td", {}, String(run.seed)),
      el("td", {}, num(run.auroc)),
      el("td", {}, num(run.auprc)),
      el("td", {}, String(run.n_params)),
      el("td", {}, num(run.seconds, 2)),
      el("td", {}, run.created_at),
    );
    tr.addEventListener("click", () => selectRun(run.id, tr));
    tbody.append(tr);
  });
}

async function selectRun(runId, row) {
  document.querySelectorAll("#board tbody tr").forEach((tr) => tr.classList.remove("active"));
  if (row) row.classList.add("active");
  state.active = runId;
  const detail = await fetchJson("/api/runs/" + runId);
  document.getElementById("detail").hidden = false;
  document.getElementById("detailTitle").textContent =
    detail.model + " · " + detail.dataset + " · seed " + detail.seed;
  renderFolds(detail.folds);
  renderBuckets(detail.buckets);
  renderConfusion(detail.confusion);
  const info = detail.dataset_info || {};
  document.getElementById("detailMeta").textContent = [
    "run id      : " + detail.id,
    "dataset     : " + detail.dataset + " (" + (info.kind || "unknown") + ")",
    "source      : " + (info.source || "-"),
    "AUROC/AUPRC : " + num(detail.auroc) + " / " + num(detail.auprc),
    "params      : " + detail.n_params,
    "seconds     : " + num(detail.seconds, 2) + " (5 folds)",
    "command     : " + detail.cmd,
  ].join("\n");
  document.getElementById("detail").scrollIntoView({ behavior: "smooth", block: "start" });
}

function renderFolds(folds) {
  const box = document.getElementById("foldBars");
  box.replaceChildren();
  if (!folds || folds.length === 0) {
    box.append(el("p", { class: "hint" }, "没有折记录"));
    return;
  }
  folds.forEach((fold) => {
    const row = el("div", { class: "bar-row" });
    const track = el("div", { class: "bar-track" });
    const fill = el("div", { class: "bar-fill" });
    const value = Number(fold.auroc);
    fill.style.width = Number.isNaN(value) ? "0%" : Math.max(0, Math.min(1, value)) * 100 + "%";
    track.append(fill);
    row.append(el("span", {}, "fold " + fold.fold), track, el("span", { class: "bar-value" }, num(fold.auroc)));
    box.append(row);
  });
}

function renderBuckets(buckets) {
  state.lastBuckets = buckets;
  const canvas = document.getElementById("bucketChart");
  const ctx = canvas.getContext("2d");
  const dpr = window.devicePixelRatio || 1;
  const width = canvas.clientWidth || 560;
  const height = 280;
  canvas.width = width * dpr;
  canvas.height = height * dpr;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, width, height);

  const pad = { left: 44, right: 16, top: 16, bottom: 42 };
  const plotW = width - pad.left - pad.right;
  const plotH = height - pad.top - pad.bottom;

  ctx.strokeStyle = "#232a33";
  ctx.fillStyle = "#8b949e";
  ctx.font = "11px Consolas, monospace";
  for (let i = 0; i <= 4; i += 1) {
    const value = i / 4;
    const y = pad.top + plotH * (1 - value);
    ctx.beginPath();
    ctx.moveTo(pad.left, y);
    ctx.lineTo(width - pad.right, y);
    ctx.stroke();
    ctx.fillText(value.toFixed(2), 6, y + 4);
  }

  if (!buckets || buckets.length === 0) {
    ctx.fillText("没有分桶数据", pad.left, pad.top + 20);
    return;
  }

  const slot = plotW / buckets.length;
  buckets.forEach((bucket, index) => {
    const value = Number(bucket.auroc);
    const x = pad.left + slot * index + slot * 0.2;
    const barW = slot * 0.6;
    if (Number.isNaN(value)) {
      ctx.fillStyle = "#30363d";
      ctx.fillRect(x, pad.top, barW, plotH);
      ctx.fillStyle = "#8b949e";
      ctx.fillText("未测", x, pad.top + plotH / 2);
    } else {
      const barH = plotH * Math.max(0, Math.min(1, value));
      ctx.fillStyle = "#2dd4bf";
      ctx.fillRect(x, pad.top + plotH - barH, barW, barH);
      ctx.fillStyle = "#e6edf3";
      ctx.fillText(value.toFixed(3), x, pad.top + plotH - barH - 6);
    }
    ctx.fillStyle = "#8b949e";
    ctx.fillText(bucket.bucket, x - 4, height - pad.bottom + 18);
    ctx.fillText("n=" + bucket.n, x - 4, height - pad.bottom + 32);
  });
}

function renderConfusion(conf) {
  const box = document.getElementById("confusion");
  box.replaceChildren();
  if (!conf) {
    box.append(el("p", { class: "hint" }, "没有混淆矩阵"));
    return;
  }
  const rows = [
    ["", "预测 1", "预测 0"],
    ["真实 1", "TP " + conf.tp, "FN " + conf.fn],
    ["真实 0", "FP " + conf.fp, "TN " + conf.tn],
  ];
  rows.forEach((cells, rowIndex) => {
    cells.forEach((text, colIndex) => {
      const cell = el("div", { class: rowIndex === 0 || colIndex === 0 ? "hdr" : "" }, text);
      if (rowIndex === 1 && colIndex === 1) cell.classList.add("good");
      if (rowIndex === 1 && colIndex === 2) cell.classList.add("bad");
      if (rowIndex === 2 && colIndex === 1) cell.classList.add("bad");
      if (rowIndex === 2 && colIndex === 2) cell.classList.add("good");
      box.append(cell);
    });
  });
}

document.getElementById("reload").addEventListener("click", () => loadBoard().catch(showError));
document.getElementById("closeDetail").addEventListener("click", () => {
  document.getElementById("detail").hidden = true;
});
window.addEventListener("resize", () => {
  if (state.active) renderBuckets(state.lastBuckets || []);
});

function showError(error) {
  document.getElementById("meta").textContent = "出错: " + error.message;
}

loadBoard().catch(showError);
