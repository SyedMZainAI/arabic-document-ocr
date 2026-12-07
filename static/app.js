// Arabic Document OCR — demo front end (vanilla JS, no build step)
const $ = (sel) => document.querySelector(sel);
const STEP_NAMES = { original: "Original", grayscale: "Grayscale", denoised: "Denoised", deskewed: "Deskewed", binary: "Binary (OCR input)" };
const ARABIC_KEYS = new Set(["name", "nationality", "city", "address"]);

const state = { records: [], current: -1, step: "binary" };

// ---------------------------------------------------------------- helpers
function toast(msg, isError = false) {
  const t = $("#toast");
  t.textContent = msg;
  t.className = "toast show" + (isError ? " error" : "");
  clearTimeout(t._h);
  t._h = setTimeout(() => (t.className = "toast"), 3200);
}
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

function setLoading(label) {
  $("#stage").innerHTML = `<div class="loading"><div class="spinner"></div><span>${esc(label)}</span></div>`;
  $("#stepTabs").innerHTML = "";
  $("#meta").innerHTML = "";
}

// ---------------------------------------------------------------- API
async function runOcr(formData, label) {
  setLoading(`Running OCR on ${label}…`);
  const res = await fetch("/api/extract", { method: "POST", body: formData });
  const data = await res.json().catch(() => ({ error: `Server error (${res.status})` }));
  if (!res.ok || data.error) throw new Error(data.error || "OCR failed");
  // Re-processing the same file replaces its row instead of adding a duplicate
  const existing = state.records.findIndex((r) => r.file === data.file);
  if (existing >= 0) state.records[existing] = data;
  else state.records.push(data);
  select(existing >= 0 ? existing : state.records.length - 1);
  renderSheet();
  return data;
}

async function processFiles(files) {
  for (const [i, file] of [...files].entries()) {
    const fd = new FormData();
    fd.append("file", file);
    try {
      await runOcr(fd, files.length > 1 ? `${file.name} (${i + 1}/${files.length})` : file.name);
    } catch (e) {
      toast(`${file.name}: ${e.message}`, true);
      resetStage();
    }
  }
}

async function processSample(name) {
  const fd = new FormData();
  fd.append("sample", name);
  document.querySelectorAll(".sample").forEach((b) => b.classList.toggle("active", b.dataset.sample === name));
  try { await runOcr(fd, name); } catch (e) { toast(e.message, true); resetStage(); }
}

function resetStage() {
  if (state.current >= 0) select(state.current);
  else $("#stage").innerHTML = '<div class="empty"><p>Nothing to show yet.</p></div>';
}

// ---------------------------------------------------------------- render
function select(idx) {
  state.current = idx;
  const rec = state.records[idx];
  if (!rec) return;
  renderSteps(rec);
  renderFields(rec);
  $("#rawText").textContent = rec.text || "(no text)";
  $("#meta").innerHTML = `
    <span class="chip">${esc(rec.file)}</span>
    <span class="chip">skew ${rec.skew_angle > 0 ? "+" : ""}${rec.skew_angle}°</span>
    <span class="chip ${rec.fields_found === rec.fields_total ? "good" : ""}">${rec.fields_found}/${rec.fields_total} fields</span>
    <span class="chip">${rec.seconds}s</span>`;
  document.querySelectorAll("#sheet tbody tr").forEach((tr) => tr.classList.toggle("selected", +tr.dataset.idx === idx));
}

function renderSteps(rec) {
  const tabs = $("#stepTabs");
  tabs.innerHTML = Object.keys(rec.steps)
    .map((k) => `<button class="tab ${k === state.step ? "active" : ""}" data-step="${k}" role="tab">${STEP_NAMES[k] || k}</button>`)
    .join("");
  if (!rec.steps[state.step]) state.step = "binary";
  $("#stage").innerHTML = `<img src="${rec.steps[state.step]}" alt="${esc(STEP_NAMES[state.step])}">`;
}

function renderFields(rec) {
  $("#editHint").hidden = false;
  $("#fieldList").innerHTML = rec.fields
    .map((f, i) => {
      const meta = window.FIELDS.find((m) => m.key === f.key) || {};
      const ar = ARABIC_KEYS.has(f.key) ? "ar" : "";
      const conf = Math.max(0, Math.min(100, f.confidence || 0));
      return `
      <div class="field ${f.valid ? "" : "review"}">
        <div class="labels"><span class="en">${esc(f.label)}</span><span class="ar" lang="ar">${esc(meta.arabic || "")}</span></div>
        <div>
          <input class="value-input ${ar}" ${ar ? 'dir="rtl" lang="ar"' : 'dir="ltr"'} data-i="${i}" value="${esc(f.value)}" placeholder="not found" aria-label="${esc(f.label)}">
          <div class="conf">
            <span class="badge ${f.valid ? "ok" : "check"}">${f.valid ? "valid" : "check"}</span>
            <span class="bar"><i style="width:${conf}%"></i></span>${conf.toFixed(0)}%
          </div>
        </div>
      </div>`;
    })
    .join("");
}

function renderSheet() {
  const body = $("#sheet tbody");
  const n = state.records.length;
  $("#rowCount").textContent = `${n} document${n === 1 ? "" : "s"}`;
  ["#xlsxBtn", "#csvBtn", "#clearBtn"].forEach((s) => ($(s).disabled = n === 0));
  if (!n) {
    body.innerHTML = `<tr class="empty-row"><td colspan="${window.FIELDS.length + 3}">Processed documents will appear here, one row each.</td></tr>`;
    return;
  }
  body.innerHTML = state.records
    .map((rec, idx) => {
      const cells = rec.fields
        .map((f) => `<td class="${ARABIC_KEYS.has(f.key) ? "ar" : "mono"} ${f.valid ? "" : "bad"}">${esc(f.value) || "—"}</td>`)
        .join("");
      const ok = rec.fields.every((f) => f.valid);
      return `<tr data-idx="${idx}" class="${idx === state.current ? "selected" : ""}">
        <td class="mono">${esc(rec.file)}</td>${cells}
        <td class="mono">${rec.mean_confidence}%</td>
        <td><span class="badge ${ok ? "ok" : "check"}">${ok ? "ready" : "review"}</span></td></tr>`;
    })
    .join("");
}

async function exportSheet(format) {
  const records = state.records.map((r) => ({ file: r.file, fields: r.fields }));
  const res = await fetch("/api/export", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ format, records }),
  });
  if (!res.ok) return toast("Export failed", true);
  const blob = await res.blob();
  const a = Object.assign(document.createElement("a"), {
    href: URL.createObjectURL(blob),
    download: `extracted_documents.${format}`,
  });
  a.click();
  URL.revokeObjectURL(a.href);
  toast(`Downloaded ${records.length} row${records.length === 1 ? "" : "s"} as ${format.toUpperCase()}`);
}

// ---------------------------------------------------------------- events
const dz = $("#dropzone");
$("#fileInput").addEventListener("change", (e) => { processFiles(e.target.files); e.target.value = ""; });
["dragenter", "dragover"].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.add("over"); }));
["dragleave", "drop"].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.remove("over"); }));
dz.addEventListener("drop", (e) => processFiles(e.dataTransfer.files));

document.querySelectorAll(".sample").forEach((b) => b.addEventListener("click", () => processSample(b.dataset.sample)));
$("#runAll").addEventListener("click", async (e) => {
  e.target.disabled = true;
  for (const b of document.querySelectorAll(".sample")) await processSample(b.dataset.sample);
  e.target.disabled = false;
  toast("All samples processed");
});

$("#stepTabs").addEventListener("click", (e) => {
  const step = e.target.dataset?.step;
  if (!step) return;
  state.step = step;
  renderSteps(state.records[state.current]);
});

// Manual corrections flow straight into the spreadsheet
$("#fieldList").addEventListener("input", (e) => {
  if (!e.target.matches(".value-input")) return;
  const f = state.records[state.current].fields[+e.target.dataset.i];
  f.value = e.target.value.trim();
  f.valid = f.value !== "";
  f.confidence = 100; // human-verified
  renderSheet();
});
$("#fieldList").addEventListener("change", () => renderFields(state.records[state.current]));

$("#sheet tbody").addEventListener("click", (e) => {
  const tr = e.target.closest("tr[data-idx]");
  if (tr) select(+tr.dataset.idx);
});

$("#xlsxBtn").addEventListener("click", () => exportSheet("xlsx"));
$("#csvBtn").addEventListener("click", () => exportSheet("csv"));
$("#clearBtn").addEventListener("click", () => {
  state.records = [];
  state.current = -1;
  renderSheet();
  $("#stage").innerHTML = '<div class="empty"><p>Cleared. Upload a document or pick a sample.</p></div>';
  $("#stepTabs").innerHTML = $("#meta").innerHTML = "";
  $("#rawText").textContent = "No document processed yet.";
  document.querySelectorAll(".sample").forEach((b) => b.classList.remove("active"));
});
