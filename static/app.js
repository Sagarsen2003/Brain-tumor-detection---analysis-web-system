"use strict";
const $ = selector => document.querySelector(selector);
const all = selector => [...document.querySelectorAll(selector)];
const percent = n => n > 0 && n < 0.0005 ? "<0.1%" : (n * 100).toFixed(1) + "%";
const inconsistent = result => (result.label === "No tumor") !== (result.area === 0);
const regionSummary = result => (result.area ? percent(result.area) + " mask area" : "No region")
  + (inconsistent(result) ? " · Class and mask disagree" : "");
let scan = null, active = "DCN", showMask = true, requestId = 0;
let selection = null, analyzing = false;

// A running Flask instance can still serve its cached HTML after a static update.
const icon = $('link[rel="icon"]') || document.createElement("link");
icon.rel = "icon";
icon.href = "/static/favicon.svg?v=brain";
if (!icon.parentNode) document.head.append(icon);

const spinner = document.createElement("span");
spinner.className = "spinner";
spinner.setAttribute("aria-hidden", "true");
const message = document.createElement("p");
message.setAttribute("role", "status");
const analyzeButton = document.createElement("button");
analyzeButton.id = "analyze";
analyzeButton.type = "button";
analyzeButton.className = "primary";
analyzeButton.onclick = analyze;
$("#empty").replaceChildren(spinner, message, analyzeButton);

// Older local processes can cache the pre-audit comparison page until restart.
if (!$("#comparison").hasAttribute("data-screened")) {
  all("#comparison .performance, #comparison .tables").forEach(panel => panel.hidden = true);
  $("#comparison .intro p").textContent =
    "This server has the older test results in memory. Restart NeuroLens to load the screened comparison.";
}

// Only completed uploads live here. Keep the server's processed image, never the File.
const recent = [];
const recentButton = document.createElement("button");
recentButton.id = "recent";
recentButton.setAttribute("aria-haspopup", "dialog");
recentButton.innerHTML = `<svg class="icon" viewBox="0 0 24 24" aria-hidden="true">
  <path d="M3 5v5h5M3.5 10a8.5 8.5 0 1 1 1.8 7M12 7v5l3 2"/></svg>
  Recent searches<b hidden></b>`;
$("#guide").before(recentButton);
const historyDialog = document.createElement("dialog");
historyDialog.id = "history";
historyDialog.setAttribute("aria-labelledby", "history-title");
historyDialog.innerHTML = `
  <div class="row"><h2 id="history-title">Recent searches</h2>
    <button class="close" aria-label="Close recent searches">×</button></div>
  <p>Your last five analyzed uploads, newest first. Refreshing or closing this tab clears them.</p>
  <p id="no-history">Analyze an uploaded MRI to see its results here. Samples are excluded.</p>
  <ol id="history-list"></ol>
  <button id="clear-history" hidden>Clear history</button>`;
document.body.append(historyDialog);

function reopen(entry, destination) {
  historyDialog.close();
  clearScan();
  scan = entry;
  selection = {source: entry.source};
  showMask = true;
  location.hash = destination;
  route();
  refresh(true);
}

function renderHistory() {
  const badge = recentButton.querySelector("b");
  badge.textContent = recent.length;
  badge.hidden = $("#clear-history").hidden = recent.length === 0;
  $("#no-history").hidden = recent.length > 0;
  const list = $("#history-list");
  list.replaceChildren();
  for (const entry of recent) {
    const item = document.createElement("li");
    item.innerHTML = `
      <img alt="MRI preview">
      <div class="scan-info"><strong></strong><small></small></div>
      <div class="history-models"></div>
      <div class="history-actions">
        <button class="view-result">View results</button>
        <button class="compare-result">Compare</button>
      </div>`;
    item.querySelector("img").src = entry.image;
    item.querySelector("strong").textContent = entry.source;
    item.querySelector("small").textContent = entry.time;
    for (const name of ["CNN", "DCN"]) {
      const result = entry.predictions[name];
      const model = document.createElement("div");
      model.className = name;
      model.innerHTML = "<b></b><strong></strong><small></small>";
      model.querySelector("b").textContent = name;
      model.querySelector("strong").textContent = result.label + " · " + percent(Math.max(...result.scores));
      model.querySelector("small").textContent = regionSummary(result);
      item.querySelector(".history-models").append(model);
    }
    item.querySelector(".view-result").onclick = () => reopen(entry, "#analysis");
    item.querySelector(".compare-result").onclick = () => reopen(entry, "#comparison");
    list.append(item);
  }
}

recentButton.onclick = () => {
  historyDialog.showModal();
  historyDialog.scrollTop = 0;
};
$("#clear-history").onclick = () => {
  if (recent.includes(scan)) clearScan();
  recent.length = 0;
  renderHistory();
  historyDialog.querySelector(".close").focus();
};
renderHistory();

function route() {
  const comparing = location.hash === "#comparison";
  $("#analysis").hidden = comparing;
  $("#comparison").hidden = !comparing;
  for (const link of all("nav a")) {
    link.classList.toggle("selected", link.hash === (comparing ? "#comparison" : "#analysis"));
  }
  window.scrollTo(0, 0);
}

function refresh(animateScores = false) {
  $(".frame").hidden = $("#clear").hidden = !selection;
  $(".drop").hidden = !!selection;
  $("#output").hidden = $(".current").hidden = !scan;
  $("#empty").hidden = !!scan;
  spinner.hidden = !analyzing;
  $("#output").setAttribute("aria-busy", String(analyzing));
  $("#full").disabled = !selection;
  $("#raw").disabled = $("#overlay").disabled = !scan;
  analyzeButton.disabled = !selection || analyzing || !!scan;
  analyzeButton.textContent = analyzing ? "Analyzing…" : "Analyze";
  message.textContent = analyzing ? "Running CNN and DCN…" : selection
    ? "Your scan is ready. Click Analyze to run both models."
    : "Upload an MRI, drop it into the viewer, or choose a sample.";
  for (const btn of all("#models button")) {
    btn.disabled = !scan;
    btn.setAttribute("aria-pressed", btn.textContent === active);
  }
  $("#raw").setAttribute("aria-pressed", !showMask);
  $("#overlay").setAttribute("aria-pressed", showMask);
  $("#mask").hidden = !scan || !showMask;
  $(".current h2").textContent = scan ? "Current scan · " + scan.source : "Current scan";
  if (!scan) return;
  const {CNN, DCN} = scan.predictions;
  const out = scan.predictions[active];
  $("#image").src = scan.image;
  $("#mask").src = out.overlay;
  $("#dimensions").textContent = scan.size.join(" × ") + " px";
  $("#source").textContent = scan.source;
  $("#legend").hidden = !showMask || !out.area;
  $("#label").textContent = out.label;
  $("#agreement").textContent = CNN.label === DCN.label ? "Classes agree" : "Classes differ";
  $("#agreement").classList.toggle("differ", CNN.label !== DCN.label);
  const motion = animateScores && !window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
  all(".score").forEach((row, i) => {
    const fill = row.querySelector("i");
    fill.style.width = out.scores[i] * 100 + "%";
    if (motion) {
      fill.getAnimations?.().forEach(animation => animation.cancel());
      fill.animate?.([{transform:"scaleX(0)"}, {transform:"scaleX(1)"}], {
        duration: 720, delay: i * 55, easing: "cubic-bezier(.22,.8,.3,1)", fill: "backwards"
      });
    }
    row.querySelector("b").textContent = percent(out.scores[i]);
    row.classList.toggle("topScore", row.querySelector("span").textContent === out.label);
  });
  $("#location").textContent = out.location || "No region";
  $("#area").textContent = percent(out.area);
  $("#conflict").hidden = !inconsistent(out);
  $("#ref").src = $("#reference img").src = out.reference;
  $("#caption").textContent = out.label + " · BRISC 2025";
  $("#reference p").textContent = out.label + " · " + out.reference_id +
    ". This is a separate training image. Amber marks the dataset annotation.";
  $("#pair").replaceChildren();
  for (const [name, result] of Object.entries(scan.predictions)) {
    const tile = document.createElement("div");
    tile.innerHTML = '<div class="thumb"><img alt="Input MRI"><img alt="Prediction overlay"></div><div><small></small><strong></strong><p></p></div>';
    tile.querySelector("img").src = scan.image;
    tile.querySelector("img:last-child").src = result.overlay;
    tile.querySelector("small").textContent = name + " prediction";
    tile.querySelector("strong").textContent = result.label + " · " + percent(Math.max(...result.scores));
    tile.querySelector("p").textContent = (result.location ? result.location + " · " : "") + regionSummary(result);
    $("#pair").append(tile);
  }
}

function clearScan() {
  requestId++;
  selection = null;
  analyzing = showMask = false;
  scan = null;
  $("#file").value = "";
  $("#error").hidden = $(".working").hidden = $("#legend").hidden = true;
  all(".frame img, #ref, #reference img").forEach(el => el.removeAttribute("src"));
  all("#label, #agreement, #location, #area, #caption, #reference p, .score b").forEach(el => el.textContent = "");
  for (const row of all(".score")) {
    row.classList.remove("topScore");
    row.querySelector("i").style.width = "0%";
  }
  $("#pair").replaceChildren();
  $("#dimensions").textContent = "";
  $("#source").textContent = "MRI viewer";
  all(".samples button").forEach(b => b.classList.remove("chosen"));
  refresh();
}

function readPreview(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = () => reject(new Error("Could not read this image."));
    reader.readAsDataURL(file);
  });
}

async function selectScan(file, sample) {
  clearScan();
  const id = requestId;
  try {
    if (sample) {
      const reply = await fetch(sample.querySelector("img").src);
      if (!reply.ok) throw new Error("Could not load this sample.");
      file = await reply.blob();
    }
    if (!file || !file.size || file.size > 8388608 || !["image/jpeg", "image/png"].includes(file.type)) {
      throw new Error("Choose one JPG or PNG up to 8 MB.");
    }
    const preview = new Image();
    preview.src = await readPreview(file);
    await preview.decode().catch(() => { throw new Error("Could not read this JPG or PNG."); });
    if (id !== requestId) return;
    const {naturalWidth: width, naturalHeight: height} = preview;
    if (Math.min(width, height) < 64 || width * height > 12000000) {
      throw new Error("Use an image at least 64 pixels per side and up to 12 megapixels.");
    }
    selection = {file, isSample: !!sample, source: sample ? "Sample · " + sample.textContent : file.name};
    $("#image").src = preview.src;
    $("#source").textContent = selection.source;
    $("#dimensions").textContent = width + " × " + height + " px";
    sample?.classList.add("chosen");
    refresh();
  } catch (error) {
    if (id !== requestId) return;
    $("#error").textContent = error.message;
    $("#error").hidden = false;
  }
}

async function analyze() {
  if (!selection || analyzing || scan) return;
  const id = requestId;
  const {file, source, isSample} = selection;
  analyzing = true;
  $("#error").hidden = true;
  refresh();
  // Keep the spinner visible for fast local predictions without delaying slower ones.
  const minimumDisplay = new Promise(resolve => window.setTimeout(resolve, 500));
  try {
    const response = await fetch("/analyze", {method:"POST", body:file, headers:{"X-MRI-Request":"1"}});
    if (!response.headers.get("content-type")?.includes("json")) {
      if (response.status === 413) throw new Error("Choose an image up to 4.5 MB on the hosted deployment.");
      throw new Error("Analysis failed. Check the server connection.");
    }
    const data = await response.json();
    if (id !== requestId) return;
    if (!response.ok) throw new Error(data.error || "Analysis failed.");
    await minimumDisplay;
    if (id !== requestId) return;
    scan = data;
    scan.source = source;
    selection = {source};
    if (!isSample) {
      scan.time = new Date().toLocaleString(undefined, {dateStyle:"medium", timeStyle:"medium"});
      recent.unshift(scan);
      if (recent.length > 5) recent.pop();
      renderHistory();
    }
    showMask = true;
  } catch (error) {
    if (id !== requestId) return;
    $("#error").textContent = error.message;
    $("#error").hidden = false;
  } finally {
    if (id === requestId) {
      analyzing = false;
      refresh(!!scan);
    }
  }
}

$("#upload").onclick = $("#browse").onclick = () => $("#file").click();
$("#file").onchange = e => { if (e.target.files.length) return selectScan(e.target.files[0]); };
$("#clear").onclick = clearScan;
for (const b of all(".samples button")) b.onclick = () => selectScan(null, b);
for (const b of all("#models button")) b.onclick = () => {
  if (active === b.textContent) return;
  active = b.textContent;
  refresh(true);
};
$("#raw").onclick = () => { showMask = false; refresh(); };
$("#overlay").onclick = () => { showMask = true; refresh(); };
$("#full").onclick = () => {
  if (document.fullscreenElement) document.exitFullscreen();
  else if ($("#viewer").requestFullscreen) $("#viewer").requestFullscreen();
  else $("#viewer").classList.toggle("expanded");
};
$("#guide").onclick = () => $("#help").showModal();
$("#example").onclick = () => $("#reference").showModal();
for (const b of all(".close")) b.onclick = () => b.closest("dialog").close();
window.ondragover = e => { e.preventDefault(); $("#viewer").classList.add("drag"); };
window.ondragleave = () => $("#viewer").classList.remove("drag");
window.ondrop = e => {
  e.preventDefault();
  $("#viewer").classList.remove("drag");
  if (historyDialog.open) historyDialog.close();
  location.hash = "analysis";
  if (e.dataTransfer.files.length) return selectScan(e.dataTransfer.files[0]);
};
window.onhashchange = route;
route();
clearScan();
