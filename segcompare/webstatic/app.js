// segcompare web interface: collect files, start a run, follow it, show the results.
"use strict";

const EXTENSIONS = [".nii.gz", ".nii", ".mha", ".nrrd"];
const groups = { ref: new Map(), test: new Map() };   // file name -> File
let mappings = [];

const $ = (id) => document.getElementById(id);

// Same rule as segcompare.compare.case_id: "004.nii.gz" -> "004"
const caseId = (name) => name.split(".")[0];
const supported = (name) => !name.startsWith(".") && EXTENSIONS.some((e) => name.toLowerCase().endsWith(e));
const sizeText = (bytes) => bytes > 1e6 ? `${(bytes / 1e6).toFixed(1).replace(".", ",")} MB` : `${Math.ceil(bytes / 1e3)} kB`;

// ---------------------------------------------------------------- drop zones

// A dropped folder arrives as a directory entry: read it recursively.
function readEntry(entry) {
  if (entry.isFile) return new Promise((ok, fail) => entry.file((f) => ok([f]), fail));
  if (!entry.isDirectory) return Promise.resolve([]);
  const reader = entry.createReader();
  return new Promise((ok, fail) => {
    const all = [];
    const next = () => reader.readEntries(async (batch) => {   // returns at most ~100 per call
      if (!batch.length) {
        const nested = await Promise.all(all.map(readEntry));
        ok(nested.flat());
      } else { all.push(...batch); next(); }
    }, fail);
    next();
  });
}

async function droppedFiles(event) {
  const items = [...(event.dataTransfer.items || [])];
  const entries = items.map((i) => i.webkitGetAsEntry && i.webkitGetAsEntry()).filter(Boolean);
  if (entries.length) return (await Promise.all(entries.map(readEntry))).flat();
  return [...event.dataTransfer.files];
}

function addFiles(group, files) {
  let skipped = 0;
  for (const f of files) {
    if (supported(f.name)) groups[group].set(f.name, f);
    else skipped++;
  }
  render();
  if (skipped) $("start-hint").textContent = `${skipped} Datei(en) übersprungen (kein unterstütztes Format).`;
}

function setupZone(group) {
  const zone = $(`zone-${group}`), input = $(`input-${group}`);
  zone.addEventListener("click", (e) => { if (!e.target.closest(".remove")) input.click(); });
  zone.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); input.click(); } });
  input.addEventListener("change", () => { addFiles(group, input.files); input.value = ""; });
  zone.addEventListener("dragover", (e) => { e.preventDefault(); zone.classList.add("over"); });
  zone.addEventListener("dragleave", () => zone.classList.remove("over"));
  zone.addEventListener("drop", async (e) => {
    e.preventDefault();
    zone.classList.remove("over");
    addFiles(group, await droppedFiles(e));
  });
}

// ---------------------------------------------------------------- display

function render() {
  const refCases = new Set([...groups.ref.keys()].map(caseId));
  const testCases = new Set([...groups.test.keys()].map(caseId));
  for (const group of ["ref", "test"]) {
    const other = group === "ref" ? testCases : refCases;
    const list = $(`list-${group}`);
    list.innerHTML = "";
    for (const [name, f] of [...groups[group]].sort()) {
      const li = document.createElement("li");
      li.className = other.has(caseId(name)) ? "paired" : "single";
      li.innerHTML = `<span class="name"></span><span class="size">${sizeText(f.size)}</span><button class="remove" title="entfernen">×</button>`;
      li.querySelector(".name").textContent = name;
      li.querySelector(".remove").addEventListener("click", () => { groups[group].delete(name); render(); });
      list.appendChild(li);
    }
    $(`zone-${group}`).classList.toggle("filled", groups[group].size > 0);
  }
  const pairs = [...refCases].filter((c) => testCases.has(c)).sort();
  const lonely = [...refCases, ...testCases].filter((c) => !(refCases.has(c) && testCases.has(c)));
  const box = $("pairs");
  box.innerHTML = "";
  if (pairs.length) {
    const p = document.createElement("p");
    p.className = "ok";
    p.textContent = `✓ ${pairs.length} Fallpaar${pairs.length > 1 ? "e" : ""}: ${pairs.join(", ")}`;
    box.appendChild(p);
  }
  if (lonely.length) {
    const p = document.createElement("p");
    p.className = "warn";
    p.textContent = `Ohne Partner (wird übersprungen): ${[...new Set(lonely)].sort().join(", ")}`;
    box.appendChild(p);
  }
  updateStart(pairs.length);
}

function updateStart(pairCount = null) {
  if (pairCount === null) {
    const ref = new Set([...groups.ref.keys()].map(caseId));
    pairCount = [...groups.test.keys()].map(caseId).filter((c) => ref.has(c)).length;
  }
  const own = $("mapping").value === "__own__";
  const mappingOk = !own || $("mapping-file").files.length > 0;
  $("start").disabled = !(pairCount && mappingOk) || running;
  $("start-hint").textContent = !pairCount ? "Mindestens ein Fallpaar nötig."
    : !mappingOk ? "Bitte eigene Zuordnungsdatei wählen." : "";
}

async function loadMappings() {
  mappings = await (await fetch("/api/mappings")).json();
  const select = $("mapping");
  for (const m of mappings) select.add(new Option(m.name, m.file));
  select.add(new Option("Eigene Zuordnungsdatei …", "__own__"));
  // Prefer the mapping with S1 (best agreement of the definitions)
  const best = mappings.find((m) => /S1/.test(m.file));
  if (best) select.value = best.file;
  showMapping();
}

function showMapping() {
  const value = $("mapping").value;
  $("own-label").hidden = value !== "__own__";
  const m = mappings.find((x) => x.file === value);
  $("structures").textContent = m ? `Strukturen: ${m.structures.join(", ")}` : "";
  updateStart();
}

// ---------------------------------------------------------------- run

let running = false;

function start() {
  const form = new FormData();
  for (const f of groups.ref.values()) form.append("ref", f, f.name);
  for (const f of groups.test.values()) form.append("test", f, f.name);
  const mapping = $("mapping").value;
  if (mapping === "__own__") form.append("mapping_file", $("mapping-file").files[0]);
  else form.append("mapping", mapping);
  form.append("tolerance", $("tolerance").value);
  form.append("min_fragment_ml", $("min-ml").value);
  form.append("maps", $("maps").checked ? "1" : "0");
  form.append("fragments", $("fragments").checked ? "1" : "0");

  running = true;
  updateStart();
  $("progress").hidden = false;
  $("results").hidden = true;
  $("log").textContent = "";
  setBar(0);
  $("status").textContent = "Dateien werden übertragen …";

  // XMLHttpRequest instead of fetch: only it reports upload progress
  const xhr = new XMLHttpRequest();
  xhr.open("POST", "/api/jobs");
  xhr.upload.onprogress = (e) => {
    if (e.lengthComputable) {
      setBar(10 * e.loaded / e.total);
      $("status").textContent = `Dateien werden übertragen … ${Math.round(100 * e.loaded / e.total)} %`;
    }
  };
  xhr.onload = () => {
    const body = JSON.parse(xhr.responseText || "{}");
    if (xhr.status !== 202) return fail(body.error || `Fehler ${xhr.status}`);
    follow(body.id, body.pairs.length);
  };
  xhr.onerror = () => fail("Verbindung zum Server verloren. Läuft segcompare noch im Terminal?");
  xhr.send(form);
}

function setBar(percent) { $("bar-fill").style.width = `${Math.max(0, Math.min(100, percent))}%`; }

function fail(message) {
  running = false;
  $("status").innerHTML = "";
  const p = document.createElement("span");
  p.className = "error";
  p.textContent = `✖ ${message}`;
  $("status").appendChild(p);
  updateStart();
}

async function follow(id, total) {
  let since = 0, casesDone = 0;
  $("status").textContent = "Auswertung läuft …";
  for (;;) {
    let job;
    try {
      job = await (await fetch(`/api/jobs/${id}?since=${since}`)).json();
    } catch (e) {
      return fail("Verbindung zum Server verloren. Läuft segcompare noch im Terminal?");
    }
    since = job.log_total;
    for (const line of job.log) {
      $("log").textContent += line + "\n";
      const m = /^\[(\d+)\/(\d+)\] Fall (.+) …/.exec(line);
      if (m) {
        casesDone = Number(m[1]) - 1;
        $("status").textContent = `Fall ${m[3]} (${m[1]} von ${m[2]}) …`;
      } else if (/3D-Ansicht wird erstellt/.test(line)) {
        casesDone = total;
        $("status").textContent = "3D-Ansicht und Bericht werden erstellt …";
      }
    }
    if (job.state === "queued") $("status").textContent = "Wartet, bis die vorige Auswertung fertig ist …";
    setBar(10 + 85 * casesDone / Math.max(total, 1));
    if (job.state === "done") return showResults(job);
    if (job.state === "error") return fail(job.error);
    await new Promise((r) => setTimeout(r, 1000));
  }
}

function showResults(job) {
  running = false;
  setBar(100);
  $("status").textContent = `✓ Fertig nach ${String(job.seconds).replace(".", ",")} s · ${job.pairs.length} Fallpaar(e) · ${job.mapping}`;
  const labels = {
    report: ["📄 Bericht öffnen", true], viewer: ["🧊 3D-Ansicht öffnen", true],
    table: ["⬇ ergebnisse.csv", false], stats: ["⬇ statistik.csv", false], fragments: ["⬇ fragmente.csv", false],
  };
  const links = $("result-links");
  links.innerHTML = "";
  for (const [kind, [text, open]] of Object.entries(labels)) {
    if (!job.files[kind]) continue;
    const a = document.createElement("a");
    a.href = job.files[kind];
    a.textContent = text;
    a.className = open ? "primary" : "";
    if (open) a.target = "_blank"; else a.download = "";
    links.appendChild(a);
  }
  $("folder").textContent = `Gespeichert in: ${job.folder}`;
  $("report").src = job.files.report;
  $("results").hidden = false;
  $("results").scrollIntoView({ behavior: "smooth" });
  updateStart();
}

// ---------------------------------------------------------------- setup

setupZone("ref");
setupZone("test");
$("mapping").addEventListener("change", showMapping);
$("mapping-file").addEventListener("change", () => updateStart());
$("start").addEventListener("click", start);
// A file dropped next to a zone must not open in the browser and leave the page
window.addEventListener("dragover", (e) => e.preventDefault());
window.addEventListener("drop", (e) => e.preventDefault());
loadMappings();
render();
