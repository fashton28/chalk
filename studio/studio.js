"use strict";
// Sizes are in the model's page units, where a small letter is about 60 high.
const WIDTH = 2400, MARGIN = 150, ABOVE = 130, BELOW = 80, LEADING = 30, MIN_HEIGHT = 1500, PEN = 5.5;
const $ = (id) => document.getElementById(id), svg = $("page");
let words = [], gaps = [50], running = null, hand = null;

const chosen = (name) => document.querySelector(`input[name="${name}"]:checked`).value;
const make = (tag, attributes, parent) => {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, value);
  parent?.append(node);
  return node;
};

function say(message, bad = false) {
  $("status").textContent = message;
  $("status").classList.toggle("bad", bad);
}

// A smooth line through every point. The encoder keeps few points on gentle curves, so straight lines would look angular.
function path(points) {
  const at = (p) => `${p[0].toFixed(1)} ${p[1].toFixed(1)}`;
  if (points.length === 1) return `M${at(points[0])}h.1`;
  const far = (a, b) => Math.max(Math.sqrt(Math.hypot(b[0] - a[0], b[1] - a[1])), 1e-3);
  let d = `M${at(points[0])}`;
  for (let i = 0; i + 1 < points.length; i++) {
    const b = points[i], c = points[i + 1], a = points[i - 1] ?? b, e = points[i + 2] ?? c;
    const before = far(a, b), here = far(b, c), after = far(c, e);
    // Centripetal Catmull-Rom: unlike the plain kind it makes no loops where points are unevenly spaced.
    const one = [0, 1].map((k) => a === b ? b[k]
      : (before ** 2 * c[k] - here ** 2 * a[k] + (2 * before ** 2 + 3 * before * here + here ** 2) * b[k]) / (3 * before * (before + here)));
    const two = [0, 1].map((k) => c === e ? c[k]
      : (after ** 2 * b[k] - here ** 2 * e[k] + (2 * after ** 2 + 3 * after * here + here ** 2) * c[k]) / (3 * after * (after + here)));
    d += `C${at(one)} ${at(two)} ${at(c)}`;
  }
  return d;
}

function extent(strokes) {
  let right = 0, top = 0, bottom = 0;
  for (const [x, y] of strokes.flat()) { right = Math.max(right, x); top = Math.min(top, y); bottom = Math.max(bottom, y); }
  return { right, top, bottom };
}

// Where every word goes: wrapped to the paper, with taller rows where math needs them. Only math makes a row taller, so
// that a long tail on a late word never moves what is already written.
const tall = (word) => word.kind === "math";
function layout() {
  const rows = [];
  let row = null, x = 0;
  words.forEach((word, i) => {
    word.size = word.options ? extent(word.options[word.pick] ?? []) : { right: Math.min(48 * word.text.length, 900), top: -60, bottom: 0 };
    const gap = word.joined ? 12 : gaps[(i * 7919) % gaps.length];
    const start = !row || word.line !== row.line;
    if (start) for (let n = row ? row.line + 1 : 0; n < word.line; n++) rows.push({ line: n, words: [] });
    if (start || (!word.joined && x + gap + word.size.right > WIDTH - 2 * MARGIN)) {
      rows.push(row = { line: word.line, words: [] });
      x = 0;
    } else x += gap;
    word.x = MARGIN + x;
    word.row = row;
    x += word.size.right;
    row.words.push(word);
  });
  let y = MARGIN - 40;
  for (const r of rows) {
    if (!r.words.length) { y += (ABOVE + BELOW + LEADING) * (chosen("paper") === "lined" ? 1 : 0.5); continue; }
    const above = Math.max(ABOVE, ...r.words.filter(tall).map((w) => -w.size.top)), below = Math.max(BELOW, ...r.words.filter(tall).map((w) => w.size.bottom));
    y += above;
    r.y = y;
    for (const w of r.words) w.y = y;
    y += below + LEADING * (r.words.some((w) => w.kind === "math") ? 2 : 1);
  }
  return { rows, height: Math.max(MIN_HEIGHT, y + MARGIN - 40) };
}

// Words keep their node for as long as they look the same, so that moving one does not restart its animation.
const paper = make("g", {}, svg), ink = make("g", {}, svg);
function draw() {
  const { rows, height } = layout();
  svg.setAttribute("viewBox", `0 0 ${WIDTH} ${height}`);
  paper.replaceChildren();
  make("rect", { width: WIDTH, height, fill: "#fff" }, paper);
  if (chosen("paper") === "lined") {
    const step = ABOVE + BELOW + LEADING;
    let y = rows.at(-1)?.y ?? MARGIN - 40 + ABOVE;
    const lines = rows.length ? rows.filter((r) => r.y).map((r) => r.y) : [y];
    while ((y += step) < height - 60) lines.push(y);
    for (const at of lines) make("path", { d: `M0 ${at + 6}H${WIDTH}`, stroke: "#c9d6ea", "stroke-width": 3 }, paper);
  }
  for (const word of words) {
    const looks = word.options ? word.pick : "waiting";
    if (word.looks !== looks) {
      const focused = word.node === document.activeElement, old = word.node;
      word.node = nodeFor(word);
      word.looks = looks;
      old ? old.replaceWith(word.node) : ink.append(word.node);
      if (focused) word.node.focus({ preventScroll: true });
    }
    word.node.setAttribute("transform", `translate(${word.x.toFixed(1)} ${word.y.toFixed(1)})`);
  }
  ink.setAttribute("stroke", chosen("ink"));
  startPen();
}

function nodeFor(word) {
  const node = make("g", {}), { right, top, bottom } = word.size;
  word.strokes = [];
  word.at = 0; // the stroke the pen is on
  word.time = 0; // how long it has been on it
  if (!word.options) {
    make("rect", { class: "waiting", stroke: "none", y: -44, width: right, height: 40, rx: 12 }, node);
    return node;
  }
  if (word.options.length > 1) {
    node.classList.add("word");
    for (const [name, value] of Object.entries({ tabindex: 0, role: "button", "aria-label": `${word.text}. Try another version` })) node.setAttribute(name, value);
    node.onclick = () => swap(word);
    node.onkeydown = (event) => { if (event.key === "Enter" || event.key === " ") { event.preventDefault(); swap(word); } };
  }
  make("rect", { class: "hit", fill: "none", stroke: "none", x: -18, y: top - 18, width: right + 36, height: bottom - top + 36, rx: 14 }, node);
  let from = null;
  for (const points of word.options[word.pick] ?? []) {
    const line = make("path", { class: "ink", d: path(points), fill: "none", "stroke-width": PEN, "stroke-linecap": "round", "stroke-linejoin": "round", visibility: "hidden" }, node);
    word.strokes.push({ line, ...timing(points, from) });
    from = points.at(-1);
  }
  return node;
}

// ---- The pen: one stroke at a time, point by point, in the order in which the model wrote them ----
const SPEEDS = { natural: 1, fast: 4, instant: Infinity };
const PER_UNIT = 1 / 1500, PER_POINT = 0.006, LIFT = 0.05, BETWEEN_WORDS = 0.1; // seconds at natural speed
let frame = 0, last = 0, penIsDone = [];

// When the pen reaches each point. Curves have more points than straight lines, so it slows down in them, as a hand does.
function timing(points, from) {
  const apart = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
  const lift = from ? LIFT + apart(from, points[0]) * PER_UNIT / 2 : BETWEEN_WORDS;
  const times = [lift], lengths = [0];
  for (let i = 1; i < points.length; i++) {
    const step = apart(points[i - 1], points[i]);
    times.push(times[i - 1] + step * PER_UNIT + PER_POINT);
    lengths.push(lengths[i - 1] + step);
  }
  return { times, lengths };
}

function inkUpTo({ line, times, lengths }, time) {
  const whole = lengths.at(-1);
  if (time >= times.at(-1) || !whole) {
    for (const name of ["pathLength", "stroke-dasharray", "stroke-dashoffset", "visibility"]) line.removeAttribute(name);
    return;
  }
  if (time <= times[0]) return;
  let i = 1;
  while (times[i] < time) i++;
  const done = lengths[i - 1] + (lengths[i] - lengths[i - 1]) * (time - times[i - 1]) / (times[i] - times[i - 1]);
  line.setAttribute("visibility", "visible");
  line.setAttribute("pathLength", 1);
  line.setAttribute("stroke-dasharray", "1 2");
  line.setAttribute("stroke-dashoffset", 1 - done / whole);
}

const isWritten = (word) => word.options && word.at >= word.strokes.length;
// Math that has not arrived could still make its row taller, so the pen waits for it before starting the row.
const canWrite = (word) => word.options && !word.row.words.some((other) => tall(other) && !other.options);

function movePen(now) {
  const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
  let left = Math.min((now - last) / 1000, 0.05) * (still ? Infinity : SPEEDS[chosen("speed")]);
  if (Number.isNaN(left)) left = Infinity;
  last = now;
  let word;
  while ((word = words.find((w) => !isWritten(w))) && canWrite(word) && left > 0) {
    const stroke = word.strokes[word.at], rest = stroke.times.at(-1) - word.time;
    if (left < rest) {
      word.time += left;
      inkUpTo(stroke, word.time);
      left = 0;
    } else {
      inkUpTo(stroke, Infinity);
      left -= rest;
      word.at++;
      word.time = 0;
    }
  }
  for (const w of words) w.node.classList.toggle("next", w === word && !w.options);
  if (running && words.length) say(`${words.filter(isWritten).length} of ${words.length} written`);
  frame = word ? requestAnimationFrame(movePen) : 0;
  if (!word) for (const tell of penIsDone.splice(0)) tell();
}
function startPen() {
  if (frame || words.every(isWritten)) return;
  last = performance.now();
  frame = requestAnimationFrame(movePen);
}
const penToFinish = (signal) => new Promise((resolve, reject) => {
  if (words.every(isWritten)) return resolve();
  penIsDone.push(resolve);
  signal.addEventListener("abort", reject);
});

const post = (page, body, signal) => fetch(page, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body), signal });

function swap(word) {
  word.pick = (word.pick + 1) % word.options.length;
  draw();
  // Once it is left alone, remember the choice for the next time this word comes up.
  clearTimeout(word.settling);
  const choice = { hand, kind: word.kind, text: word.text, id: word.ids[word.pick] };
  word.settling = setTimeout(() => post("/prefer", choice).catch(() => {}), 1500);
}

// A head start: every finished word is sent off while the rest is still being typed.
let typing = 0, sent = "";
function headStart() {
  clearTimeout(typing);
  typing = setTimeout(() => {
    let text = $("text").value.replace(/\S+$/, "");
    const line = text.slice(text.lastIndexOf("\n") + 1);
    if (line.split("$").length % 2 === 0) text = text.slice(0, text.lastIndexOf("$")); // math that is not closed yet
    const body = { text, quality: chosen("quality"), hand: chosen("hand") }, now = JSON.stringify(body);
    if (!text.trim() || now === sent) return;
    sent = now;
    post("/prepare", body).catch(() => {});
  }, 300);
}

// One card per person, with something they really wrote. The last choice is remembered.
async function listHands() {
  const reply = await fetch("/hands");
  if (!reply.ok) throw new Error("The list of handwriting could not be loaded.");
  const hands = await reply.json(), last = localStorage.getItem("hand");
  const first = hands.some((h) => h.id === last) ? last : hands[0].id;
  for (const hand of hands) {
    const label = document.createElement("label"), input = document.createElement("input");
    Object.assign(input, { type: "radio", name: "hand", value: hand.id, checked: hand.id === first });
    input.onchange = () => { localStorage.setItem("hand", hand.id); headStart(); };
    const all = hand.strokes.flat(), xs = all.map((p) => p[0]), ys = all.map((p) => p[1]), left = Math.min(...xs) - 5, top = Math.min(...ys) - 5;
    const sample = make("svg", { viewBox: `${left} ${top} ${Math.max(...xs) - left + 5} ${Math.max(...ys) - top + 5}`, preserveAspectRatio: "xMinYMid meet", "aria-hidden": true });
    for (const stroke of hand.strokes) make("path", { d: path(stroke) }, sample);
    label.append(input, sample, hand.name);
    $("hands").append(label);
  }
  $("hands").querySelector(":checked").scrollIntoView({ block: "nearest" });
}

async function write(text, quality, signal) {
  const reply = await post("/write", { text, quality, hand }, signal);
  if (!reply.ok) throw new Error(await reply.text());
  const reader = reply.body.pipeThrough(new TextDecoderStream()).getReader();
  let rest = "", finished = false;
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    const lines = (rest + value).split("\n");
    rest = lines.pop();
    for (const line of lines) {
      const news = JSON.parse(line);
      if (news.error) throw new Error(news.error);
      if (news.done) finished = true;
      if (news.items) {
        gaps = news.gaps;
        words = news.items.map((item) => ({ ...item, pick: 0 }));
      }
      if (news.options) {
        Object.assign(words[news.index], news);
      }
    }
    draw();
  }
  if (!finished) throw new Error("The connection was lost before the end. Is chalk still running?");
}

// ---- Asking: a model answers in text, which can be checked and changed, and is then written like any other text ----
let answered = null; // the question that the answer on the page belongs to
const drafts = { text: "", ask: "" };
const mode = () => chosen("mode");
const mustAsk = () => mode() === "ask" && ($("question").value.trim() !== answered || !$("text").value.trim());

function showMode() {
  const asking = mode() === "ask";
  $("asking").hidden = $("care").hidden = !asking;
  $("writing").hidden = asking && answered === null;
  $("label").textContent = asking ? "The answer, which you can edit" : "Write this by hand";
  if (!running) $("go").textContent = mustAsk() ? "Answer by hand" : "Write it";
}

async function answer(question, signal) {
  const reply = await post("/ask", { text: question, hand }, signal), text = await reply.text();
  if (!reply.ok) throw new Error(text);
  return text;
}

$("form").onsubmit = async (event) => {
  event.preventDefault();
  if (running) return running.abort();
  const asking = mustAsk(), field = $(asking ? "question" : "text"), question = $("question").value.trim();
  if (!field.value.trim()) { say(asking ? "Type a question first." : "Type something to write first.", true); return field.focus(); }
  const control = running = new AbortController();
  words = [];
  ink.replaceChildren();
  hand = chosen("hand");
  draw();
  $("after").hidden = true;
  $("empty").hidden = true;
  $("go").textContent = "Stop";
  for (const input of document.querySelectorAll('input[name="mode"]')) input.disabled = true;
  say(asking ? "Working out the answer..." : "Starting...");
  try {
    if (asking) {
      $("text").value = await answer(question, control.signal);
      answered = question;
      showMode();
      say("Starting...");
    }
    await write($("text").value, chosen("quality"), control.signal);
    await penToFinish(control.signal);
    const missing = words.filter((w) => !w.options.length).map((w) => w.text);
    const doubtful = [...new Set(words.filter((w) => w.doubtful).map((w) => w.text))];
    if (missing.length) say(`Could not write: ${missing.join(", ")}`, true); 
    else if (doubtful.length) say(`Done, but check these words: ${doubtful.join(", ")}`, true);
    else say("Done.");
  } catch (error) {
    if (control.signal.aborted) say("Stopped.");
    else say(error instanceof TypeError ? "chalk is not running. Start it again in the terminal." : error.message, true);
  }
  running = null;
  if (!words.every(isWritten)) { // stopped or failed: keep only what is on the paper
    words.filter((w) => !isWritten(w)).forEach((w) => w.node?.remove());
    words = words.filter(isWritten);
    draw();
  }
  for (const input of document.querySelectorAll('input[name="mode"]')) input.disabled = false;
  showMode();
  $("after").hidden = !words.length;
  $("empty").hidden = words.length > 0;
};
$("text").onkeydown = $("question").onkeydown = (event) => { if (event.key === "Enter" && (event.metaKey || event.ctrlKey)) $("form").requestSubmit(); };
$("text").oninput = () => { headStart(); showMode(); };
$("question").oninput = showMode;
let shown = "text";
for (const input of document.querySelectorAll('input[name="mode"]')) {
  input.onchange = () => { // each side keeps its own text
    drafts[shown] = $("text").value;
    shown = mode();
    $("text").value = drafts[shown];
    say("");
    showMode();
    $(shown === "ask" ? "question" : "text").focus();
  };
}
showMode();
for (const input of document.querySelectorAll('input[name="speed"]')) {
  input.checked = input.value === (localStorage.getItem("speed") ?? "natural");
  input.onchange = () => localStorage.setItem("speed", input.value);
}
for (const input of document.querySelectorAll('input[name="quality"]')) input.onchange = headStart;
for (const input of document.querySelectorAll('input[name="paper"], input[name="ink"]')) input.onchange = draw;

function picture() {
  const copy = svg.cloneNode(true), [, , width, height] = svg.getAttribute("viewBox").split(" ");
  for (const box of copy.querySelectorAll(".hit")) box.remove();
  for (const node of copy.querySelectorAll("g, .ink")) for (const name of ["class", "style", "tabindex", "role", "aria-label"]) node.removeAttribute(name);
  for (const [name, value] of Object.entries({ xmlns: "http://www.w3.org/2000/svg", width, height })) copy.setAttribute(name, value);
  copy.removeAttribute("id");
  return { width: Number(width), height: Number(height), blob: new Blob([new XMLSerializer().serializeToString(copy)], { type: "image/svg+xml" }) };
}
function save(blob, name) {
  const link = Object.assign(document.createElement("a"), { href: URL.createObjectURL(blob), download: name });
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 10000);
}
$("svg").onclick = () => save(picture().blob, "handwriting.svg");
$("png").onclick = async () => {
  const { width, height, blob } = picture(), image = new Image();
  image.src = URL.createObjectURL(blob);
  await image.decode();
  const canvas = Object.assign(document.createElement("canvas"), { width, height });
  canvas.getContext("2d").drawImage(image, 0, 0, width, height);
  URL.revokeObjectURL(image.src);
  canvas.toBlob((png) => save(png, "handwriting.png"), "image/png");
};
draw();
listHands().catch((error) => say(error.message, true));
