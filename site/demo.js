const pad = document.getElementById("pad"), kept = document.getElementById("kept");
const text = document.getElementById("text"), counts = document.getElementById("counts");
const slider = document.getElementById("tolerance"), context = pad.getContext("2d");
let strokes = [], drawing = null, isExample = true;

// "x = 2", so the page has something to show before anyone draws.
function example(width, height) {
  const curve = (n, f) => Array.from({ length: n + 1 }, (_, i) => f(i / n));
  const wobble = (t, k) => 0.012 * Math.sin(9 * t + k);
  const unit = [
    curve(28, (t) => [t * 0.62, t * 0.8 + wobble(t, 0) + 0.07 * Math.sin(Math.PI * 2 * t)]),
    curve(28, (t) => [0.62 - t * 0.64, 0.02 + t * 0.8 + wobble(t, 2)]),
    curve(22, (t) => [1.05 + t * 0.62, 0.3 + wobble(t, 1)]),
    curve(22, (t) => [1.07 + t * 0.6, 0.53 + wobble(t, 3)]),
    [
      ...curve(26, (t) => [2.36 - 0.27 * Math.cos(Math.PI * 1.2 * t), 0.22 - 0.27 * Math.sin(Math.PI * 1.2 * t)]),
      ...curve(20, (t) => [2.578 - t * 0.5, 0.379 + t * 0.43]).slice(1),
      ...curve(18, (t) => [2.078 + t * 0.62, 0.809 + 0.03 * Math.sin(Math.PI * 2 * t)]).slice(1),
    ],
  ];
  const size = Math.min(width / 3.6, height / 1.6);
  const left = (width - 2.72 * size) / 2, top = (height - 0.8 * size) / 2;
  return unit.map((s) => s.map(([x, y]) => [left + x * size, top + y * size]));
}

function paint() {
  const ratio = window.devicePixelRatio || 1;
  context.setTransform(ratio, 0, 0, ratio, 0, 0);
  context.clearRect(0, 0, pad.width, pad.height);
  context.strokeStyle = context.fillStyle = getComputedStyle(document.body).color;
  context.lineWidth = 3;
  context.lineCap = context.lineJoin = "round";
  for (const stroke of strokes) {
    context.beginPath();
    context.moveTo(...stroke[0]);
    for (const point of stroke) context.lineTo(...point);
    context.stroke();
  }
}

const plural = (n, word) => `${n.toLocaleString()} ${word}${n === 1 ? "" : "s"}`;

function encodeAll() {
  document.getElementById("tolerance-value").textContent = Number(slider.value).toFixed(1);
  kept.replaceChildren();
  text.replaceChildren();
  if (!strokes.length) {
    counts.textContent = "";
    text.textContent = "The text for each stroke appears here.";
    return;
  }
  const encoded = Ink.encodePoints(strokes, Number(slider.value)), points = encoded.flat();
  const right = Math.max(...points.map((p) => p[0])), bottom = Math.max(...points.map((p) => p[1]));
  const border = 0.12 * Math.max(right, bottom) + 4;
  kept.setAttribute("viewBox", `${10 - border} ${10 - border} ${right - 10 + 2 * border} ${bottom - 10 + 2 * border}`);
  const add = (d, name) => {
    const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
    path.setAttribute("d", d);
    if (name) path.setAttribute("class", name);
    kept.append(path);
  };
  for (const stroke of encoded) add("M" + stroke.map((p) => p.join(" ")).join("L") + (stroke.length === 1 ? "h0" : ""));
  add(points.map((p) => `M${p.join(" ")}h0`).join(""), "dot");

  encoded.forEach((stroke, i) => {
    if (i) text.append("\n");
    for (const point of stroke) {
      const [x, y] = point.map((v) => String(v).padStart(3, "0")), span = document.createElement("span");
      span.className = "x";
      span.textContent = x;
      text.append(span, y);
    }
  });
  const recorded = strokes.reduce((n, s) => n + s.length, 0), tokens = 2 * points.length + encoded.length - 1;
  counts.textContent = `${recorded.toLocaleString()} → ${plural(points.length, "point")}, ${plural(tokens, "token")}`;
}

function position(event) {
  const box = pad.getBoundingClientRect();
  return [event.clientX - box.left, event.clientY - box.top];
}

pad.addEventListener("pointerdown", (event) => {
  if (drawing || event.button) return;
  event.preventDefault();
  if (isExample) { strokes = []; isExample = false; }
  try { pad.setPointerCapture(event.pointerId); } catch { /* the pointer is already gone */ }
  drawing = { id: event.pointerId, points: [position(event)] };
  strokes.push(drawing.points);
  paint();
});
pad.addEventListener("pointermove", (event) => {
  if (event.pointerId !== drawing?.id) return;
  const moves = event.getCoalescedEvents?.() ?? [];
  for (const move of moves.length ? moves : [event]) drawing.points.push(position(move));
  paint();
});
for (const name of ["pointerup", "pointercancel"]) {
  pad.addEventListener(name, (event) => {
    if (event.pointerId !== drawing?.id) return;
    drawing = null;
    encodeAll();
  });
}
document.getElementById("clear").addEventListener("click", () => {
  strokes = [];
  isExample = false;
  paint();
  encodeAll();
});
slider.addEventListener("input", encodeAll);
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", paint);
new ResizeObserver(() => {
  const ratio = window.devicePixelRatio || 1;
  pad.width = Math.round(pad.clientWidth * ratio);
  pad.height = Math.round(pad.clientHeight * ratio);
  if (isExample) { strokes = example(pad.clientWidth, pad.clientHeight); encodeAll(); }
  paint();
}).observe(pad);
