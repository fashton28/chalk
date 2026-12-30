// The stroke encoder from chalk/ink.py, in the browser. tests/test_site.py checks that the two agree.
(function (root) {
  const PAGE = 1000, MARGIN = 10, STROKE_SIZE = 60, TOLERANCE = 1.5;

  const median = (values) => {
    const v = [...values].sort((a, b) => a - b), m = v.length >> 1;
    return v.length % 2 ? v[m] : (v[m - 1] + v[m]) / 2;
  };
  const box = (points) => {
    let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
    for (const [x, y] of points) {
      x0 = Math.min(x0, x); y0 = Math.min(y0, y); x1 = Math.max(x1, x); y1 = Math.max(y1, y);
    }
    return { x0, y0, x1, y1, extent: Math.max(x1 - x0, y1 - y0) };
  };
  // Python rounds halves to the nearest even number, so do the same here.
  const rint = (v) => {
    const f = Math.floor(v), d = v - f;
    return d < 0.5 ? f : d > 0.5 ? f + 1 : f % 2 ? f + 1 : f;
  };

  function toPage(strokes) {
    const all = box(strokes.flat());
    const typical = STROKE_SIZE / Math.max(median(strokes.map((s) => box(s).extent)), 1e-6);
    const scale = Math.min(typical, (PAGE - 1 - 2 * MARGIN) / Math.max(all.extent, 1e-6));
    return strokes.map((s) => s.map(([x, y]) => [(x - all.x0) * scale + MARGIN, (y - all.y0) * scale + MARGIN]));
  }

  function distance([px, py], [ax, ay], [bx, by]) {
    const dx = bx - ax, dy = by - ay, l2 = dx * dx + dy * dy;
    const t = l2 ? Math.min(1, Math.max(0, ((px - ax) * dx + (py - ay) * dy) / l2)) : 0;
    return Math.hypot(px - ax - t * dx, py - ay - t * dy);
  }

  function simplify(stroke, tolerance = TOLERANCE) {
    const keep = new Set([0, stroke.length - 1]), pending = [[0, stroke.length - 1]];
    while (pending.length) {
      const [first, last] = pending.pop();
      let furthest = -1, most = tolerance;
      for (let i = first + 1; i < last; i++) {
        const d = distance(stroke[i], stroke[first], stroke[last]);
        if (d > most) { most = d; furthest = i; }
      }
      if (furthest > 0) { keep.add(furthest); pending.push([first, furthest], [furthest, last]); }
    }
    return stroke.filter((_, i) => keep.has(i));
  }

  // Strokes in any units -> one list of whole-number page points per stroke.
  function encodePoints(strokes, tolerance = TOLERANCE) {
    return toPage(strokes).map((s) =>
      simplify(s, tolerance)
        .map(([x, y]) => [rint(x), rint(y)])
        .filter((p, i, all) => !i || p[0] !== all[i - 1][0] || p[1] !== all[i - 1][1]));
  }
  const pad = (n) => String(n).padStart(3, "0");
  const toText = (points) => points.map((s) => s.map(([x, y]) => pad(x) + pad(y)).join("")).join("\n");

  const api = { encodePoints, toText, encode: (s, t) => toText(encodePoints(s, t)), TOLERANCE };
  if (typeof module !== "undefined") module.exports = api;
  else root.Ink = api;
})(this);
