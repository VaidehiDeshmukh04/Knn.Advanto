import os
import pickle
import warnings

import numpy as np
from flask import Flask, jsonify, request

# The model was fitted with column names; we pass a plain array, which is fine.
warnings.filterwarnings("ignore", message="X does not have valid feature names")

app = Flask(__name__)

# ---------------------------------------------------------------------------
# Load model (path is relative to this file so it works on Render too)
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "knn.pkl")

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

# Training data, used to draw the chart and show which neighbours were used.
TRAIN_X = np.asarray(model._fit_X)
TRAIN_Y = np.asarray(model._y)
CLASSES = [int(c) for c in model.classes_]

# Label for each class. Change these if your model means something else.
LABELS = {0: "Not placed", 1: "Placed"}

TRAIN_POINTS = [
    {"cgpa": float(x[0]), "iq": float(x[1]), "label": int(y)}
    for x, y in zip(TRAIN_X, TRAIN_Y)
]

# Valid ranges for the form (a little wider than the training data).
CGPA_MIN, CGPA_MAX = 0.0, 10.0
IQ_MIN, IQ_MAX = 0.0, 300.0


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------
PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Placement Predictor</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,700;12..96,800&family=DM+Sans:wght@400;500;600&display=swap" rel="stylesheet">
<style>
  :root {
    --bg: #eef1f6;
    --panel: #ffffff;
    --ink: #141b34;
    --muted: #5d6784;
    --line: #dbe0ec;
    --yes: #1f9d73;
    --yes-soft: #dff5ec;
    --no: #e4572e;
    --no-soft: #fde7df;
    --accent: #3a46e0;
    --radius: 18px;
  }
  @media (prefers-color-scheme: dark) {
    :root {
      --bg: #0e1222;
      --panel: #171c33;
      --ink: #eef0fa;
      --muted: #98a1c4;
      --line: #2a3150;
      --yes: #3ecf9f;
      --yes-soft: #123a30;
      --no: #ff7d57;
      --no-soft: #432118;
      --accent: #7b86ff;
    }
  }
  * { box-sizing: border-box; }
  html, body { margin: 0; }
  body {
    font-family: "DM Sans", system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
    background: var(--bg);
    color: var(--ink);
    min-height: 100vh;
    line-height: 1.5;
  }
  h1, h2 {
    font-family: "Bricolage Grotesque", "DM Sans", system-ui, sans-serif;
    margin: 0;
    letter-spacing: -0.02em;
  }
  .wrap { max-width: 1120px; margin: 0 auto; padding: 48px 24px 64px; }

  header { margin-bottom: 36px; max-width: 640px; }
  h1 { font-size: clamp(2.2rem, 5vw, 3.6rem); font-weight: 800; line-height: 1.02; }
  header p { color: var(--muted); font-size: 1.05rem; margin: 14px 0 0; }

  .grid { display: grid; grid-template-columns: 380px 1fr; gap: 24px; align-items: start; }
  @media (max-width: 900px) { .grid { grid-template-columns: 1fr; } }

  .card {
    background: var(--panel);
    border: 1px solid var(--line);
    border-radius: var(--radius);
    padding: 28px;
  }
  .card h2 { font-size: 1.25rem; font-weight: 700; margin-bottom: 4px; }
  .card .sub { color: var(--muted); font-size: .92rem; margin: 0 0 22px; }

  .field { margin-bottom: 22px; }
  .field-top { display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 8px; }
  label { font-weight: 600; font-size: .95rem; }
  .hint { color: var(--muted); font-size: .8rem; }
  input[type=number] {
    width: 100%;
    font: inherit;
    font-size: 1.15rem;
    font-weight: 600;
    padding: 12px 14px;
    color: var(--ink);
    background: var(--bg);
    border: 1.5px solid var(--line);
    border-radius: 12px;
    transition: border-color .15s, box-shadow .15s;
  }
  input[type=number]:focus {
    outline: none;
    border-color: var(--accent);
    box-shadow: 0 0 0 4px color-mix(in srgb, var(--accent) 22%, transparent);
  }
  input[type=range] { width: 100%; margin-top: 12px; accent-color: var(--accent); }

  button {
    width: 100%;
    font: inherit;
    font-weight: 700;
    font-size: 1.02rem;
    padding: 14px 18px;
    color: #fff;
    background: var(--accent);
    border: 0;
    border-radius: 12px;
    cursor: pointer;
    transition: transform .12s, filter .12s;
  }
  button:hover { filter: brightness(1.08); }
  button:active { transform: translateY(1px); }
  button:focus-visible { outline: 3px solid var(--accent); outline-offset: 3px; }
  button[disabled] { opacity: .6; cursor: wait; }

  .error { color: var(--no); font-weight: 600; font-size: .9rem; min-height: 1.3em; margin: 0 0 12px; }

  /* Result banner */
  .result {
    border-radius: 14px;
    padding: 18px 20px;
    margin-bottom: 20px;
    display: none;
  }
  .result.show { display: block; animation: pop .35s ease-out; }
  .result.yes { background: var(--yes-soft); color: var(--yes); }
  .result.no  { background: var(--no-soft);  color: var(--no); }
  .result .verdict { font-family: "Bricolage Grotesque", sans-serif; font-size: 1.7rem; font-weight: 800; }
  .result .detail { color: var(--ink); font-size: .95rem; margin-top: 2px; }
  .bar { height: 8px; border-radius: 8px; background: color-mix(in srgb, currentColor 18%, transparent); margin-top: 12px; overflow: hidden; }
  .bar > span { display: block; height: 100%; background: currentColor; border-radius: 8px; transition: width .5s ease; }
  @keyframes pop { from { opacity: 0; transform: scale(.97); } to { opacity: 1; transform: none; } }

  /* Chart */
  .chart-card { padding: 22px 22px 14px; }
  svg { width: 100%; height: auto; display: block; }
  .axis text { fill: var(--muted); font-size: 12px; font-family: "DM Sans", sans-serif; }
  .axis line, .gridline { stroke: var(--line); }
  .dot-yes { fill: var(--yes); }
  .dot-no  { fill: var(--no); }
  .legend { display: flex; flex-wrap: wrap; gap: 18px; margin: 4px 4px 10px; font-size: .88rem; color: var(--muted); }
  .legend i { display: inline-block; width: 11px; height: 11px; border-radius: 50%; margin-right: 7px; vertical-align: -1px; }
  .legend .you { background: transparent; border: 3px solid var(--ink); width: 13px; height: 13px; }

  footer { margin-top: 28px; color: var(--muted); font-size: .85rem; }

  @media (prefers-reduced-motion: reduce) {
    * { animation: none !important; transition: none !important; }
  }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>Will you get placed?</h1>
    <p>Enter your CGPA and IQ. A K-nearest-neighbours model compares you with 80 past students and checks what happened to the five most similar ones.</p>
  </header>

  <div class="grid">
    <section class="card" aria-labelledby="form-title">
      <h2 id="form-title">Your profile</h2>
      <p class="sub">Drag the sliders or type a value.</p>

      <form id="form" novalidate>
        <div class="field">
          <div class="field-top">
            <label for="cgpa">CGPA</label>
            <span class="hint">0 to 10</span>
          </div>
          <input id="cgpa" name="cgpa" type="number" step="0.1" min="__CGPA_MIN__" max="__CGPA_MAX__" value="6.5" inputmode="decimal" required>
          <input id="cgpa-range" type="range" step="0.1" min="__CGPA_MIN__" max="__CGPA_MAX__" value="6.5" aria-label="CGPA slider">
        </div>

        <div class="field">
          <div class="field-top">
            <label for="iq">IQ</label>
            <span class="hint">__IQ_MIN__ to __IQ_MAX__</span>
          </div>
          <input id="iq" name="iq" type="number" step="1" min="__IQ_MIN__" max="__IQ_MAX__" value="120" inputmode="numeric" required>
          <input id="iq-range" type="range" step="1" min="__IQ_MIN__" max="__IQ_MAX__" value="120" aria-label="IQ slider">
        </div>

        <p class="error" id="error" role="alert"></p>
        <button type="submit" id="submit">Predict placement</button>
      </form>
    </section>

    <section class="card chart-card" aria-label="Result and chart">
      <div class="result" id="result" role="status" aria-live="polite">
        <div class="verdict" id="verdict"></div>
        <div class="detail" id="detail"></div>
        <div class="bar"><span id="bar" style="width:0"></span></div>
      </div>

      <div class="legend">
        <span><i class="dot-yes"></i>Placed</span>
        <span><i class="dot-no"></i>Not placed</span>
        <span><i class="you"></i>You</span>
      </div>
      <svg id="chart" viewBox="0 0 640 440" role="img" aria-label="Scatter plot of CGPA against IQ for past students"></svg>
    </section>
  </div>

  <footer>Predictions come from a model trained on a small sample. Treat them as a rough guide, not a promise.</footer>
</div>

<script>
  const POINTS = __POINTS__;
  const LABELS = __LABELS__;
  const LIMITS = { cgpa: [__CGPA_MIN__, __CGPA_MAX__], iq: [__IQ_MIN__, __IQ_MAX__] };

  const $ = (id) => document.getElementById(id);
  const NS = "http://www.w3.org/2000/svg";

  // Chart geometry
  const W = 640, H = 440, M = { l: 54, r: 20, t: 16, b: 48 };
  const xs = POINTS.map(p => p.cgpa), ys = POINTS.map(p => p.iq);
  const xMin = Math.floor(Math.min(...xs) - 0.5), xMax = Math.ceil(Math.max(...xs) + 0.5);
  const yMin = Math.floor((Math.min(...ys) - 10) / 10) * 10, yMax = Math.ceil((Math.max(...ys) + 10) / 10) * 10;
  const sx = v => M.l + (v - xMin) / (xMax - xMin) * (W - M.l - M.r);
  const sy = v => H - M.b - (v - yMin) / (yMax - yMin) * (H - M.t - M.b);

  function el(name, attrs, parent) {
    const e = document.createElementNS(NS, name);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(e);
    return e;
  }

  function drawChart(user, neighbours) {
    const svg = $("chart");
    svg.innerHTML = "";

    const axis = el("g", { class: "axis" }, svg);
    for (let x = Math.ceil(xMin); x <= xMax; x++) {
      el("line", { x1: sx(x), x2: sx(x), y1: M.t, y2: H - M.b, class: "gridline", "stroke-dasharray": "2 4" }, axis);
      el("text", { x: sx(x), y: H - M.b + 20, "text-anchor": "middle" }, axis).textContent = x;
    }
    const yStep = (yMax - yMin) > 150 ? 50 : 20;
    for (let y = Math.ceil(yMin / yStep) * yStep; y <= yMax; y += yStep) {
      el("line", { x1: M.l, x2: W - M.r, y1: sy(y), y2: sy(y), class: "gridline", "stroke-dasharray": "2 4" }, axis);
      el("text", { x: M.l - 10, y: sy(y) + 4, "text-anchor": "end" }, axis).textContent = y;
    }
    el("text", { x: (W + M.l - M.r) / 2, y: H - 8, "text-anchor": "middle", style: "font-weight:600" }, axis).textContent = "CGPA";
    const yl = el("text", { x: 14, y: (H - M.b + M.t) / 2, "text-anchor": "middle", transform: `rotate(-90 14 ${(H - M.b + M.t) / 2})`, style: "font-weight:600" }, axis);
    yl.textContent = "IQ";

    // lines from the user to the neighbours
    if (user) {
      neighbours.forEach(n => {
        el("line", {
          x1: sx(user.cgpa), y1: sy(user.iq), x2: sx(n.cgpa), y2: sy(n.iq),
          stroke: "var(--ink)", "stroke-opacity": ".35", "stroke-width": "1.2", "stroke-dasharray": "3 3"
        }, svg);
      });
    }

    const isNeighbour = (p) => neighbours.some(n => n.cgpa === p.cgpa && n.iq === p.iq);
    POINTS.forEach(p => {
      const near = isNeighbour(p);
      const c = el("circle", {
        cx: sx(p.cgpa), cy: sy(p.iq), r: near ? 7 : 5,
        class: p.label === 1 ? "dot-yes" : "dot-no",
        "fill-opacity": user && !near ? ".45" : ".9"
      }, svg);
      if (near) { c.setAttribute("stroke", "var(--ink)"); c.setAttribute("stroke-width", "1.5"); }
      el("title", {}, c).textContent = `${LABELS[p.label]} (CGPA ${p.cgpa}, IQ ${p.iq})`;
    });

    if (user) {
      el("circle", { cx: sx(user.cgpa), cy: sy(user.iq), r: 11, fill: "var(--panel)", stroke: "var(--ink)", "stroke-width": 3.5 }, svg);
      el("circle", { cx: sx(user.cgpa), cy: sy(user.iq), r: 3.5, fill: "var(--ink)" }, svg);
    }
  }

  function inRange(v, [lo, hi]) { return Number.isFinite(v) && v >= lo && v <= hi; }

  // keep number input and slider in sync
  [["cgpa", "cgpa-range"], ["iq", "iq-range"]].forEach(([a, b]) => {
    $(a).addEventListener("input", () => { $(b).value = $(a).value; });
    $(b).addEventListener("input", () => { $(a).value = $(b).value; });
  });

  $("form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const err = $("error"), btn = $("submit");
    err.textContent = "";

    const cgpa = parseFloat($("cgpa").value);
    const iq = parseFloat($("iq").value);
    if (!inRange(cgpa, LIMITS.cgpa)) { err.textContent = `CGPA must be between ${LIMITS.cgpa[0]} and ${LIMITS.cgpa[1]}.`; return; }
    if (!inRange(iq, LIMITS.iq)) { err.textContent = `IQ must be between ${LIMITS.iq[0]} and ${LIMITS.iq[1]}.`; return; }

    btn.disabled = true; btn.textContent = "Predicting...";
    try {
      const res = await fetch("/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ cgpa, iq })
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Something went wrong.");

      const box = $("result");
      box.className = "result show " + (data.prediction === 1 ? "yes" : "no");
      $("verdict").textContent = data.label;
      $("detail").textContent = `${data.votes} of ${data.k} nearest students were ${LABELS[data.prediction].toLowerCase()}.`;
      $("bar").style.width = Math.round(data.confidence * 100) + "%";
      drawChart({ cgpa, iq }, data.neighbours);
    } catch (ex) {
      err.textContent = ex.message;
    } finally {
      btn.disabled = false; btn.textContent = "Predict placement";
    }
  });

  drawChart(null, []);
</script>
</body>
</html>
"""


def render_page():
    import json

    html = PAGE
    replacements = {
        "__POINTS__": json.dumps(TRAIN_POINTS),
        "__LABELS__": json.dumps({str(k): v for k, v in LABELS.items()}),
        "__CGPA_MIN__": str(CGPA_MIN),
        "__CGPA_MAX__": str(CGPA_MAX),
        "__IQ_MIN__": str(int(IQ_MIN)),
        "__IQ_MAX__": str(int(IQ_MAX)),
    }
    for key, value in replacements.items():
        html = html.replace(key, value)
    return html


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.route("/")
def index():
    return render_page()


@app.route("/predict", methods=["POST"])
def predict():
    payload = request.get_json(silent=True) or {}
    try:
        cgpa = float(payload["cgpa"])
        iq = float(payload["iq"])
    except (KeyError, TypeError, ValueError):
        return jsonify(error="Enter numbers for both CGPA and IQ."), 400

    if not (CGPA_MIN <= cgpa <= CGPA_MAX):
        return jsonify(error=f"CGPA must be between {CGPA_MIN} and {CGPA_MAX}."), 400
    if not (IQ_MIN <= iq <= IQ_MAX):
        return jsonify(error=f"IQ must be between {int(IQ_MIN)} and {int(IQ_MAX)}."), 400

    # Feature order must match training: [cgpa, iq]
    features = np.array([[cgpa, iq]])
    pred = int(model.predict(features)[0])
    proba = model.predict_proba(features)[0]
    confidence = float(proba[CLASSES.index(pred)])

    _, idx = model.kneighbors(features)
    neighbour_idx = idx[0]
    neighbours = [
        {"cgpa": float(TRAIN_X[i][0]), "iq": float(TRAIN_X[i][1]), "label": int(TRAIN_Y[i])}
        for i in neighbour_idx
    ]
    votes = int(sum(1 for i in neighbour_idx if int(TRAIN_Y[i]) == pred))

    return jsonify(
        prediction=pred,
        label=LABELS.get(pred, str(pred)),
        confidence=confidence,
        votes=votes,
        k=int(model.n_neighbors),
        neighbours=neighbours,
    )


@app.route("/health")
def health():
    return jsonify(status="ok")


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
