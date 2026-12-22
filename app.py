"""Employee attrition prediction: single-file Flask app."""
import os
import pickle
from pathlib import Path

import pandas as pd
from flask import Flask, render_template_string, request

MODEL_PATH = Path(__file__).resolve().parent / "KNN.pkl"

# Option fields: label shown to the user -> value the model expects
CHOICES = {
    "Education": {"Bachelors": 0, "Masters": 1, "PhD": 2},
    "City": {"Bangalore": 0, "New Delhi": 1, "Pune": 2},
    "PaymentTier": {"Tier 1": 1, "Tier 2": 2, "Tier 3": 3},
    "Gender": {"Female": 0, "Male": 1},
    "EverBenched": {"No": 0, "Yes": 1},
}

# Number fields: (minimum, maximum, default)
NUMBERS = {
    "JoiningYear": (2012, 2018, 2015),
    "Age": (22, 41, 28),
    "ExperienceInCurrentDomain": (0, 7, 2),
}

LABELS = {
    "Education": "Education",
    "JoiningYear": "Joining year",
    "City": "City",
    "PaymentTier": "Payment tier",
    "Age": "Age",
    "Gender": "Gender",
    "EverBenched": "Ever benched?",
    "ExperienceInCurrentDomain": "Experience in current domain (years)",
}

# How the fields are grouped on the page
SECTIONS = [
    ("Personal details", ["Age", "Gender", "Education", "City"]),
    ("Employment details",
     ["JoiningYear", "PaymentTier", "ExperienceInCurrentDomain", "EverBenched"]),
]


PAGE = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Attrition Insights | Employee Retention</title>
  <style>
:root { --ink:#172033; --muted:#64708a; --accent:#3149a6; --line:#dde2ee; --paper:#f5f6fb; }
* { box-sizing:border-box; margin:0; padding:0; }
body { font-family:Inter,"Segoe UI",system-ui,sans-serif; background:var(--paper); color:var(--ink); line-height:1.5; }
.shell { display:grid; grid-template-columns:320px minmax(0,1fr); min-height:100vh; }

/* Sidebar */
aside { background:#141d3b; color:#e9edfa; padding:32px 28px; position:sticky; top:0; height:100vh; overflow-y:auto; }
.brand { font-size:1.25rem; font-weight:700; margin-bottom:32px; }
.brand span { color:#f4b942; margin-left:6px; }
.score { --tone:#8c98bd; background:rgba(255,255,255,.07); border-radius:18px; padding:22px; }
.score.stay { --tone:#60c5fa; }
.score.leave { --tone:#fb7185; }
.caption, dt { font-size:.75rem; letter-spacing:.08em; text-transform:uppercase; color:#a7b2d6; }
.big { font-size:4.2rem; font-weight:700; line-height:1.15; color:var(--tone); }
.big small { font-size:1.6rem; }
.meter { height:8px; background:rgba(255,255,255,.14); border-radius:8px; overflow:hidden; margin:8px 0 14px; }
.meter div { height:100%; background:var(--tone); }
.verdict { font-weight:600; font-size:1.1rem; }
.error { background:#fef3c7; color:#92400e; border-radius:10px; padding:12px; margin-top:16px; font-size:.9rem; }
dl { margin:28px 0 18px; }
dl div { display:flex; justify-content:space-between; align-items:center; padding:11px 0; border-bottom:1px solid rgba(255,255,255,.1); }
dd { font-weight:600; }
.note { font-size:.8rem; color:#a7b2d6; }

/* Form */
main { padding:40px 44px; max-width:920px; width:100%; }
h1 { font-size:1.9rem; letter-spacing:-.02em; }
.sub { color:var(--muted); margin-bottom:12px; }
h2 { display:flex; align-items:center; gap:10px; font-size:1.05rem; margin:28px 0 14px; }
h2 span { width:28px; height:28px; border-radius:50%; background:#f4b942; display:grid; place-items:center; font-size:.85rem; }
.cards { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:16px; }
fieldset { border:1px solid var(--line); background:#fff; border-radius:14px; padding:16px 18px; min-width:0; }
legend { float:left; width:100%; font-size:.85rem; font-weight:600; margin-bottom:12px; }
.options, .slider { clear:both; }
.options { display:flex; flex-wrap:wrap; gap:8px; }
.options label { position:relative; flex:1; cursor:pointer; }
.options input { position:absolute; opacity:0; }
.options span { display:block; text-align:center; white-space:nowrap; padding:9px 12px; border:1px solid var(--line); border-radius:9px; font-size:.9rem; }
.options input:checked + span { background:var(--accent); border-color:var(--accent); color:#fff; font-weight:600; }
.options input:focus-visible + span { outline:3px solid #f4b942; }
.slider output { display:block; font-size:1.5rem; font-weight:700; color:var(--accent); }
.slider input { width:100%; accent-color:var(--accent); }
.ends { display:flex; justify-content:space-between; font-size:.75rem; color:var(--muted); }
.actions { display:flex; align-items:center; gap:20px; margin-top:28px; }
button { font:inherit; font-weight:700; background:#f4b942; color:var(--ink); border:0; border-radius:10px; padding:14px 34px; cursor:pointer; }
button:hover { background:#e9a820; }
.actions a { color:var(--muted); }

@media (max-width:900px) {
  .shell { grid-template-columns:1fr; }
  aside { position:static; height:auto; }
  main { padding:28px 20px; }
}
@media (max-width:560px) { .cards { grid-template-columns:1fr; } }

/* Full screen */
main { max-width:none; display:flex; flex-direction:column; padding:clamp(16px,3.5vh,40px) clamp(20px,3vw,56px); }
form { flex:1; display:flex; flex-direction:column; }
.cards { flex:1; grid-auto-rows:1fr; }
fieldset { display:flex; flex-direction:column; justify-content:center; }
legend, .options, .slider { flex:none; }
h2 { margin:clamp(10px,2.2vh,28px) 0 clamp(8px,1.4vh,14px); }
.actions { margin-top:clamp(12px,2.4vh,28px); }
@media (min-width:901px) and (max-height:900px) {
  h1 { font-size:1.5rem; }
  .sub { margin-bottom:0; }
  h2 span { width:22px; height:22px; }
  .cards { gap:10px; }
  fieldset { padding:8px 14px; }
  legend { margin-bottom:4px; }
  .options span { padding:5px 10px; }
  .slider output { font-size:1.1rem; line-height:1.2; }
  .slider input { display:block; }
  .ends { font-size:.7rem; line-height:1.2; }
  button { padding:9px 28px; }
  aside { padding:20px 24px; }
  .brand { margin-bottom:16px; }
  .big { font-size:3.2rem; }
  dl { margin:14px 0 10px; }
  dl div { padding:7px 0; }
}
  </style>
</head>
<body>
  <div class="shell">
    <aside id="result" aria-live="polite">
      <div class="brand">Attrition<span>Insights</span></div>

      <div class="score {{ result.style if result else 'idle' }}">
        <p class="caption">Attrition score</p>
        <p class="big">{% if result %}{{ result.share }}<small>%</small>{% else %}&ndash;{% endif %}</p>
        <div class="meter"><div style="width: {{ result.share if result else 0 }}%"></div></div>
        <p class="verdict">{{ result.title if result else "Awaiting details" }}</p>
      </div>

      {% if error %}<p class="error">{{ error }}</p>{% endif %}

      <dl>
        <div><dt>Records in model</dt><dd>{{ stats.records }}</dd></div>
        <div><dt>Factors assessed</dt><dd>{{ stats.features }}</dd></div>
        <div><dt>Neighbours compared</dt><dd>{{ stats.neighbours }}</dd></div>
      </dl>
      <p class="note">The score is the share of the most similar past employees who left.</p>
    </aside>

    <main>
      <h1>Employee retention check</h1>
      <p class="sub">Complete the profile below, then run the assessment.</p>

      <form method="post" action="/#result">
        {% for title, names in sections %}
        <h2><span>{{ loop.index }}</span>{{ title }}</h2>
        <div class="cards">
          {% for name in names %}
          <fieldset>
            <legend>{{ labels[name] }}</legend>
            {% if name in choices %}
            <div class="options">
              {% for text in choices[name] %}
              <label>
                <input type="radio" name="{{ name }}" value="{{ text }}" required
                       {% if form.get(name) == text or (not form.get(name) and loop.first) %}checked{% endif %}>
                <span>{{ text }}</span>
              </label>
              {% endfor %}
            </div>
            {% else %}
            {% set low, high, default = numbers[name] %}
            {% set value = form.get(name, default) %}
            <div class="slider">
              <output>{{ value }}</output>
              <input type="range" name="{{ name }}" min="{{ low }}" max="{{ high }}" value="{{ value }}"
                     aria-label="{{ labels[name] }}"
                     oninput="this.previousElementSibling.value = this.value">
              <div class="ends"><span>{{ low }}</span><span>{{ high }}</span></div>
            </div>
            {% endif %}
          </fieldset>
          {% endfor %}
        </div>
        {% endfor %}

        <div class="actions">
          <button type="submit">Run assessment</button>
          <a href="/">Reset</a>
        </div>
      </form>
    </main>
  </div>
</body>
</html>
"""


class AttritionPredictor:
    """Wraps the trained K-nearest neighbours model."""

    def __init__(self, model_path=MODEL_PATH):
        # Only load pickle files you trust: loading one can run code.
        with open(model_path, "rb") as file:
            self.model = pickle.load(file)

    @property
    def stats(self):
        """Summary figures shown on the page."""
        return {
            "records": f"{self.model.n_samples_fit_:,}",
            "features": self.model.n_features_in_,
            "neighbours": self.model.n_neighbors,
        }

    def parse(self, form):
        """Validate form data and return a one-row DataFrame.

        Raises ValueError if a field is missing or out of range.
        """
        row = {}
        for name in self.model.feature_names_in_:
            raw = form.get(name, "")
            if name in CHOICES:
                if raw not in CHOICES[name]:
                    raise ValueError(f"Invalid value for {name}")
                row[name] = CHOICES[name][raw]
            else:
                low, high, _ = NUMBERS[name]
                value = int(raw)
                if not low <= value <= high:
                    raise ValueError(f"{name} must be between {low} and {high}")
                row[name] = value
        return pd.DataFrame([row])

    def predict(self, data):
        """Return the result to display for one employee."""
        leaves = int(self.model.predict(data)[0]) == 1
        leave_index = list(self.model.classes_).index(1)
        probability = self.model.predict_proba(data)[0][leave_index]
        return {
            "style": "leave" if leaves else "stay",
            "title": "Likely to leave" if leaves else "Likely to stay",
            "share": round(float(probability) * 100),
        }


app = Flask(__name__)
predictor = AttritionPredictor()


@app.route("/", methods=["GET", "POST"])
def home():
    """Show the form and, after submission, the prediction."""
    result = error = None

    if request.method == "POST":
        try:
            data = predictor.parse(request.form)
        except ValueError:
            error = "Please fill in every field with a value in the allowed range."
        else:
            result = predictor.predict(data)

    return render_template_string(
        PAGE,
        sections=SECTIONS,
        labels=LABELS,
        choices=CHOICES,
        numbers=NUMBERS,
        stats=predictor.stats,
        form=request.form,
        result=result,
        error=error,
    )


if __name__ == "__main__":
    # Local development only. On Render, gunicorn serves the app.
    app.run(host="127.0.0.1", port=8000, debug=True)

