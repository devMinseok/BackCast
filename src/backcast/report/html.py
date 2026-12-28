"""Standalone zero-CDN interactive HTML report builder (Jinja2 + inline SVG charts)."""

from __future__ import annotations

from pathlib import Path

from jinja2 import Environment, select_autoescape

from backcast.models import ChannelScorecard, DatedClaim, PersonaProfile

_REPORT_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>BackCast Scorecard — {{ persona.display_name }}</title>
<style>
  :root {
    --bg: #0b0f17;
    --surface: #121926;
    --surface-2: #1a2333;
    --border: #263248;
    --text: #e6edf7;
    --muted: #8ea0bc;
    --accent: #38bdf8;
    --green: #34d399;
    --red: #f87171;
    --amber: #fbbf24;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.55;
  }
  .container { max-width: 1120px; margin: 0 auto; padding: 32px 24px 64px; }
  header {
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: flex-end;
    gap: 16px; border-bottom: 1px solid var(--border); padding-bottom: 20px; margin-bottom: 28px;
  }
  .brand { font-size: 12px; letter-spacing: 0.14em; text-transform: uppercase; color: var(--accent); font-weight: 700; }
  h1 { margin: 4px 0 6px; font-size: 28px; }
  .subtitle { color: var(--muted); font-size: 14px; }
  .pill {
    display: inline-block; padding: 4px 10px; border-radius: 999px; font-size: 12px; font-weight: 600;
    background: var(--surface-2); border: 1px solid var(--border); color: var(--text);
  }
  .pill-hit { color: var(--green); border-color: rgba(52,211,153,.35); background: rgba(52,211,153,.1); }
  .pill-miss { color: var(--red); border-color: rgba(248,113,113,.35); background: rgba(248,113,113,.1); }
  .pill-pending { color: var(--amber); border-color: rgba(251,191,36,.35); background: rgba(251,191,36,.1); }
  .grid-4 { display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 16px; margin-bottom: 24px; }
  .grid-2 { display: grid; grid-template-columns: repeat(auto-fit, minmax(340px, 1fr)); gap: 18px; margin-bottom: 24px; }
  .card {
    background: var(--surface); border: 1px solid var(--border); border-radius: 12px; padding: 20px;
    margin-bottom: 20px;
  }
  .kpi-label { font-size: 12px; text-transform: uppercase; letter-spacing: 0.08em; color: var(--muted); }
  .kpi-value { font-size: 28px; font-weight: 700; margin-top: 6px; }
  .kpi-sub { font-size: 12px; color: var(--muted); margin-top: 4px; }
  h2 { margin: 0 0 14px; font-size: 18px; display: flex; align-items: center; gap: 8px; }
  h3 { margin: 0 0 8px; font-size: 15px; }
  .pos { color: var(--green); }
  .neg { color: var(--red); }
  .muted { color: var(--muted); }
  ul.clean { margin: 0; padding-left: 18px; }
  ul.clean li { margin-bottom: 8px; }
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th, td { padding: 10px 12px; text-align: left; border-bottom: 1px solid var(--border); vertical-align: top; }
  th { color: var(--muted); font-weight: 600; font-size: 12px; text-transform: uppercase; letter-spacing: 0.05em; }
  tr:hover td { background: rgba(56, 189, 248, 0.04); }
  a { color: var(--accent); text-decoration: none; }
  a:hover { text-decoration: underline; }
  .heuristic {
    background: var(--surface-2); border: 1px solid var(--border); border-radius: 10px;
    padding: 14px 16px; margin-bottom: 12px;
  }
  .callout {
    background: rgba(56, 189, 248, 0.08); border-left: 3px solid var(--accent);
    padding: 14px 16px; border-radius: 6px; font-size: 14px; margin-bottom: 20px;
  }
  .filter-bar { display: flex; gap: 8px; flex-wrap: wrap; margin-bottom: 12px; }
  .filter-btn {
    cursor: pointer; padding: 6px 12px; border-radius: 8px; border: 1px solid var(--border);
    background: var(--surface-2); color: var(--text); font-size: 12px; font-weight: 600;
  }
  .filter-btn.active { background: var(--accent); color: #061019; border-color: var(--accent); }
  footer {
    margin-top: 40px; padding-top: 18px; border-top: 1px solid var(--border);
    font-size: 12px; color: var(--muted);
  }
  .table-wrap { overflow-x: auto; }
</style>
</head>
<body>
<div class="container">
  <header>
    <div>
      <div class="brand">BackCast · Creator Verification Scorecard</div>
      <h1>{{ persona.display_name }}</h1>
      <div class="subtitle">
        Style: <strong>{{ persona.investment_style }}</strong> ·
        Slug: <code>{{ persona.channel_slug }}</code> ·
        Distilled from {{ persona.source_video_count }} video(s)
      </div>
    </div>
    <div class="subtitle">
      Generated {{ scorecard.generated_at.strftime('%Y-%m-%d %H:%M UTC') }} ·
      Entry: T+{{ scorecard.entry_lag_days }}d ·
      Hit Mode: {{ scorecard.hit_mode }} ·
      Min Sample: n&ge;{{ scorecard.min_sample_size }}
    </div>
  </header>

  {% set primary = scorecard.overall_primary if scorecard.overall_primary.evaluated_count > 0 else scorecard.by_horizon.get(scorecard.primary_horizon_days) %}
  <div class="grid-4">
    <div class="card">
      <div class="kpi-label">Horizon-Matched Hit Rate ({{ scorecard.hit_mode }})</div>
      <div class="kpi-value {% if primary and primary.hit_rate_pct is not none %}{% if primary.hit_rate_pct >= 55 %}pos{% elif primary.hit_rate_pct < 45 %}neg{% endif %}{% endif %}">
        {% if primary and primary.hit_rate_pct is not none %}{{ "%.1f"|format(primary.hit_rate_pct) }}%{% else %}N/A{% endif %}
      </div>
      <div class="kpi-sub">{{ scorecard.verified_claims }} verified / {{ scorecard.directional_claims }} directional · {{ scorecard.conditional_claims }} conditional</div>
    </div>
    <div class="card">
      <div class="kpi-label">Avg Alpha vs Benchmark</div>
      <div class="kpi-value {% if primary and primary.avg_alpha_pct is not none %}{% if primary.avg_alpha_pct >= 0 %}pos{% else %}neg{% endif %}{% endif %}">
        {% if primary and primary.avg_alpha_pct is not none %}{{ "%+.2f"|format(primary.avg_alpha_pct) }}%{% else %}N/A{% endif %}
      </div>
      <div class="kpi-sub">Direction-adjusted excess return</div>
    </div>
    <div class="card">
      <div class="kpi-label">Avg Directional Return</div>
      <div class="kpi-value {% if primary and primary.avg_return_pct is not none %}{% if primary.avg_return_pct >= 0 %}pos{% else %}neg{% endif %}{% endif %}">
        {% if primary and primary.avg_return_pct is not none %}{{ "%+.2f"|format(primary.avg_return_pct) }}%{% else %}N/A{% endif %}
      </div>
      <div class="kpi-sub">Signed return across evaluated calls</div>
    </div>
    <div class="card">
      <div class="kpi-label">Distilled Framework</div>
      <div class="kpi-value">{{ persona.heuristics|length }} / {{ persona.checklist|length }}</div>
      <div class="kpi-sub">Heuristics / Checklist criteria</div>
    </div>
  </div>

  <div class="callout">
    <strong>Empirical Calibration Guidance:</strong> {{ scorecard.calibration_guidance }}
  </div>

  <div class="grid-2">
    <div class="card">
      <h2>Performance by Holding Horizon</h2>
      <svg viewBox="0 0 460 190" width="100%" height="190" role="img" aria-label="Hit rate by horizon">
        <line x1="40" y1="20" x2="40" y2="155" stroke="#263248" stroke-width="1"/>
        <line x1="40" y1="155" x2="440" y2="155" stroke="#263248" stroke-width="1"/>
        <line x1="40" y1="87" x2="440" y2="87" stroke="#263248" stroke-dasharray="4 4" stroke-width="1"/>
        <text x="6" y="25" fill="#8ea0bc" font-size="10">100%</text>
        <text x="12" y="90" fill="#8ea0bc" font-size="10">50%</text>
        <text x="18" y="158" fill="#8ea0bc" font-size="10">0%</text>
        {% for item in horizon_bars %}
          <rect x="{{ item.x }}" y="{{ item.y }}" width="56" height="{{ item.h }}" rx="6" fill="{{ item.color }}" opacity="0.9"/>
          <text x="{{ item.x + 28 }}" y="{{ item.y - 6 }}" text-anchor="middle" fill="#e6edf7" font-size="11" font-weight="600">{{ item.label }}</text>
          <text x="{{ item.x + 28 }}" y="174" text-anchor="middle" fill="#8ea0bc" font-size="11">{{ item.horizon }}d (n={{ item.n }})</text>
        {% endfor %}
      </svg>
    </div>

    <div class="card">
      <h2>Strengths &amp; Empirical Blind Spots</h2>
      <h3 class="pos">Observed Strengths</h3>
      {% if scorecard.strengths %}
        <ul class="clean">{% for s in scorecard.strengths %}<li>{{ s }}</li>{% endfor %}</ul>
      {% else %}
        <p class="muted">Not enough verified samples yet to isolate clear strengths.</p>
      {% endif %}
      <h3 class="neg" style="margin-top:16px;">Observed Blind Spots</h3>
      {% if scorecard.blind_spots %}
        <ul class="clean">{% for b in scorecard.blind_spots %}<li>{{ b }}</li>{% endfor %}</ul>
      {% else %}
        <p class="muted">No statistically notable blind spots flagged in this sample.</p>
      {% endif %}
    </div>
  </div>

  <div class="grid-2">
    <div class="card">
      <h2>Breakdown by Stance ({{ scorecard.primary_horizon_days }}d)</h2>
      <table>
        <thead><tr><th>Stance</th><th>Evaluated</th><th>Hit Rate</th><th>Avg Return</th><th>Avg Alpha</th></tr></thead>
        <tbody>
        {% for stance, st in scorecard.by_stance.items() %}
          <tr>
            <td><span class="pill">{{ stance }}</span></td>
            <td>{{ st.evaluated_count }} / {{ st.count }}</td>
            <td>{% if st.hit_rate_pct is not none %}{{ "%.1f"|format(st.hit_rate_pct) }}%{% else %}-{% endif %}</td>
            <td class="{% if st.avg_return_pct is not none %}{% if st.avg_return_pct >= 0 %}pos{% else %}neg{% endif %}{% endif %}">
              {% if st.avg_return_pct is not none %}{{ "%+.2f"|format(st.avg_return_pct) }}%{% else %}-{% endif %}
            </td>
            <td class="{% if st.avg_alpha_pct is not none %}{% if st.avg_alpha_pct >= 0 %}pos{% else %}neg{% endif %}{% endif %}">
              {% if st.avg_alpha_pct is not none %}{{ "%+.2f"|format(st.avg_alpha_pct) }}%{% else %}-{% endif %}
            </td>
          </tr>
        {% endfor %}
        </tbody>
      </table>
    </div>

    <div class="card">
      <h2>Breakdown by Market Regime ({{ scorecard.primary_horizon_days }}d)</h2>
      <table>
        <thead><tr><th>Regime</th><th>Evaluated</th><th>Hit Rate</th><th>Avg Return</th><th>Avg Alpha</th></tr></thead>
        <tbody>
        {% for regime, st in scorecard.by_regime.items() %}
          <tr>
            <td><span class="pill">{{ regime }}</span></td>
            <td>{{ st.evaluated_count }} / {{ st.count }}</td>
            <td>{% if st.hit_rate_pct is not none %}{{ "%.1f"|format(st.hit_rate_pct) }}%{% else %}-{% endif %}</td>
            <td class="{% if st.avg_return_pct is not none %}{% if st.avg_return_pct >= 0 %}pos{% else %}neg{% endif %}{% endif %}">
              {% if st.avg_return_pct is not none %}{{ "%+.2f"|format(st.avg_return_pct) }}%{% else %}-{% endif %}
            </td>
            <td class="{% if st.avg_alpha_pct is not none %}{% if st.avg_alpha_pct >= 0 %}pos{% else %}neg{% endif %}{% endif %}">
              {% if st.avg_alpha_pct is not none %}{{ "%+.2f"|format(st.avg_alpha_pct) }}%{% else %}-{% endif %}
            </td>
          </tr>
        {% endfor %}
        </tbody>
      </table>
    </div>
  </div>

  <div class="card">
    <h2>Historical Calls Ledger</h2>
    <div class="filter-bar">
      <button class="filter-btn active" onclick="filterCalls('all', this)">All ({{ ledger_rows|length }})</button>
      <button class="filter-btn" onclick="filterCalls('hit', this)">Hits</button>
      <button class="filter-btn" onclick="filterCalls('miss', this)">Misses</button>
      <button class="filter-btn" onclick="filterCalls('pending', this)">Pending</button>
      <button class="filter-btn" onclick="filterCalls('conditional_pending', this)">Conditional</button>
    </div>
    <div class="table-wrap">
      <table id="calls-table">
        <thead>
          <tr>
            <th>Date</th>
            <th>Ticker</th>
            <th>Stance</th>
            <th>Horizon</th>
            <th>Regime</th>
            <th>Entry (T+{{ scorecard.entry_lag_days }})</th>
            <th>Ret</th>
            <th>Alpha</th>
            <th>Max DD</th>
            <th>Outcome</th>
            <th>Thesis &amp; Source</th>
          </tr>
        </thead>
        <tbody>
        {% for row in ledger_rows %}
          <tr data-outcome="{{ row.outcome }}">
            <td>{{ row.published_at }}</td>
            <td><strong>{{ row.ticker }}</strong> <span class="muted" style="font-size:11px;">{{ row.market }}</span></td>
            <td><span class="pill">{{ row.stance }}</span></td>
            <td class="muted">{{ row.horizon_days }}d</td>
            <td class="muted">{{ row.regime }}</td>
            <td>{% if row.entry_price is not none %}{{ "%.2f"|format(row.entry_price) }}{% else %}-{% endif %}</td>
            <td class="{% if row.ret is not none %}{% if row.ret >= 0 %}pos{% else %}neg{% endif %}{% endif %}">
              {% if row.ret is not none %}{{ "%+.1f"|format(row.ret) }}%{% else %}-{% endif %}
            </td>
            <td class="{% if row.alpha is not none %}{% if row.alpha >= 0 %}pos{% else %}neg{% endif %}{% endif %}">
              {% if row.alpha is not none %}{{ "%+.1f"|format(row.alpha) }}%{% else %}-{% endif %}
            </td>
            <td class="muted">{% if row.mdd is not none %}{{ "%.1f"|format(row.mdd) }}%{% else %}-{% endif %}</td>
            <td>
              <span class="pill {% if row.outcome == 'hit' %}pill-hit{% elif row.outcome == 'miss' %}pill-miss{% elif row.outcome in ['pending', 'conditional_pending'] %}pill-pending{% endif %}">
                {{ row.outcome }}
              </span>
            </td>
            <td>
              <div>{{ row.thesis }}</div>
              {% if row.trigger_condition %}
                <div class="muted" style="font-size:12px;margin-top:2px;">
                  <strong>Trigger:</strong> {{ row.trigger_condition }} &rarr; {{ row.expected_direction or 'n/a' }}
                </div>
              {% endif %}
              {% if row.source_url %}
                <div class="muted" style="font-size:12px;margin-top:3px;">
                  <a href="{{ row.source_url }}" target="_blank" rel="noopener">Source @{{ row.timestamp_sec }}s</a>
                  — "{{ row.quote }}"
                </div>
              {% endif %}
            </td>
          </tr>
        {% endfor %}
        </tbody>
      </table>
    </div>
  </div>

  <div class="card">
    <h2>Distilled Investment Playbook</h2>
    <p>{{ persona.core_philosophy }}</p>
    {% for h in persona.heuristics %}
      <div class="heuristic">
        <strong>[{{ h.id }}] {{ h.rule }}</strong> <span class="pill">{{ h.category }}</span>
        <div class="muted" style="font-size:13px;margin-top:6px;">
          <strong>When:</strong> {{ h.condition }}<br>
          <strong>Action:</strong> {{ h.action }}<br>
          <strong>Rationale:</strong> {{ h.rationale }}
        </div>
      </div>
    {% endfor %}
  </div>

  <div class="card">
    <h2>Stock Evaluation Checklist</h2>
    <div class="table-wrap">
      <table>
        <thead><tr><th>ID</th><th>Category</th><th>Weight</th><th>Criterion</th><th>Bullish Signal</th><th>Red Flag</th></tr></thead>
        <tbody>
        {% for item in persona.checklist %}
          <tr>
            <td><code>{{ item.id }}</code></td>
            <td><span class="pill">{{ item.category }}</span></td>
            <td>{{ "%.1f"|format(item.weight) }}</td>
            <td><strong>{{ item.criterion }}</strong></td>
            <td class="pos">{{ item.bullish_signal }}</td>
            <td class="neg">{{ item.red_flag }}</td>
          </tr>
        {% endfor %}
        </tbody>
      </table>
    </div>
  </div>

  <footer>
    <strong>Disclaimer:</strong> BackCast is an open-source research and historical backtesting tool.
    Past creator accuracy does not guarantee future results, and nothing in this report constitutes financial or investment advice.
  </footer>
</div>
<script>
function filterCalls(outcome, btn) {
  document.querySelectorAll('.filter-btn').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  document.querySelectorAll('#calls-table tbody tr').forEach(tr => {
    const rowOutcome = tr.getAttribute('data-outcome');
    tr.style.display = (outcome === 'all' || rowOutcome === outcome) ? '' : 'none';
  });
}
</script>
</body>
</html>
"""


def render_scorecard_html(
    persona: PersonaProfile,
    scorecard: ChannelScorecard,
    claims: list[DatedClaim],
    output_path: Path | None = None,
) -> str:
    """Render a standalone zero-CDN HTML scorecard & playbook report."""
    env = Environment(autoescape=select_autoescape(["html", "xml"]))
    template = env.from_string(_REPORT_TEMPLATE)

    claims_by_id = {c.id: c for c in claims}
    horizon_bars = []
    horizons = sorted(scorecard.by_horizon.keys())
    slot_width = 96
    for idx, h in enumerate(horizons):
        stats = scorecard.by_horizon[h]
        rate = stats.hit_rate_pct or 0.0
        bar_h = max(4, int((rate / 100.0) * 130))
        y = 155 - bar_h
        color = (
            "#34d399"
            if rate >= 55.0
            else ("#f87171" if stats.evaluated_count > 0 and rate < 45.0 else "#38bdf8")
        )
        horizon_bars.append(
            {
                "horizon": h,
                "x": 65 + idx * slot_width,
                "y": y,
                "h": bar_h,
                "color": color,
                "label": f"{rate:.0f}%" if stats.hit_rate_pct is not None else "N/A",
                "n": stats.evaluated_count,
            }
        )

    ledger_rows = []
    for v in scorecard.verifications:
        claim = claims_by_id.get(v.claim_id)
        perf = v.horizons.get(v.primary_horizon_days) or v.horizons.get(
            scorecard.primary_horizon_days
        )
        ledger_rows.append(
            {
                "published_at": v.published_at.isoformat(),
                "ticker": v.ticker or (claim.raw_mention if claim else "N/A"),
                "market": v.market,
                "stance": v.stance,
                "horizon_days": v.primary_horizon_days,
                "regime": v.regime_at_claim,
                "entry_price": v.entry_price,
                "ret": perf.asset_return_pct if perf else None,
                "alpha": perf.alpha_pct if perf else None,
                "mdd": perf.max_drawdown_pct if perf else None,
                "outcome": v.primary_outcome,
                "trigger_condition": v.trigger_condition,
                "expected_direction": v.expected_direction,
                "thesis": claim.thesis if claim else v.notes,
                "source_url": claim.citation.youtube_url if claim else "",
                "timestamp_sec": int(claim.citation.timestamp_sec) if claim else 0,
                "quote": claim.citation.quote if claim else "",
            }
        )

    html = template.render(
        persona=persona,
        scorecard=scorecard,
        horizon_bars=horizon_bars,
        ledger_rows=ledger_rows,
    )
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(html, encoding="utf-8")
    return html
