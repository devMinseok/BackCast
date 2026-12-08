# BackCast

> **Distill investment mental models from YouTube creators, backtest their historical calls against real market data, and convene calibrated Investment Committees.**

Most "YouTube AI chatbots" dump raw transcripts into a vector database and ask an LLM to mimic a creator's tone. In investing, naive RAG fails because:
1. **Temporal decay**: A bullish call in a 2022 rate-hiking drawdown means something completely different in a 2026 risk-on rally.
2. **Noise & hedging**: Finance videos mix intros, commentary, and vague hedging with genuine conviction.
3. **Zero accountability**: Imitating a creator without checking whether their historical calls actually beat a benchmark amplifies confirmation bias.

**BackCast** treats finance creators as testable investment frameworks instead of chat transcripts:

```text
YouTube Videos ──▶ Ingest (+ Publish-Date Market Regime)
                      │
                      ▼
                   Distill (4-Layer Structured Playbook + Dated Claims w/ Timestamps)
                      │
                      ├──▶ Verify (Backtest T+30/90/180/365d Returns, Alpha, Max DD, Blind Spots)
                      │        └──▶ Standalone Interactive HTML Scorecard (zero-CDN)
                      │
                      └──▶ Advise (Live Fundamentals + Checklist Scoring + Calibration + Red Team)
```

---

## Key Features

- **Zero-Infra, Local-First**: Runs entirely via Python (`uv`) + SQLite. No Docker, Postgres, or hosted backend required.
- **4-Layer Knowledge Distillation**: Extracts citation-grounded **Heuristics**, **Stock Evaluation Checklists**, **Dated Claims** (with catalysts & invalidation conditions), and **Cognitive Style/Biases**.
- **Human-in-the-Loop Artifacts**: Outputs clean, editable `playbook.md`, `checklist.yaml`, `claims.jsonl`, and `scorecard.json` in your local git-ignored workspace.
- **Empirical Backtesting & Calibration**: Measures `30d / 90d / 180d / 365d` returns, direction-adjusted alpha vs. benchmark (`SPY`), max drawdown, and breaks down accuracy by **stance** and **market regime**. Automatically feeds empirical blind spots into advisory prompts.
- **Multi-Persona Investment Committee + Red Team**: Combine contrasting creators (e.g., Value + Macro) grounded in live ticker fundamentals, plus an independent Devil's Advocate pre-mortem.
- **Pluggable Market Data Architecture**: Ships with US equities/ETFs (`yfinance` + SQLite cache) and exposes a `MarketDataProvider` protocol + Python `entry_points` so contributors can easily add Korea (`KRX`), Crypto, Japan, or custom data feeds via PR.
- **Resumable & Cost-Aware**: SQLite checkpoints skip already-processed videos, and `backcast distill --dry-run` estimates token usage and API cost before making a single LLM call.
- **Model-Agnostic (BYOK)**: Powered by `LiteLLM` — works with Gemini, OpenAI, Anthropic, or local Ollama models.

---

## 10-Second Offline Quickstart (No API Key Needed)

Try the entire pipeline end-to-end with two synthetic creators (`Value Hawk` and `Macro Pulse`) and deterministic market series:

```bash
# Install dependencies with uv
uv sync --extra dev

# Run the offline end-to-end synthetic demo (generates HTML scorecards + NVDA IC memo)
uv run backcast demo

# Or automatically open the standalone HTML scorecard in your browser
uv run backcast demo --open
```

---

## Real-World Workflow

### 1. Configure your LLM API key
```bash
cp .env.example .env
# Set GEMINI_API_KEY, OPENAI_API_KEY, or ANTHROPIC_API_KEY in .env
```

### 2. AI-triage & ingest only relevant investing videos
Instead of blindly scraping every vlog, short, or Q&A on a channel, BackCast supports a **2-stage AI triage funnel** that scans titles/metadata first and downloads transcripts only for high-signal videos:

```bash
# Option A: Preview AI selection first (writes editable workspace/channels/my_creator/triage.yaml)
uv run backcast triage "https://www.youtube.com/@some_channel/videos" \
  --slug my_creator \
  --scan-limit 150 \
  --limit 30 \
  --topic "US equity analysis, valuation frameworks, and macro outlook"
uv run backcast ingest --slug my_creator --from-triage

# Option B: One-command AI triage + ingest
uv run backcast ingest "https://www.youtube.com/@some_channel/videos" \
  --slug my_creator \
  --triage \
  --scan-limit 150 \
  --limit 30
```
Each selected video is saved to local SQLite along with timestamped transcripts and the **market regime snapshot on its publish date** (`SPY` momentum, `VIX`, US 10Y yield).

### 3. Preview cost & distill the 4-layer playbook
```bash
# Check estimated token count & cost first
uv run backcast distill my_creator --dry-run

# Run resumable distillation
uv run backcast distill my_creator --model gemini/gemini-2.5-flash
```
Editable outputs are written to `./workspace/channels/my_creator/`:
- `playbook.md` — Readable mental models with clickable YouTube timestamp citations
- `checklist.yaml` — Weighted scoring rubric (edit directly to customize your persona!)
- `claims.jsonl` — Structured historical calls ready for backtesting

### 4. Backtest historical calls & generate HTML scorecard
```bash
uv run backcast verify my_creator --horizon 90 --report --open
```
Generates `scorecard.json` and a zero-CDN interactive `report.html` showing hit rates, alpha, regime breakdowns, blind spots, and a filterable calls ledger.

### 5. Convene a calibrated Investment Committee
```bash
uv run backcast advise NVDA \
  --personas value_channel,macro_channel \
  --redteam \
  --out ./workspace/nvda_memo.md
```

---

## Extending Markets (PR-Friendly Plugin System)

List installed market data providers:
```bash
uv run backcast providers
```

Want to add **Korea (KRX/DART)**, **Crypto (CCXT)**, **Japan**, or **Europe**? BackCast discovers providers via the `backcast.market_providers` entry-point group and ships a shared provider contract test suite. See [CONTRIBUTING.md](CONTRIBUTING.md) for a step-by-step guide.

---

## Roadmap

- **v0.1 (Current)**: CLI-first pipeline (`ingest → distill → verify → advise`), pluggable US market provider, SQLite checkpoints, `--dry-run` cost guardrails, standalone HTML scorecard, synthetic demo.
- **v0.2 (Planned)**:
  - `backcast eval`: Time-split holdout evaluation measuring persona prediction fidelity against unseen creator videos.
  - `backcast mcp`: Built-in MCP server exposing calibrated personas & scorecards to Claude Desktop, Cursor, and Antigravity.
  - Multimodal chart/slide keyframe extraction (VLM OCR for on-screen valuation tables).
  - Optional local Web UI dashboard.
  - Community market providers (KRX, Crypto, EU/JP).

---

## Legal, Copyright & Financial Disclaimer

- **Not Financial Advice**: BackCast is an open-source research, backtesting, and educational tool. Nothing produced by this software constitutes investment, financial, legal, or tax advice.
- **Engine Only / Local Data Isolation**: This repository contains only the software engine and synthetic demo fixtures. Users run ingestion locally under their own API keys and are responsible for complying with YouTube Terms of Service, data provider terms, and applicable copyright/publicity laws. Never commit scraped creator transcripts or real creator scorecards to this repository.

## License

MIT — see [LICENSE](LICENSE).
