"""Calibrated single-persona and multi-persona Investment Committee (IC) advisory engine."""

from __future__ import annotations

from datetime import date

from pydantic import BaseModel, Field

from backcast.llm.base import LLMClient
from backcast.market.registry import MarketProviderRegistry
from backcast.models import (
    ChannelScorecard,
    CommitteeReport,
    DatedClaim,
    MarketRegimeSnapshot,
    PersonaAssessment,
    PersonaProfile,
    RedTeamCritique,
    TickerFundamentals,
)
from backcast.storage.workspace import WorkspaceManager

PERSONA_ADVISE_SYSTEM_PROMPT = """You are role-playing an investment analyst strictly constrained to the provided distilled Persona Playbook and Stock Evaluation Checklist.

CRITICAL RULES:
1. Evaluate the target ticker against EVERY item in the persona's checklist using the live fundamentals and market regime provided.
2. Score each checklist item from 1 (red flag) to 5 (strong bullish pass), citing concrete numbers from the provided fundamentals snapshot.
3. Explicitly reference which distilled heuristics apply to this situation.
4. HONEST CALIBRATION: Incorporate the provided empirical backtest scorecard into `calibration_warning`. If this persona has historical blind spots relevant to the current stance or market regime, state them explicitly.
5. Always specify concrete `invalidation_conditions` — observable facts that would prove this thesis wrong.
6. Never fabricate financial figures not present in the live fundamentals snapshot; mark missing data honestly.
"""

RED_TEAM_SYSTEM_PROMPT = """You are an independent Devil's Advocate (Red Team) on an Investment Committee.
Your sole job is to protect capital by attacking consensus, surfacing hidden assumptions, and running a pre-mortem.

Provide:
- `primary_bear_case`: The sharpest counter-thesis against the committee's dominant view.
- `hidden_assumptions`: 3-5 unstated assumptions that must hold true for the thesis to work.
- `disconfirming_metrics_to_watch`: Concrete KPIs or market signals that would break the thesis early.
- `pre_mortem`: Assume this position loses 40% over the next 12 months—describe the most plausible causal chain.
"""

SYNTHESIS_SYSTEM_PROMPT = """You are the Chair of an Investment Committee synthesizing diverse calibrated creator personas and the Red-Team critique into a clear, balanced research memo.
Do NOT tell the user to blindly buy or sell. Highlight where personas agree, where they diverge, what the empirical calibration says about each voice, and list concrete pre-trade verification steps.
"""


class _CommitteeSynthesis(BaseModel):
    synthesis: str
    actionable_checklist: list[str] = Field(default_factory=list)


def _compute_weighted_score(persona: PersonaProfile, assessment: PersonaAssessment) -> float:
    """Deterministically recompute weighted checklist score in Python to prevent LLM arithmetic drift."""
    if not assessment.checklist_scores:
        return assessment.weighted_score
    weight_map = {item.id: item.weight for item in persona.checklist}
    total_w = 0.0
    weighted_sum = 0.0
    for sc in assessment.checklist_scores:
        w = weight_map.get(sc.checklist_id, 1.0)
        weighted_sum += sc.score * w
        total_w += w
    if total_w <= 0:
        return assessment.weighted_score
    return round(weighted_sum / total_w, 2)


def _select_relevant_past_claims(
    claims: list[DatedClaim],
    ticker: str,
    current_regime: str,
    limit: int = 5,
) -> list[DatedClaim]:
    """Prioritize past claims on the same ticker or made under the same market regime."""
    scored: list[tuple[int, date, DatedClaim]] = []
    upper = ticker.upper()
    for c in claims:
        score = 0
        if c.ticker and c.ticker.upper() == upper:
            score += 3
        if current_regime != "unknown" and c.regime_at_claim == current_regime:
            score += 1
        if score > 0:
            scored.append((score, c.published_at, c))
    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [item[2] for item in scored[:limit]]


class InvestmentCommitteeEngine:
    """Runs live-data-grounded advisory sessions with one or more calibrated personas + red-team."""

    def __init__(
        self,
        workspace: WorkspaceManager,
        market_registry: MarketProviderRegistry,
        llm: LLMClient,
    ) -> None:
        self.workspace = workspace
        self.market_registry = market_registry
        self.llm = llm

    def advise(
        self,
        ticker: str,
        *,
        persona_slugs: list[str],
        market: str = "US",
        red_team: bool = True,
        as_of: date | None = None,
    ) -> CommitteeReport:
        """Evaluate `ticker` through each requested calibrated persona and synthesize IC output."""
        if not persona_slugs:
            raise ValueError("At least one persona slug is required.")

        target_date = as_of or date.today()
        provider = self.market_registry.get_for_market(market)
        norm_ticker = provider.normalize_ticker(ticker, market=market) or ticker.strip().upper()
        fundamentals = provider.get_fundamentals(norm_ticker)
        regime = provider.get_market_regime(target_date)
        regime_label = regime.regime_label if regime else "unknown"

        assessments: list[PersonaAssessment] = []
        for slug in persona_slugs:
            persona = self.workspace.load_persona(slug)
            scorecard = self.workspace.load_scorecard(slug)
            claims = self.workspace.load_claims(slug)
            precedents = _select_relevant_past_claims(claims, norm_ticker, regime_label)

            user_prompt = _build_persona_prompt(
                ticker=norm_ticker,
                market=market,
                fundamentals=fundamentals,
                regime=regime,
                persona=persona,
                scorecard=scorecard,
                precedents=precedents,
            )
            assessment = self.llm.generate_structured(
                system_prompt=PERSONA_ADVISE_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                response_model=PersonaAssessment,
            )
            assessment.channel_slug = persona.channel_slug
            assessment.display_name = persona.display_name
            assessment.weighted_score = _compute_weighted_score(persona, assessment)
            if not assessment.calibration_warning and scorecard is not None:
                assessment.calibration_warning = scorecard.calibration_guidance
            assessments.append(assessment)

        red_team_result: RedTeamCritique | None = None
        if red_team:
            red_team_result = self.llm.generate_structured(
                system_prompt=RED_TEAM_SYSTEM_PROMPT,
                user_prompt=_build_red_team_prompt(norm_ticker, fundamentals, regime, assessments),
                response_model=RedTeamCritique,
            )

        synth = self.llm.generate_structured(
            system_prompt=SYNTHESIS_SYSTEM_PROMPT,
            user_prompt=_build_synthesis_prompt(norm_ticker, assessments, red_team_result),
            response_model=_CommitteeSynthesis,
        )

        return CommitteeReport(
            ticker=norm_ticker,
            market=market.upper(),
            as_of=target_date,
            fundamentals=fundamentals,
            market_regime=regime,
            assessments=assessments,
            red_team=red_team_result,
            synthesis=synth.synthesis,
            actionable_checklist=synth.actionable_checklist,
        )


def _build_persona_prompt(
    *,
    ticker: str,
    market: str,
    fundamentals: TickerFundamentals | None,
    regime: MarketRegimeSnapshot | None,
    persona: PersonaProfile,
    scorecard: ChannelScorecard | None,
    precedents: list[DatedClaim],
) -> str:
    lines: list[str] = [
        f"TARGET_TICKER: {ticker} ({market})",
        f"CURRENT_MARKET_REGIME: {regime.summary_line() if regime else 'Unavailable'}",
        "",
        "LIVE FUNDAMENTALS SNAPSHOT:",
        fundamentals.model_dump_json(indent=2) if fundamentals else "Unavailable",
        "",
        "DISTILLED PERSONA PROFILE:",
        persona.model_dump_json(indent=2),
        "",
        "EMPIRICAL BACKTEST CALIBRATION:",
        scorecard.calibration_guidance if scorecard else "No backtest scorecard available yet.",
    ]
    if precedents:
        lines.append("\nRELEVANT HISTORICAL PRECEDENTS FROM THIS CREATOR:")
        for c in precedents:
            lines.append(
                f"- [{c.published_at.isoformat()} | {c.ticker or c.raw_mention} | {c.stance} | regime={c.regime_at_claim}] "
                f"{c.thesis}"
            )
    return "\n".join(lines)


def _build_red_team_prompt(
    ticker: str,
    fundamentals: TickerFundamentals | None,
    regime: MarketRegimeSnapshot | None,
    assessments: list[PersonaAssessment],
) -> str:
    parts = [
        f"TARGET_TICKER: {ticker}",
        f"CURRENT_MARKET_REGIME: {regime.summary_line() if regime else 'Unavailable'}",
        f"LIVE_FUNDAMENTALS: {fundamentals.model_dump_json() if fundamentals else 'Unavailable'}",
        "\nCOMMITTEE PERSONA ASSESSMENTS:",
    ]
    for a in assessments:
        parts.append(a.model_dump_json(indent=2))
    return "\n".join(parts)


def _build_synthesis_prompt(
    ticker: str,
    assessments: list[PersonaAssessment],
    red_team: RedTeamCritique | None,
) -> str:
    parts = [f"TARGET_TICKER: {ticker}", "\nASSESSMENTS:"]
    for a in assessments:
        parts.append(
            f"- {a.display_name} ({a.channel_slug}): stance={a.stance}, "
            f"conviction={a.conviction}, weighted_score={a.weighted_score}/5.0 | "
            f"summary={a.summary} | calibration={a.calibration_warning}"
        )
    if red_team is not None:
        parts.append("\nRED TEAM CRITIQUE:")
        parts.append(red_team.model_dump_json(indent=2))
    return "\n".join(parts)


def render_committee_markdown(report: CommitteeReport) -> str:
    """Render a CommitteeReport into a clean, shareable Markdown research memo."""
    lines: list[str] = [
        f"# BackCast Investment Committee Memo — {report.ticker} ({report.market})",
        "",
        f"- **As Of**: {report.as_of.isoformat()}",
        f"- **Market Regime**: {report.market_regime.summary_line() if report.market_regime else 'N/A'}",
    ]
    if report.fundamentals:
        f = report.fundamentals
        metrics = []
        if f.price is not None:
            metrics.append(f"Price=${f.price:,.2f}")
        if f.pe_forward is not None:
            metrics.append(f"Fwd P/E={f.pe_forward:.1f}x")
        if f.revenue_growth_pct is not None:
            metrics.append(f"Rev Growth={f.revenue_growth_pct:+.1f}%")
        if f.profit_margin_pct is not None:
            metrics.append(f"Margin={f.profit_margin_pct:.1f}%")
        if f.return_90d_pct is not None:
            metrics.append(f"90d Ret={f.return_90d_pct:+.1f}%")
        if metrics:
            lines.append(f"- **Live Snapshot**: {' | '.join(metrics)}")

    lines.extend(["", "## Executive Synthesis", "", report.synthesis, ""])

    lines.append("## Persona Assessments")
    lines.append("")
    for a in report.assessments:
        lines.extend(
            [
                f"### {a.display_name} (`{a.channel_slug}`) — **{a.stance.upper()}** "
                f"(Conviction: {a.conviction}, Checklist Score: **{a.weighted_score:.2f} / 5.00**)",
                "",
                a.summary,
                "",
            ]
        )
        if a.calibration_warning:
            lines.extend([f"> **Calibration Note:** {a.calibration_warning}", ""])
        if a.checklist_scores:
            lines.append("| ID | Criterion | Score | Grounded Evidence |")
            lines.append("|---|---|---:|---|")
            for sc in a.checklist_scores:
                lines.append(
                    f"| `{sc.checklist_id}` | {sc.criterion} | {sc.score}/5 | {sc.evidence} |"
                )
            lines.append("")
        if a.invalidation_conditions:
            lines.append("**Invalidation Conditions:**")
            for cond in a.invalidation_conditions:
                lines.append(f"- {cond}")
            lines.append("")

    if report.red_team is not None:
        rt = report.red_team
        lines.extend(
            [
                "## Red Team (Devil's Advocate)",
                "",
                f"**Primary Bear Case:** {rt.primary_bear_case}",
                "",
                f"**Pre-Mortem (-40% in 12 Months):** {rt.pre_mortem}",
                "",
                "**Hidden Assumptions:**",
                *[f"- {x}" for x in rt.hidden_assumptions],
                "",
                "**Disconfirming Metrics to Watch:**",
                *[f"- {x}" for x in rt.disconfirming_metrics_to_watch],
                "",
            ]
        )

    if report.actionable_checklist:
        lines.append("## Pre-Decision Verification Checklist")
        lines.append("")
        for step in report.actionable_checklist:
            lines.append(f"- [ ] {step}")
        lines.append("")

    lines.append(f"---\n_{report.disclaimer}_\n")
    return "\n".join(lines)
