"""Backtesting engine that verifies historical DatedClaims against real market prices."""

from __future__ import annotations

from collections import defaultdict
from datetime import date, timedelta

from backcast.market.base import MarketDataProvider, find_price_on_or_after
from backcast.market.registry import MarketProviderRegistry
from backcast.models import (
    ChannelScorecard,
    ClaimVerification,
    DatedClaim,
    GroupStats,
    HorizonPerformance,
    OutcomeLabel,
    PricePoint,
)


def _compute_max_drawdown(points: list[PricePoint], *, bearish: bool = False) -> float | None:
    """Compute worst adverse excursion (%) during the holding window."""
    if len(points) < 2:
        return None
    if not bearish:
        peak = points[0].effective_price
        worst = 0.0
        for p in points[1:]:
            val = p.effective_price
            if val > peak:
                peak = val
            dd = ((val / peak) - 1.0) * 100.0 if peak > 0 else 0.0
            if dd < worst:
                worst = dd
        return round(worst, 2)

    # For bearish/avoid calls, adverse move is an upward rally from trough.
    trough = points[0].effective_price
    worst_rally = 0.0
    for p in points[1:]:
        val = p.effective_price
        if val < trough:
            trough = val
        rally = ((val / trough) - 1.0) * 100.0 if trough > 0 else 0.0
        if rally > worst_rally:
            worst_rally = rally
    return round(-worst_rally, 2)


def _evaluate_outcome(stance: str, asset_ret: float) -> OutcomeLabel:
    if stance == "bullish":
        return "hit" if asset_ret > 0.0 else "miss"
    if stance in {"bearish", "avoid"}:
        return "hit" if asset_ret < 0.0 else "miss"
    return "neutral"


def _directional_alpha(stance: str, asset_ret: float, bench_ret: float | None) -> float | None:
    if bench_ret is None:
        return None
    if stance == "bullish":
        return round(asset_ret - bench_ret, 2)
    if stance in {"bearish", "avoid"}:
        return round(bench_ret - asset_ret, 2)
    return round(asset_ret - bench_ret, 2)


class BacktestVerifier:
    """Evaluates a creator's historical claims and compiles an empirical ChannelScorecard."""

    def __init__(
        self,
        market_registry: MarketProviderRegistry,
        *,
        horizons_days: list[int] | None = None,
        primary_horizon_days: int = 90,
        as_of: date | None = None,
    ) -> None:
        self.market_registry = market_registry
        self.horizons_days = sorted(horizons_days or [30, 90, 180, 365])
        self.primary_horizon_days = (
            primary_horizon_days
            if primary_horizon_days in self.horizons_days
            else self.horizons_days[0]
        )
        self.as_of = as_of or date.today()

    def verify_channel(
        self,
        channel_slug: str,
        display_name: str,
        claims: list[DatedClaim],
    ) -> ChannelScorecard:
        """Backtest all claims for a channel and derive strengths, blind spots, and calibration."""
        verifications: list[ClaimVerification] = [self.verify_claim(c) for c in claims]

        directional = [v for v in verifications if v.stance in {"bullish", "bearish", "avoid"}]
        verified = [v for v in directional if v.primary_outcome in {"hit", "miss"}]
        pending = [v for v in directional if v.primary_outcome == "pending"]
        unverifiable = [v for v in directional if v.primary_outcome == "unverifiable"]

        by_horizon = {h: self._aggregate_horizon(directional, h) for h in self.horizons_days}

        stance_buckets: dict[str, list[ClaimVerification]] = defaultdict(list)
        regime_buckets: dict[str, list[ClaimVerification]] = defaultdict(list)
        for v in directional:
            stance_buckets[v.stance].append(v)
            regime_buckets[v.regime_at_claim].append(v)

        by_stance = {
            stance: self._aggregate_horizon(items, self.primary_horizon_days)
            for stance, items in sorted(stance_buckets.items())
        }
        by_regime = {
            regime: self._aggregate_horizon(items, self.primary_horizon_days)
            for regime, items in sorted(regime_buckets.items())
        }

        strengths, blind_spots, calibration_guidance = _derive_calibration(
            display_name=display_name,
            primary_horizon=self.primary_horizon_days,
            overall=by_horizon.get(self.primary_horizon_days, GroupStats()),
            by_stance=by_stance,
            by_regime=by_regime,
        )

        return ChannelScorecard(
            channel_slug=channel_slug,
            display_name=display_name,
            primary_horizon_days=self.primary_horizon_days,
            total_claims=len(claims),
            directional_claims=len(directional),
            verified_claims=len(verified),
            unverifiable_claims=len(unverifiable),
            pending_claims=len(pending),
            by_horizon=by_horizon,
            by_stance=by_stance,
            by_regime=by_regime,
            strengths=strengths,
            blind_spots=blind_spots,
            calibration_guidance=calibration_guidance,
            verifications=verifications,
        )

    def verify_claim(self, claim: DatedClaim) -> ClaimVerification:
        """Backtest a single DatedClaim across all configured holding horizons."""
        base = ClaimVerification(
            claim_id=claim.id,
            video_id=claim.video_id,
            published_at=claim.published_at,
            ticker=claim.ticker,
            market=claim.market,
            stance=claim.stance,
            regime_at_claim=claim.regime_at_claim,
            primary_horizon_days=self.primary_horizon_days,
        )

        if claim.stance == "neutral":
            base.primary_outcome = "neutral"
            base.notes = "Non-directional neutral commentary."
            return base

        if not claim.ticker:
            base.primary_outcome = "unverifiable"
            base.notes = "No canonical ticker symbol mapped."
            return base

        try:
            provider = self.market_registry.get_for_market(claim.market)
        except KeyError as exc:
            base.primary_outcome = "unverifiable"
            base.notes = str(exc)
            return base

        symbol = provider.normalize_ticker(claim.ticker, market=claim.market)
        if not symbol:
            base.primary_outcome = "unverifiable"
            base.notes = f"Ticker '{claim.ticker}' not valid for market '{claim.market}'."
            return base

        benchmark = provider.get_benchmark_symbol(claim.market)
        base.benchmark_symbol = benchmark

        max_h = max(self.horizons_days)
        fetch_end = min(self.as_of, claim.published_at + timedelta(days=max_h + 10))
        if fetch_end < claim.published_at:
            base.primary_outcome = "pending"
            base.notes = "Claim publish date is after evaluation date."
            return base

        asset_series = provider.get_price_history(symbol, claim.published_at, fetch_end)
        bench_series = provider.get_price_history(benchmark, claim.published_at, fetch_end)

        entry = find_price_on_or_after(asset_series, claim.published_at, max_forward_days=7)
        if entry is None or entry.effective_price <= 0:
            base.primary_outcome = "unverifiable"
            base.notes = (
                f"No market price found for {symbol} near {claim.published_at.isoformat()}."
            )
            return base

        bench_entry = find_price_on_or_after(bench_series, entry.date, max_forward_days=5)
        base.ticker = symbol
        base.entry_date = entry.date
        base.entry_price = round(entry.effective_price, 4)

        is_bearish = claim.stance in {"bearish", "avoid"}
        for h in self.horizons_days:
            perf = self._eval_horizon(
                provider=provider,
                horizon=h,
                stance=claim.stance,
                is_bearish=is_bearish,
                entry=entry,
                bench_entry=bench_entry,
                asset_series=asset_series,
                bench_series=bench_series,
            )
            base.horizons[h] = perf

        primary_perf = base.horizons.get(self.primary_horizon_days)
        if primary_perf is not None:
            base.primary_outcome = primary_perf.outcome
        return base

    def _eval_horizon(
        self,
        *,
        provider: MarketDataProvider,
        horizon: int,
        stance: str,
        is_bearish: bool,
        entry: PricePoint,
        bench_entry: PricePoint | None,
        asset_series: list[PricePoint],
        bench_series: list[PricePoint],
    ) -> HorizonPerformance:
        del provider  # kept for future corporate-action extensions
        target_exit = entry.date + timedelta(days=horizon)
        if target_exit > self.as_of:
            return HorizonPerformance(horizon_days=horizon, outcome="pending")

        exit_pt = find_price_on_or_after(asset_series, target_exit, max_forward_days=7)
        if exit_pt is None or exit_pt.effective_price <= 0:
            return HorizonPerformance(horizon_days=horizon, outcome="unverifiable")

        asset_ret = round(((exit_pt.effective_price / entry.effective_price) - 1.0) * 100.0, 2)

        bench_ret: float | None = None
        if bench_entry is not None and bench_entry.effective_price > 0:
            bench_exit = find_price_on_or_after(bench_series, exit_pt.date, max_forward_days=5)
            if bench_exit is not None and bench_exit.effective_price > 0:
                bench_ret = round(
                    ((bench_exit.effective_price / bench_entry.effective_price) - 1.0) * 100.0,
                    2,
                )

        window_points = [p for p in asset_series if entry.date <= p.date <= exit_pt.date]
        mdd = _compute_max_drawdown(window_points, bearish=is_bearish)
        alpha = _directional_alpha(stance, asset_ret, bench_ret)
        outcome = _evaluate_outcome(stance, asset_ret)

        return HorizonPerformance(
            horizon_days=horizon,
            exit_date=exit_pt.date,
            exit_price=round(exit_pt.effective_price, 4),
            asset_return_pct=asset_ret,
            benchmark_return_pct=bench_ret,
            alpha_pct=alpha,
            max_drawdown_pct=mdd,
            outcome=outcome,
        )

    @staticmethod
    def _aggregate_horizon(verifications: list[ClaimVerification], horizon: int) -> GroupStats:
        hits = 0
        evaluated = 0
        returns: list[float] = []
        alphas: list[float] = []

        for v in verifications:
            perf = v.horizons.get(horizon)
            if perf is None or perf.outcome not in {"hit", "miss"}:
                continue
            evaluated += 1
            if perf.outcome == "hit":
                hits += 1
            if perf.asset_return_pct is not None:
                signed_ret = (
                    -perf.asset_return_pct
                    if v.stance in {"bearish", "avoid"}
                    else perf.asset_return_pct
                )
                returns.append(signed_ret)
            if perf.alpha_pct is not None:
                alphas.append(perf.alpha_pct)

        return GroupStats(
            count=len(verifications),
            evaluated_count=evaluated,
            hit_rate_pct=round((hits / evaluated) * 100.0, 1) if evaluated > 0 else None,
            avg_return_pct=round(sum(returns) / len(returns), 2) if returns else None,
            avg_alpha_pct=round(sum(alphas) / len(alphas), 2) if alphas else None,
        )


def _derive_calibration(
    *,
    display_name: str,
    primary_horizon: int,
    overall: GroupStats,
    by_stance: dict[str, GroupStats],
    by_regime: dict[str, GroupStats],
) -> tuple[list[str], list[str], str]:
    """Translate empirical track record numbers into actionable strengths, blind spots, and prompt guidance."""
    strengths: list[str] = []
    blind_spots: list[str] = []

    if overall.evaluated_count >= 2 and overall.hit_rate_pct is not None:
        alpha_str = (
            f" (avg {overall.avg_alpha_pct:+.1f}% alpha vs benchmark)"
            if overall.avg_alpha_pct is not None
            else ""
        )
        if overall.hit_rate_pct >= 60.0:
            strengths.append(
                f"Solid {primary_horizon}d overall hit rate: {overall.hit_rate_pct:.1f}% across "
                f"{overall.evaluated_count} verified calls{alpha_str}."
            )
        elif overall.hit_rate_pct < 50.0:
            blind_spots.append(
                f"Below-50% {primary_horizon}d overall hit rate ({overall.hit_rate_pct:.1f}% across "
                f"{overall.evaluated_count} calls{alpha_str}) — treat directional timing cautiously."
            )

    for stance, stats in by_stance.items():
        if stats.evaluated_count < 2 or stats.hit_rate_pct is None:
            continue
        alpha_note = (
            f", avg alpha {stats.avg_alpha_pct:+.1f}%" if stats.avg_alpha_pct is not None else ""
        )
        if stats.hit_rate_pct >= 65.0 and (stats.avg_alpha_pct is None or stats.avg_alpha_pct > 0):
            strengths.append(
                f"Strong on '{stance}' calls: {stats.hit_rate_pct:.1f}% hit rate "
                f"(n={stats.evaluated_count}{alpha_note})."
            )
        elif stats.hit_rate_pct <= 45.0 or (
            stats.avg_alpha_pct is not None and stats.avg_alpha_pct <= -3.0
        ):
            blind_spots.append(
                f"Weak track record on '{stance}' calls: {stats.hit_rate_pct:.1f}% hit rate "
                f"(n={stats.evaluated_count}{alpha_note})."
            )

    for regime, stats in by_regime.items():
        if regime == "unknown" or stats.evaluated_count < 2 or stats.hit_rate_pct is None:
            continue
        if stats.hit_rate_pct >= 65.0:
            strengths.append(
                f"High accuracy in '{regime}' market regimes ({stats.hit_rate_pct:.1f}% hit rate, n={stats.evaluated_count})."
            )
        elif stats.hit_rate_pct <= 45.0:
            blind_spots.append(
                f"Struggles in '{regime}' market regimes ({stats.hit_rate_pct:.1f}% hit rate, n={stats.evaluated_count})."
            )

    if not strengths and not blind_spots:
        guidance = (
            f"Limited verified sample size for {display_name} ({overall.evaluated_count} evaluated calls). "
            "Use this persona for structured analytical frameworks rather than timing conviction."
        )
    else:
        parts = [f"Empirical calibration for {display_name} ({primary_horizon}d horizon):"]
        if strengths:
            parts.append("Strengths: " + " ".join(strengths))
        if blind_spots:
            parts.append("Blind spots / caveats: " + " ".join(blind_spots))
        guidance = " ".join(parts)

    return strengths, blind_spots, guidance
