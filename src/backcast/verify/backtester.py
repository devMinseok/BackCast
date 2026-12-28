"""Backtesting engine that verifies historical DatedClaims against real market prices."""

from __future__ import annotations

from collections import defaultdict
from datetime import date, timedelta

from backcast.market.base import MarketDataProvider, find_price_on_or_after
from backcast.market.registry import MarketProviderRegistry, infer_market_for_ticker
from backcast.models import (
    ChannelScorecard,
    ClaimVerification,
    DatedClaim,
    GroupStats,
    HitMode,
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


def _directional_alpha(stance: str, asset_ret: float, bench_ret: float | None) -> float | None:
    if bench_ret is None:
        return None
    if stance == "bullish":
        return round(asset_ret - bench_ret, 2)
    if stance in {"bearish", "avoid"}:
        return round(bench_ret - asset_ret, 2)
    return round(asset_ret - bench_ret, 2)


def _evaluate_outcome(
    stance: str,
    asset_ret: float,
    alpha: float | None,
    *,
    hit_mode: HitMode = "alpha",
) -> tuple[OutcomeLabel, bool | None, bool | None]:
    """Evaluate outcome using strict benchmark-adjusted alpha (default) or raw direction."""
    if stance not in {"bullish", "bearish", "avoid"}:
        return "neutral", None, None

    direction_hit = (asset_ret > 0.0) if stance == "bullish" else (asset_ret < 0.0)
    beat_benchmark = (alpha > 0.0) if alpha is not None else None

    if hit_mode == "direction" or beat_benchmark is None:
        return ("hit" if direction_hit else "miss"), direction_hit, beat_benchmark

    # Strict alpha mode:
    # - bullish: must go up AND outperform benchmark (alpha > 0)
    # - bearish: must go down AND outperform short vs benchmark (alpha > 0)
    # - avoid: avoiding an asset that underperforms benchmark (alpha > 0) counts as hit
    is_hit = beat_benchmark if stance == "avoid" else (direction_hit and beat_benchmark)
    return ("hit" if is_hit else "miss"), direction_hit, beat_benchmark


def _resolve_claim_horizon(
    claim_horizon: str,
    available_horizons: list[int],
    default_horizon: int,
) -> int:
    """Map a claim's stated timeframe (short/medium/long) to the matching evaluation horizon."""
    if not available_horizons:
        return default_horizon
    if claim_horizon == "short_term":
        return min(available_horizons, key=lambda h: abs(h - 30))
    if claim_horizon == "long_term":
        return max(available_horizons)
    return default_horizon if default_horizon in available_horizons else available_horizons[0]


class BacktestVerifier:
    """Evaluates a creator's historical claims and compiles an empirical ChannelScorecard."""

    def __init__(
        self,
        market_registry: MarketProviderRegistry,
        *,
        horizons_days: list[int] | None = None,
        primary_horizon_days: int = 90,
        use_claim_horizon: bool = True,
        entry_lag_days: int = 1,
        hit_mode: HitMode = "alpha",
        min_sample_size: int = 5,
        as_of: date | None = None,
    ) -> None:
        self.market_registry = market_registry
        self.horizons_days = sorted(horizons_days or [30, 90, 180, 365])
        self.primary_horizon_days = (
            primary_horizon_days
            if primary_horizon_days in self.horizons_days
            else self.horizons_days[0]
        )
        self.use_claim_horizon = use_claim_horizon
        self.entry_lag_days = max(0, entry_lag_days)
        self.hit_mode: HitMode = hit_mode
        self.min_sample_size = max(1, min_sample_size)
        self.as_of = as_of or date.today()

    def verify_channel(
        self,
        channel_slug: str,
        display_name: str,
        claims: list[DatedClaim],
    ) -> ChannelScorecard:
        """Backtest all claims for a channel and derive calibrated strengths/blind spots."""
        verifications: list[ClaimVerification] = [self.verify_claim(c) for c in claims]

        conditional = [v for v in verifications if v.stance == "conditional"]
        directional = [
            v for v in verifications if v.effective_stance in {"bullish", "bearish", "avoid"}
        ]
        verified = [v for v in directional if v.primary_outcome in {"hit", "miss"}]
        pending = [
            v for v in verifications if v.primary_outcome in {"pending", "conditional_pending"}
        ]
        unverifiable = [v for v in directional if v.primary_outcome == "unverifiable"]

        overall_primary = self._aggregate_primary(directional)
        by_horizon = {h: self._aggregate_horizon(directional, h) for h in self.horizons_days}

        stance_buckets: dict[str, list[ClaimVerification]] = defaultdict(list)
        regime_buckets: dict[str, list[ClaimVerification]] = defaultdict(list)
        for v in directional:
            stance_key = v.effective_stance or v.stance
            stance_buckets[stance_key].append(v)
            regime_buckets[v.regime_at_claim].append(v)

        by_stance = {
            stance: self._aggregate_primary(items)
            for stance, items in sorted(stance_buckets.items())
        }
        by_regime = {
            regime: self._aggregate_primary(items)
            for regime, items in sorted(regime_buckets.items())
        }

        strengths, blind_spots, calibration_guidance = _derive_calibration(
            display_name=display_name,
            primary_horizon=self.primary_horizon_days,
            overall=overall_primary,
            by_stance=by_stance,
            by_regime=by_regime,
            min_sample_size=self.min_sample_size,
            hit_mode=self.hit_mode,
        )

        return ChannelScorecard(
            channel_slug=channel_slug,
            display_name=display_name,
            primary_horizon_days=self.primary_horizon_days,
            hit_mode=self.hit_mode,
            entry_lag_days=self.entry_lag_days,
            min_sample_size=self.min_sample_size,
            sample_sufficient=overall_primary.evaluated_count >= self.min_sample_size,
            total_claims=len(claims),
            directional_claims=len(directional),
            conditional_claims=len(conditional),
            verified_claims=len(verified),
            unverifiable_claims=len(unverifiable),
            pending_claims=len(pending),
            overall_primary=overall_primary,
            by_horizon=by_horizon,
            by_stance=by_stance,
            by_regime=by_regime,
            strengths=strengths,
            blind_spots=blind_spots,
            calibration_guidance=calibration_guidance,
            verifications=verifications,
        )

    def verify_claim(self, claim: DatedClaim) -> ClaimVerification:
        """Backtest a single DatedClaim (including triggered conditional claims)."""
        claim_primary_h = (
            _resolve_claim_horizon(claim.horizon, self.horizons_days, self.primary_horizon_days)
            if self.use_claim_horizon
            else self.primary_horizon_days
        )

        resolved_market = infer_market_for_ticker(claim.ticker, claim.market)
        effective_stance: str | None = (
            claim.stance if claim.stance in {"bullish", "bearish", "avoid"} else None
        )
        anchor_date = claim.published_at

        base = ClaimVerification(
            claim_id=claim.id,
            video_id=claim.video_id,
            published_at=claim.published_at,
            ticker=claim.ticker,
            market=resolved_market,
            stance=claim.stance,
            effective_stance=effective_stance,
            claim_horizon=claim.horizon,
            trigger_condition=claim.trigger_condition,
            expected_direction=claim.expected_direction,
            triggered_at=claim.triggered_at,
            regime_at_claim=claim.regime_at_claim,
            primary_horizon_days=claim_primary_h,
        )

        if claim.stance == "neutral":
            base.primary_outcome = "neutral"
            base.notes = "Non-directional neutral commentary."
            return base

        if claim.stance == "conditional":
            if claim.condition_status == "invalidated":
                base.primary_outcome = "neutral"
                base.notes = f"Condition invalidated: {claim.trigger_condition or 'unspecified'}."
                return base
            if (
                claim.condition_status != "triggered"
                or claim.triggered_at is None
                or claim.expected_direction is None
            ):
                base.primary_outcome = "conditional_pending"
                cond_txt = claim.trigger_condition or "unspecified trigger"
                dir_txt = claim.expected_direction or "unspecified"
                base.notes = f"Conditional ({dir_txt} if {cond_txt}): awaiting trigger."
                return base
            effective_stance = claim.expected_direction
            base.effective_stance = effective_stance
            anchor_date = claim.triggered_at

        if not claim.ticker:
            base.primary_outcome = "unverifiable"
            base.notes = "No canonical ticker symbol mapped."
            return base

        try:
            provider = self.market_registry.get_for_market(resolved_market)
        except KeyError as exc:
            base.primary_outcome = "unverifiable"
            base.notes = str(exc)
            return base

        symbol = provider.normalize_ticker(claim.ticker, market=resolved_market)
        if not symbol:
            base.primary_outcome = "unverifiable"
            base.notes = f"Ticker '{claim.ticker}' not valid for market '{resolved_market}'."
            return base

        benchmark = provider.get_benchmark_symbol(resolved_market)
        base.benchmark_symbol = benchmark

        # T+1 entry lag avoids look-ahead bias for videos uploaded after market close.
        entry_target = anchor_date + timedelta(days=self.entry_lag_days)
        max_h = max(self.horizons_days)
        fetch_end = min(self.as_of, entry_target + timedelta(days=max_h + 12))
        if entry_target > self.as_of:
            base.primary_outcome = "pending"
            base.notes = "Entry trading date has not yet occurred."
            return base

        asset_series = provider.get_price_history(symbol, entry_target, fetch_end)
        bench_series = (
            provider.get_price_history(benchmark, entry_target, fetch_end)
            if benchmark != symbol
            else asset_series
        )

        entry = find_price_on_or_after(asset_series, entry_target, max_forward_days=7)
        if entry is None or entry.effective_price <= 0:
            base.primary_outcome = "unverifiable"
            base.notes = f"No market price found for {symbol} near {entry_target.isoformat()}."
            return base

        bench_entry = (
            None
            if benchmark == symbol
            else find_price_on_or_after(bench_series, entry.date, max_forward_days=5)
        )
        base.ticker = symbol
        base.entry_date = entry.date
        base.entry_price = round(entry.effective_price, 4)

        assert effective_stance is not None
        is_bearish = effective_stance in {"bearish", "avoid"}
        for h in self.horizons_days:
            perf = self._eval_horizon(
                provider=provider,
                horizon=h,
                stance=effective_stance,
                is_bearish=is_bearish,
                entry=entry,
                bench_entry=bench_entry,
                asset_series=asset_series,
                bench_series=bench_series,
                same_as_benchmark=(benchmark == symbol),
            )
            base.horizons[h] = perf

        primary_perf = base.horizons.get(claim_primary_h)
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
        same_as_benchmark: bool = False,
    ) -> HorizonPerformance:
        del provider
        target_exit = entry.date + timedelta(days=horizon)
        if target_exit > self.as_of:
            return HorizonPerformance(horizon_days=horizon, outcome="pending")

        exit_pt = find_price_on_or_after(asset_series, target_exit, max_forward_days=7)
        if exit_pt is None or exit_pt.effective_price <= 0:
            return HorizonPerformance(horizon_days=horizon, outcome="unverifiable")

        asset_ret = round(((exit_pt.effective_price / entry.effective_price) - 1.0) * 100.0, 2)

        bench_ret: float | None = None
        if not same_as_benchmark and bench_entry is not None and bench_entry.effective_price > 0:
            bench_exit = find_price_on_or_after(bench_series, exit_pt.date, max_forward_days=5)
            if bench_exit is not None and bench_exit.effective_price > 0:
                bench_ret = round(
                    ((bench_exit.effective_price / bench_entry.effective_price) - 1.0) * 100.0,
                    2,
                )

        window_points = [p for p in asset_series if entry.date <= p.date <= exit_pt.date]
        mdd = _compute_max_drawdown(window_points, bearish=is_bearish)
        alpha = _directional_alpha(stance, asset_ret, bench_ret)
        # When calling the benchmark index itself (e.g. SPY or ^KS11), fall back to direction hit.
        effective_mode: HitMode = "direction" if same_as_benchmark else self.hit_mode
        outcome, dir_hit, beat_bench = _evaluate_outcome(
            stance, asset_ret, alpha, hit_mode=effective_mode
        )

        return HorizonPerformance(
            horizon_days=horizon,
            exit_date=exit_pt.date,
            exit_price=round(exit_pt.effective_price, 4),
            asset_return_pct=asset_ret,
            benchmark_return_pct=bench_ret,
            alpha_pct=alpha,
            max_drawdown_pct=mdd,
            direction_hit=dir_hit,
            beat_benchmark=beat_bench,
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
            stance = v.effective_stance or v.stance
            if perf.asset_return_pct is not None:
                signed_ret = (
                    -perf.asset_return_pct
                    if stance in {"bearish", "avoid"}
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

    @staticmethod
    def _aggregate_primary(verifications: list[ClaimVerification]) -> GroupStats:
        """Aggregate each verification using its own horizon-matched primary_horizon_days."""
        hits = 0
        evaluated = 0
        returns: list[float] = []
        alphas: list[float] = []

        for v in verifications:
            perf = v.horizons.get(v.primary_horizon_days)
            if perf is None or perf.outcome not in {"hit", "miss"}:
                continue
            evaluated += 1
            if perf.outcome == "hit":
                hits += 1
            stance = v.effective_stance or v.stance
            if perf.asset_return_pct is not None:
                signed_ret = (
                    -perf.asset_return_pct
                    if stance in {"bearish", "avoid"}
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
    min_sample_size: int = 5,
    hit_mode: HitMode = "alpha",
) -> tuple[list[str], list[str], str]:
    """Translate empirical track record numbers into calibration guidance, guarding small samples."""
    strengths: list[str] = []
    blind_spots: list[str] = []

    if overall.evaluated_count >= min_sample_size and overall.hit_rate_pct is not None:
        alpha_str = (
            f" (avg {overall.avg_alpha_pct:+.1f}% alpha vs benchmark)"
            if overall.avg_alpha_pct is not None
            else ""
        )
        if overall.hit_rate_pct >= 60.0:
            strengths.append(
                f"Solid horizon-matched hit rate: {overall.hit_rate_pct:.1f}% across "
                f"{overall.evaluated_count} verified calls{alpha_str}."
            )
        elif overall.hit_rate_pct < 50.0:
            blind_spots.append(
                f"Below-50% horizon-matched hit rate ({overall.hit_rate_pct:.1f}% across "
                f"{overall.evaluated_count} calls{alpha_str}) - treat directional timing cautiously."
            )

    for stance, stats in by_stance.items():
        if stats.evaluated_count < min_sample_size or stats.hit_rate_pct is None:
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
        if (
            regime == "unknown"
            or stats.evaluated_count < min_sample_size
            or stats.hit_rate_pct is None
        ):
            continue
        if stats.hit_rate_pct >= 65.0:
            strengths.append(
                f"High accuracy in '{regime}' market regimes ({stats.hit_rate_pct:.1f}% hit rate, n={stats.evaluated_count})."
            )
        elif stats.hit_rate_pct <= 45.0:
            blind_spots.append(
                f"Struggles in '{regime}' market regimes ({stats.hit_rate_pct:.1f}% hit rate, n={stats.evaluated_count})."
            )

    if overall.evaluated_count < min_sample_size:
        guidance = (
            f"Insufficient verified sample size for {display_name} "
            f"({overall.evaluated_count} evaluated calls; minimum {min_sample_size} required to claim "
            "statistical strengths or blind spots). Use this persona for analytical frameworks rather than timing."
        )
    elif not strengths and not blind_spots:
        guidance = (
            f"Verified {overall.evaluated_count} calls for {display_name} (mode={hit_mode}, default={primary_horizon}d) "
            "with no extreme statistical skew yet."
        )
    else:
        parts = [
            f"Empirical calibration for {display_name} (mode={hit_mode}, n={overall.evaluated_count}):"
        ]
        if strengths:
            parts.append("Strengths: " + " ".join(strengths))
        if blind_spots:
            parts.append("Blind spots / caveats: " + " ".join(blind_spots))
        guidance = " ".join(parts)

    return strengths, blind_spots, guidance
