"""Comprehensive regression tests for scoring accuracy, KR/macro markets, conditional claims, citation grounding, and auto-resume."""

from __future__ import annotations

from datetime import date, timedelta

import pytest

from backcast.distill.grounding import verify_extraction_citations
from backcast.ingest import youtube as yt_mod
from backcast.ingest.youtube import FetchPolicy, YouTubeIngestor
from backcast.market.providers.kr_yahoo import KoreaYahooProvider
from backcast.market.providers.memory import InMemoryMarketProvider
from backcast.market.providers.yahoo import YahooFinanceProvider, _covers_range
from backcast.market.registry import MarketProviderRegistry, infer_market_for_ticker
from backcast.mcp.service import BackCastMCPService
from backcast.models import (
    Citation,
    DatedClaim,
    Heuristic,
    PricePoint,
    TranscriptSegment,
    VideoCandidate,
    VideoExtractionResult,
    VideoRecord,
)
from backcast.storage import CheckpointStore
from backcast.verify import BacktestVerifier


def _daily(start: date, values: list[float]) -> list[PricePoint]:
    return [
        PricePoint(date=start + timedelta(days=i), close=v, adjusted_close=v)
        for i, v in enumerate(values)
    ]


# --- 1. Price cache interior gap bug ---


def test_price_cache_detects_interior_gaps_and_refetches(tmp_path, monkeypatch) -> None:
    start = date(2025, 1, 1)
    end = date(2025, 6, 1)

    # Endpoints exist, but a 60-day hole exists in the middle.
    gapped = [
        PricePoint(date=date(2025, 1, 2), close=100.0, adjusted_close=100.0),
        PricePoint(date=date(2025, 1, 3), close=101.0, adjusted_close=101.0),
        PricePoint(date=date(2025, 5, 29), close=120.0, adjusted_close=120.0),
        PricePoint(date=date(2025, 5, 30), close=121.0, adjusted_close=121.0),
    ]
    assert _covers_range(gapped, start, end) is False

    store = CheckpointStore(tmp_path / "gap.sqlite3")
    store.save_prices("us_yahoo", "SPY", gapped)

    provider = YahooFinanceProvider(cache=store)
    refetched = _daily(start, [100.0 + i * 0.2 for i in range(155)])
    remote_calls: list[tuple[str, date, date]] = []

    def fake_remote(symbol: str, s: date, e: date) -> list[PricePoint]:
        remote_calls.append((symbol, s, e))
        return refetched

    monkeypatch.setattr(provider, "_fetch_history_remote", fake_remote)

    result = provider.get_price_history("SPY", start, end)
    assert len(remote_calls) == 1
    assert len(result) == len(refetched)

    # Now cache is contiguous, so a second call hits cache with zero remote requests.
    result2 = provider.get_price_history("SPY", start, end)
    assert len(remote_calls) == 1
    assert len(result2) >= 150


# --- 2. Strict alpha scoring, min sample size, per-claim horizon, and T+1 entry ---


def test_gold_underperforming_spy_is_miss_in_alpha_mode() -> None:
    start = date(2024, 1, 1)
    # 400 days: Gold +1.5% over 365d, SPY +13% over 365d -> alpha = -11.5% -> MISS!
    gold_vals = [2000.0 * (1.0 + 0.015 * i / 365.0) for i in range(400)]
    spy_vals = [470.0 * (1.0 + 0.13 * i / 365.0) for i in range(400)]

    provider = InMemoryMarketProvider(
        prices={"GC=F": _daily(start, gold_vals), "SPY": _daily(start, spy_vals)},
        supported_markets=frozenset({"US", "COMMODITY"}),
    )
    reg = MarketProviderRegistry()
    reg.register(provider)

    cite = Citation(video_id="v1", timestamp_sec=30, quote="Gold bullish long term")
    claim = DatedClaim(
        id="cl_gold",
        channel_slug="macro",
        video_id="v1",
        published_at=start,
        raw_mention="금",
        ticker="GC=F",
        market="COMMODITY",
        stance="bullish",
        horizon="long_term",
        thesis="Gold rallies long term",
        citation=cite,
    )

    verifier = BacktestVerifier(
        market_registry=reg,
        horizons_days=[30, 90, 180, 365],
        primary_horizon_days=90,
        as_of=date(2025, 2, 1),
    )
    sc = verifier.verify_channel("macro", "Macro", [claim])
    v = sc.verifications[0]

    # T+1 entry: published 2024-01-01 -> entry 2024-01-02 (not 01-01!)
    assert v.entry_date == date(2024, 1, 2)
    # Long-term claim uses 365d primary horizon, NOT 90d!
    assert v.primary_horizon_days == 365
    perf_365 = v.horizons[365]
    assert perf_365.direction_hit is True
    assert perf_365.beat_benchmark is False
    assert perf_365.outcome == "miss"
    assert v.primary_outcome == "miss"

    # Small sample guard: n=1 < 5 -> no overstated strengths/blind spots!
    assert sc.sample_sufficient is False
    assert sc.strengths == []
    assert sc.blind_spots == []
    assert "Insufficient verified sample size" in sc.calibration_guidance


def test_claim_horizon_routing_short_vs_long() -> None:
    start = date(2024, 1, 1)
    # Asset rallies +15% in first 30d, then crashes to -20% by 365d.
    vals = []
    for i in range(400):
        if i <= 35:
            vals.append(100.0 + i * 0.5)
        else:
            vals.append(max(70.0, 117.5 - (i - 35) * 0.12))
    spy = [100.0 + i * 0.01 for i in range(400)]

    provider = InMemoryMarketProvider(
        prices={"ABC": _daily(start, vals), "SPY": _daily(start, spy)}
    )
    reg = MarketProviderRegistry()
    reg.register(provider)
    cite = Citation(video_id="v1", timestamp_sec=10, quote="ABC call")

    short_claim = DatedClaim(
        id="c_short",
        channel_slug="ch",
        video_id="v1",
        published_at=start,
        raw_mention="ABC",
        ticker="ABC",
        stance="bullish",
        horizon="short_term",
        thesis="30d bounce",
        citation=cite,
    )
    long_claim = DatedClaim(
        id="c_long",
        channel_slug="ch",
        video_id="v1",
        published_at=start,
        raw_mention="ABC",
        ticker="ABC",
        stance="bullish",
        horizon="long_term",
        thesis="1yr compounder",
        citation=cite,
    )

    sc = BacktestVerifier(reg, horizons_days=[30, 90, 365], as_of=date(2025, 2, 1)).verify_channel(
        "ch", "Creator", [short_claim, long_claim]
    )
    by_id = {v.claim_id: v for v in sc.verifications}
    assert by_id["c_short"].primary_horizon_days == 30
    assert by_id["c_short"].primary_outcome == "hit"
    assert by_id["c_long"].primary_horizon_days == 365
    assert by_id["c_long"].primary_outcome == "miss"


# --- 3. Korea market provider, tickers, FX, and KOSPI regime ---


def test_korea_and_global_macro_normalization_and_regime(tmp_path) -> None:
    store = CheckpointStore(tmp_path / "kr.sqlite3")
    kr = KoreaYahooProvider(cache=store)
    us = YahooFinanceProvider(cache=store)

    assert kr.normalize_ticker("005930") == "005930.KS"
    assert kr.normalize_ticker("005930.KS") == "005930.KS"
    assert kr.normalize_ticker("KOSDAQ:247540") == "247540.KQ"
    assert kr.normalize_ticker("코스피") == "^KS11"
    assert kr.normalize_ticker("원/달러") == "KRW=X"
    assert kr.get_benchmark_symbol("KR") == "^KS11"

    assert us.normalize_ticker("GC=F") == "GC=F"
    assert us.normalize_ticker("금") == "GC=F"
    assert us.normalize_ticker("KRW=X") == "KRW=X"
    assert us.normalize_ticker("005930") is None  # Handled by KR, not US

    assert infer_market_for_ticker("005930") == "KR"
    assert infer_market_for_ticker("005930.KS") == "KR"
    assert infer_market_for_ticker("코스피") == "KR"
    assert infer_market_for_ticker("KRW=X") == "FX"
    assert infer_market_for_ticker("GC=F") == "COMMODITY"

    # Seed KOSPI crash (-35% over 90d) while US VIX is calm -> Korea regime MUST be risk_off!
    start = date(2024, 12, 20)
    kospi_crash = _daily(start, [2800.0 - i * 9.0 for i in range(125)])
    usdkrw_rise = _daily(start, [1320.0 + i * 1.2 for i in range(125)])
    calm_vix = _daily(start, [14.5] * 125)

    store.save_prices("kr_yahoo", "^KS11", kospi_crash)
    store.save_prices("kr_yahoo", "KRW=X", usdkrw_rise)
    store.save_prices("kr_yahoo", "^VIX", calm_vix)

    regime = kr.get_market_regime(date(2025, 4, 10))
    assert regime is not None
    assert regime.market == "KR"
    assert regime.benchmark_symbol == "^KS11"
    assert regime.benchmark_90d_return_pct is not None and regime.benchmark_90d_return_pct < -25.0
    assert regime.usdkrw is not None and regime.usdkrw > 1400.0
    assert regime.regime_label == "risk_off"


# --- 4. Conditional macro claims lifecycle ---


def test_conditional_claim_tracks_pending_then_scores_when_triggered(tmp_path) -> None:
    start = date(2025, 1, 1)
    # Asset flat until Mar 1 (day 59), then rallies +25% after trigger!
    vals = [100.0 if i < 60 else 100.0 + (i - 60) * 0.35 for i in range(200)]
    spy = [100.0 + i * 0.03 for i in range(200)]

    provider = InMemoryMarketProvider(
        prices={"TLT": _daily(start, vals), "SPY": _daily(start, spy)}
    )
    reg = MarketProviderRegistry()
    reg.register(provider)

    cite = Citation(video_id="v1", timestamp_sec=50, quote="금리가 내리면 채권 반등")
    cond_claim = DatedClaim(
        id="cl_cond",
        channel_slug="macro",
        video_id="v1",
        published_at=start,
        raw_mention="TLT",
        ticker="TLT",
        stance="conditional",
        trigger_condition="연준 기준금리 인하 개시",
        expected_direction="bullish",
        condition_status="untriggered",
        horizon="medium_term",
        thesis="Rate cuts trigger long-bond rally",
        citation=cite,
    )

    verifier = BacktestVerifier(reg, horizons_days=[30, 90], as_of=date(2025, 7, 15))
    sc1 = verifier.verify_channel("macro", "Macro", [cond_claim])
    assert sc1.conditional_claims == 1
    assert sc1.verifications[0].primary_outcome == "conditional_pending"

    # Trigger occurs on 2025-03-02 -> entry starts T+1 (2025-03-03) and scores 90d as HIT!
    triggered = cond_claim.model_copy(
        update={"condition_status": "triggered", "triggered_at": date(2025, 3, 2)}
    )
    sc2 = verifier.verify_channel("macro", "Macro", [triggered])
    v2 = sc2.verifications[0]
    assert v2.entry_date == date(2025, 3, 3)
    assert v2.primary_outcome == "hit"


# --- 5. Citation grounding verifier ---


def test_citation_grounding_detects_hallucinations_and_timestamp_drift(tmp_path) -> None:
    video = VideoRecord(
        video_id="vid_ko",
        channel_slug="kpunch",
        title="한국 증시와 환율 전망",
        published_at=date(2025, 5, 1),
        url="https://www.youtube.com/watch?v=vid_ko",
        language="ko",
        transcript=[
            TranscriptSegment(
                start_sec=60.0,
                duration_sec=8.0,
                text="금리가 본격적으로 인하되기 시작하면 성장주와 금 가격이 반등할 수 있습니다.",
            ),
            TranscriptSegment(
                start_sec=420.0,
                duration_sec=8.0,
                text="원달러 환율이 1450원을 돌파하면 외국인 수급이 이탈할 위험이 큽니다.",
            ),
        ],
    )

    ext = VideoExtractionResult(
        heuristics=[
            Heuristic(
                id="h1",
                rule="금리 인하 시 성장주·금 주목",
                condition="연준 금리 인하",
                action="비중 확대",
                rationale="할인율 하락",
                citations=[
                    Citation(
                        video_id="vid_ko",
                        timestamp_sec=62,
                        # Slightly different spacing from auto-captions -> should PASS
                        quote="금리가 본격적으로 인하되기 시작하면 성장주와 금가격이 반등할 수 있습니다",
                    )
                ],
            ),
            Heuristic(
                id="h2",
                rule="환율 경계",
                condition="환율 급등",
                action="방어",
                rationale="외국인 이탈",
                citations=[
                    Citation(
                        video_id="vid_ko",
                        timestamp_sec=10,  # Wrong timestamp (actually at 420s)
                        quote="원달러 환율이 1450원을 돌파하면 외국인 수급이 이탈할 위험이 큽니다",
                    )
                ],
            ),
        ],
        claims=[
            DatedClaim(
                id="c_fake",
                channel_slug="kpunch",
                video_id="vid_ko",
                published_at=date(2025, 5, 1),
                raw_mention="TSLA",
                ticker="TSLA",
                stance="bullish",
                thesis="Hallucinated call",
                citation=Citation(
                    video_id="vid_ko",
                    timestamp_sec=100,
                    quote="테슬라 주가가 내년에 세 배 오른다고 확신합니다",
                ),
            )
        ],
    )

    report = verify_extraction_citations(ext, video)
    assert report.total_citations == 3
    assert report.verified_count == 1
    assert report.unverified_count == 2
    issues_by_id = {i.item_id: i for i in report.issues}
    assert "timestamp_mismatch" in (issues_by_id["h2"].issue or "")
    assert issues_by_id["h2"].matched_timestamp_sec == 420.0
    assert "quote_not_found" in (issues_by_id["c_fake"].issue or "")

    # MCP service strict_citations=True rejects hallucinated extraction.
    svc = BackCastMCPService(workspace=tmp_path / "ws")
    svc.store.save_video(video)
    with pytest.raises(ValueError, match="unverified citation"):
        svc.save_video_extraction(
            "kpunch",
            "vid_ko",
            claims=[
                {
                    "raw_mention": "TSLA",
                    "ticker": "TSLA",
                    "stance": "bullish",
                    "thesis": "Hallucinated",
                    "timestamp_sec": 100,
                    "quote": "테슬라가 내년에 세 배 오른다고 확신합니다",
                }
            ],
            strict_citations=True,
        )


# --- 6. Auto-resume queue tracking ---


def test_ingest_queue_status_and_auto_resume(tmp_path, monkeypatch, sleeps) -> None:
    store = CheckpointStore(tmp_path / "q.sqlite3")
    cands = [
        VideoCandidate(
            video_id=f"v{i}",
            title=f"Video {i}",
            url=f"https://youtu.be/v{i}",
            published_at=date(2025, 1, 2),
        )
        for i in range(5)
    ]

    monkeypatch.setattr(
        yt_mod,
        "fetch_transcript_segments",
        lambda _vid, languages=None: (
            [TranscriptSegment(start_sec=0.0, duration_sec=2.0, text="sample")],
            "ko",
        ),
    )

    # Simulate virtual clock advancing whenever _sleep is called.
    clock = [1_700_000_000.0]

    def fake_time() -> float:
        return clock[0]

    def fake_sleep(sec: float) -> None:
        sleeps.append(sec)
        clock[0] += sec

    monkeypatch.setattr(yt_mod.time, "time", fake_time)
    monkeypatch.setattr(yt_mod, "_sleep", fake_sleep)

    ingestor = YouTubeIngestor(
        store,
        MarketProviderRegistry(),
        policy=FetchPolicy(min_delay_sec=10, max_delay_sec=20, daily_limit=2),
    )

    # Without auto_resume: stops at 2 and reports accurate remaining queue & next_available_at.
    s1 = ingestor.ingest_candidates(cands, channel_slug="kp", attach_regime=False)
    assert s1.ingested == 2
    assert s1.stopped_reason is not None and "daily limit" in s1.stopped_reason
    assert s1.next_available_at is not None

    q = ingestor.queue_status("kp", cands, now=clock[0])
    assert q.already_ingested == 2
    assert len(q.remaining_video_ids) == 3
    assert q.wait_seconds > 80_000
    assert q.estimated_days_remaining == 1.5

    # With auto_resume=True: automatically waits out 24h windows and finishes remaining 3 videos!
    s2 = ingestor.ingest_candidates(cands, channel_slug="kp", attach_regime=False, auto_resume=True)
    assert s2.skipped_cached == 2
    assert s2.ingested == 3
    assert s2.stopped_reason is None
    assert len(store.list_videos("kp")) == 5
