<div align="center">

# BackCast

**유튜브 주식 크리에이터의 투자 철학을 증류하고, 과거 발언을 실제 주가로 사후 검증(Backcast)해 캘리브레이션된 투자위원회(IC)를 구축하는 오픈소스 엔진**

[![CI](https://github.com/devMinseok/BackCast/actions/workflows/ci.yml/badge.svg)](https://github.com/devMinseok/BackCast/actions/workflows/ci.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-3776ab.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-22c55e.svg)](LICENSE)
[![Zero-Infra](https://img.shields.io/badge/infra-local%20SQLite%20%2B%20uv-38bdf8.svg)](#10초-오프라인-체험-api-키-불필요)

[English](README.md) · **한국어**

</div>

---

대부분의 “유튜브 AI 챗봇”은 자막 원본을 벡터 DB에 그대로 넣고 말투만 흉내 냅니다. 실전 투자에서 단순 RAG가 실패하는 이유는 명확합니다: **시장 국면(금리·변동성)은 계속 바뀌고**, **채널 영상의 절반은 브이로그·홍보·잡담이며**, **과거 콜이 실제로 맞았는지 검증 없이 추종하면 확증편향만 증폭**되기 때문입니다.

**BackCast**는 유튜브 크리에이터를 단순 대화 상대가 아닌 **검증 가능한 의사결정 프레임워크**로 다룹니다:

1. **AI 자동 선별 (2-Stage Triage)**: 자막을 받기 전 제목·메타데이터만 스캔해 AI가 브이로그·홍보·쇼츠를 걸러내고 핵심 투자 영상만 선별합니다.
2. **4계층 지식 증류 (Distill)**: 타임스탬프 인용이 강제된 **투자 원칙(Heuristics), 가중치 체크리스트, 시점별 콜(Dated Claims), 인지 편향**을 사람이 직접 편집 가능한 Markdown/YAML로 추출합니다.
3. **과거 발언 백테스팅 (Verify)**: 추출된 과거 콜을 `30일 / 90일 / 180일 / 365일` 실제 주가 및 벤치마크 초과수익(Alpha)으로 채점해 크리에이터별 **강점과 블라인드스팟**을 정량화합니다.
4. **캘리브레이션된 투자위원회 (Advise)**: 성향이 다른 여러 페르소나로 실시간 종목을 채점하고, 과거 오판 이력 경고와 **Devil's Advocate(레드팀) 프리모텀**까지 결합합니다.

<p align="center">
  <img src="docs/assets/scorecard-preview.png" alt="BackCast Standalone HTML Creator Verification Scorecard" width="100%" />
  <br />
  <sub><em><code>uv run backcast demo</code>로 생성되는 Zero-CDN 인터랙티브 HTML 스코어카드 리포트.</em></sub>
</p>

---

## 10초 오프라인 체험 (API 키 불필요)

Docker도, 외부 DB도, API 키도 필요 없습니다. 내장 합성 데모로 전체 파이프라인(`distill → verify → report.html → 투자위원회 메모`)을 2초 만에 체험할 수 있습니다:

```bash
git clone https://github.com/devMinseok/BackCast.git && cd BackCast
uv sync --extra dev
uv run backcast demo --open
```

<details>
<summary><strong><code>uv run backcast demo</code>가 생성하는 실제 NVDA 투자위원회 메모 미리보기</strong></summary>

```markdown
# BackCast Investment Committee Memo — NVDA (US)

- Live Snapshot: Price=$145.20 | Fwd P/E=33.8x | Rev Growth=+68.4% | Margin=55.2% | 90d Ret=+14.8%
- Market Regime: Date=2026-01-15 | Regime=risk_on | SPY=608.00 | 90dRet=+6.1% | VIX=16.4 | US10Y=4.35%

## Executive Synthesis
Macro Pulse는 Risk-on 국면과 +68% 매출 가속을 근거로 강한 Bullish(5.00/5.00)인 반면,
Value Hawk는 뛰어난 FCF($61.5B)를 인정하면서도 33.8x Forward P/E 부담으로 Neutral(4.00/5.00)을
제시했습니다. 백테스트 캘리브레이션상 Value Hawk는 과거 NVDA의 CAPEX 사이클에서 밸류에이션
고정관념으로 조기 약세 콜을 낸 이력이 있으며, Macro Pulse는 후반부 낙폭 리스크를 과소평가할 수 있습니다.

## Red Team (Devil's Advocate)
- Pre-Mortem (12개월 내 -40% 시나리오): 주요 하이퍼스케일러 2곳이 AI 소프트웨어 수익성 검증을 위해
  12개월 인프라 소화(Digestion) 구간을 선언하며 매출 성장률이 68% → 15%로 둔화, Fwd P/E 34x → 20x 압축.
```

</details>

---

## 단순 YouTube RAG vs. BackCast

| 항목 | 단순 YouTube RAG 챗봇 | **BackCast** |
|---|---|---|
| **영상 수집** | 브이로그·홍보·쇼츠까지 무분별하게 수집 | **2단계 AI Triage**가 메타데이터로 핵심 투자 영상만 먼저 선별 |
| **시점 인식** | 2022년 하락장 발언과 2026년 상승장 발언을 혼용 | 업로드 시점의 **시장 레짐 (`SPY`·`VIX`·미 10년물)** 자동 태깅 |
| **사후 검증** | 해당 유튜버가 실제로 맞췄는지 알 수 없음 | **`30/90/180/365일` 수익률·방향성 알파·최대낙폭** 자동 백테스트 |
| **편향 제어** | 단일 유튜버 추종으로 확증편향 극대화 | **다중 페르소나 투자위원회(IC)** + 블라인드스팟 경고 + **레드팀 프리모텀** |
| **투명성 & 제어** | 블랙박스 벡터 DB 청크 | 사람이 직접 수정 가능한 `playbook.md`, `checklist.yaml`, `@timestamp` 인용 링크 |
| **인프라 & 비용** | Docker·벡터 DB 필수, API 비용 예측 불가 | **로컬 SQLite** 체크포인트(중단 후 재개), `--dry-run` 비용 사전 추정 |

---

## 아키텍처

```mermaid
flowchart LR
    YT["YouTube 채널 / 재생목록"] --> Scan["0. 메타데이터 초고속 스캔"]
    Scan --> Triage["1. AI 배치 선별 (Triage)<br/>핵심 투자 영상만 채택"]
    Triage --> Ingest["2. 수집 (Ingest)<br/>자막 + 발행 시점 시장 레짐"]
    Ingest --> DB[("로컬 SQLite<br/>체크포인트 & 주가 캐시")]
    DB --> Distill["3. 4계층 지식 증류<br/>원칙 / 체크리스트 /<br/>시점별 콜 / 편향"]
    Distill --> Files["편집 가능한 아티팩트<br/>playbook.md, checklist.yaml,<br/>claims.jsonl"]
    Files --> Verify["4. 백테스트 검증<br/>30/90/180/365일 수익률,<br/>알파 & 블라인드스팟"]
    Verify --> Report["scorecard.json +<br/>독립형 report.html"]
    Market["플러그인형 마켓 프로바이더<br/>(기본: 미국 / YahooFinance)<br/>PR로 KRX·코인 등 확장"] --> Ingest
    Market --> Verify
    Market --> Advise
    Files --> Advise["5. 투자위원회 (IC)<br/>실시간 재무 + 체크리스트 채점<br/>캘리브레이션 + 레드팀"]
    Report --> Advise
```

---

## 실전 워크플로우

### 1. LLM 모델 설정 (LiteLLM 기반 BYOK)
```bash
cp .env.example .env
# Gemini, OpenAI, Anthropic 또는 로컬 무료 Ollama(예: ollama/qwen2.5:14b) 모두 지원
```

### 2. AI 자동 선별 후 핵심 영상만 수집
```bash
# AI 선별 결과 미리보기 (workspace/channels/<slug>/triage.yaml 저장)
uv run backcast triage "https://www.youtube.com/@채널명/videos" \
  --slug value_ch \
  --scan-limit 150 \
  --limit 30 \
  --topic "미국 주식 밸류에이션, 기업 해자, 매크로 사이클"

# 선별 통과된 영상만 자막 & 발행 시점 시장 레짐 수집
uv run backcast ingest --slug value_ch --from-triage

# 또는 한 번에 AI 선별 + 수집 실행
uv run backcast ingest "https://www.youtube.com/@다른채널/videos" \
  --slug macro_ch --triage --scan-limit 150 --limit 30
```

### 3. 비용 미리보기 & 4계층 플레이북 증류
```bash
uv run backcast distill value_ch --dry-run
uv run backcast distill value_ch --model gemini/gemini-2.5-flash
```
`./workspace/channels/value_ch/`에 `playbook.md`, `checklist.yaml`, `claims.jsonl`이 생성됩니다. (`checklist.yaml`의 가중치나 항목은 직접 수정해 페르소나를 튜닝할 수 있습니다.)

### 4. 과거 콜 백테스팅 & HTML 스코어카드 생성
```bash
uv run backcast verify value_ch --horizon 90 --report --open
```

### 5. 멀티 페르소나 투자위원회 + 레드팀 소집
```bash
uv run backcast advise NVDA \
  --personas value_ch,macro_ch \
  --redteam \
  --out ./workspace/nvda_memo.md
```

---

## 백테스팅 방법론

- **미래 정보 누출 차단**: 진입가는 영상 발행일 종가(주말·공휴일은 7일 내 직후 거래일 종가)를 사용합니다.
- **미경과 기간 분리**: 아직 만기가 도래하지 않은 구간은 `pending`으로 분리해 적중률 분모에서 제외합니다.
- **방향성 알파(Directional Alpha)**:
  - `bullish` 콜: `자산 수익률 − 벤치마크 수익률` (`자산 수익률 > 0`이면 Hit)
  - `bearish` / `avoid` 콜: `벤치마크 수익률 − 자산 수익률` (`자산 수익률 < 0`이면 Hit)
- **최대 역행폭(Max DD)**: 매수 콜은 구간 내 고점 대비 최대 낙폭, 매도/회피 콜은 저점 대비 최대 역행 반등폭을 계산합니다.
- **결정론적 가중평균**: 투자위원회 체크리스트 가중평균 점수는 LLM 산수에 의존하지 않고 Python에서 정확히 재계산합니다.

---

## 플러그인형 마켓 데이터 확장 (PR 환영)

`MarketDataProvider` 프로토콜과 Python `entry_points`(`backcast.market_providers`)로 새 시장을 깔끔하게 추가할 수 있습니다. (`uv run backcast providers`로 등록 현황 확인)

| 시장 | 프로바이더 | 상태 | 기본 벤치마크 |
|---|---|---|---|
| **미국 주식 / ETF** | `us_yahoo` | 기본 내장 (SQLite 캐시) | `SPY` |
| **한국 주식 (KRX / DART)** | `kr_pykrx` | **PR 환영** | `KOSPI` |
| **암호화폐** | `crypto_ccxt` | **PR 환영** | `BTC-USD` |
| **일본 / 유럽** | `jp_*` / `eu_*` | **PR 환영** | `EWJ` / `VGK` |

모듈 파일 1개 추가 + 공용 계약 테스트(`tests/market/test_provider_contract.py`) 통과만으로 새 시장을 붙일 수 있습니다. 자세한 방법은 [CONTRIBUTING.md](CONTRIBUTING.md)를 참고하세요.

---

## 로드맵

- **v0.1 (현재)**: 2단계 AI 영상 선별, 체크포인트 기반 4계층 증류, `--dry-run` 비용 추정, 미국 주식 백테스터, Zero-CDN HTML 스코어카드, 다중 페르소나 투자위원회 + 레드팀, 오프라인 합성 데모.
- **v0.2 (예정)**:
  - `backcast mcp`: Claude Desktop / Claude Code용 네이티브 MCP 서버 (추가 API 비용 없이 Claude 구독제로 전체 워크플로우 실행).
  - `backcast eval`: 과거 데이터로 학습 후 미공개 최근 영상에 대한 페르소나 싱크로율을 측정하는 Time-Split 검증.
  - 화면 차트·재무제표 표 키프레임 멀티모달 OCR 추출.
  - 커뮤니티 마켓 프로바이더 (KRX, Crypto, JP/EU).

---

## 면책 및 저작권 안내

- **투자 자문 아님**: BackCast는 오픈소스 리서치·백테스팅·교육 도구이며, 어떠한 출력물도 투자·재무·법률·세무 자문이 아닙니다. 과거 적중률은 미래 수익을 보장하지 않습니다.
- **엔진/데이터 분리**: 본 저장소에는 소프트웨어 엔진, 스키마, 테스트, 합성 데모 데이터만 포함됩니다. 실제 크리에이터의 자막·플레이북·스코어카드는 `.gitignore`된 로컬 워크스페이스(`workspace/`)에만 저장되며, 공개 저장소에 커밋하지 마십시오.

## 라이선스

MIT — [LICENSE](LICENSE) 참고.
