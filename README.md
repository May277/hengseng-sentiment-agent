# HK / Korea Sentiment-Based Price Prediction Agent

An end-to-end research project for ten equities: five listed in Hong Kong and five in South Korea. It collects public social discussion through Apify, queries Exa for news, retrieves Yahoo Finance OHLCV, scores text with FinBERT/VADER and an optional OpenAI-compatible LLM, and evaluates next-session forecasts with chronological validation, test, and walk-forward backtests.

> **Research disclaimer:** This is an internship research prototype, not investment advice or an execution system. Public social data may be incomplete, actor outputs and source terms vary, and forecasts are uncertain. Yahoo Finance and third-party APIs can change or restrict availability. Validate source permissions and exchange calendars before operational use.

## Universe

| Exchange | Yahoo Finance symbol | Company |
|---|---|---|
| Hong Kong | `0700.HK` | Tencent Holdings |
| Hong Kong | `9988.HK` | Alibaba Group |
| Hong Kong | `3690.HK` | Meituan |
| Hong Kong | `1810.HK` | Xiaomi |
| Hong Kong | `1299.HK` | AIA Group |
| South Korea | `005930.KS` | Samsung Electronics |
| South Korea | `000660.KS` | SK Hynix |
| South Korea | `035420.KS` | NAVER |
| South Korea | `005380.KS` | Hyundai Motor |
| South Korea | `035720.KS` | Kakao |

Social sources are configurable per exchange: LIHKG, Futu/Moomoo, AAStocks, and Telegram for Hong Kong; Naver Finance, Daum Finance, Blind, and Telegram for Korea. LIHKG uses `claude_code_reviewer~lihkg-scraper`, Naver uses `hgservices~naver-stock-discussion-scraper`, and Telegram uses `automation-lab~telegram-scraper`.

## Project layout

```text
hengseng-sentiment-agent/
├── data/
│   ├── raw/                  # Collected posts, news, OHLCV
│   └── processed/            # Scored text and modeling features
├── src/
│   ├── collectors/           # Apify, Exa, Yahoo Finance
│   ├── sentiment/            # FinBERT, VADER, optional LLM
│   ├── features/             # Daily alignment and N+1 targets
│   ├── models/               # XGBoost, LightGBM, Random Forest
│   ├── backtesting/          # Walk-forward and metrics
│   ├── reports/              # Technical summaries and visualizations
│   ├── dashboard/            # Streamlit app
│   └── pipeline.py
├── tests/
├── config/
├── notebooks/
├── output/                   # Metrics, predictions, charts, report, artifacts
├── requirements.txt
├── .env.example
└── run_pipeline.py
```

## Setup (Windows PowerShell)

```powershell
cd "C:\path\to\hengseng-sentiment-agent"
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

`requirements.txt` is a full `pip freeze` from the installed Python 3.11.9 Windows environment, including transitive dependencies. Re-create the same OS/interpreter combination for the closest match; other platforms may need platform-specific wheel resolution. The first FinBERT run downloads the public `ProsusAI/finbert` model from Hugging Face and needs network access; cache it before running in a restricted environment.

## API setup

### Apify

1. Create an Apify account and put its token in `APIFY_TOKEN` in `.env`.
2. The configured actor IDs are `claude_code_reviewer~lihkg-scraper` (Hong Kong LIHKG), `hgservices~naver-stock-discussion-scraper` (South Korea Naver Finance), and `automation-lab~telegram-scraper` (both exchanges). Change IDs only if you have verified access and compatible input schemas.
3. Keep the input variables in `.env` aligned with each actor's current public input schema. The checked-in `.env.example` contains these defaults:

   ```dotenv
   APIFY_INPUT_HK_LIHKG={"mode":"search","order":"desc_reply_time","maxItems":50,"aiLabels":false}
   APIFY_INPUT_KR_NAVER={"maxResults":100}
   APIFY_INPUT_HK_TELEGRAM={"channels":["hkexnews","marketfeed"],"maxMessages":100}
   APIFY_INPUT_KR_TELEGRAM={"channels":["wowtv_official","jeilstock"],"maxMessages":100}
   ```

The collector invokes one actor per configured source and ticker, expecting its dataset items to include text/content and a timestamp. Telegram requests use the following public channels and ticker-specific keyword filters:

| Market | Telegram channel | Why selected |
|---|---|---|
| Hong Kong | [@hkexnews](https://t.me/hkexnews) | HKEX regulatory announcements and listed-company notices |
| Hong Kong | [@marketfeed](https://t.me/marketfeed) | Public market-news feed; includes Hang Seng/index headlines |
| South Korea | [@wowtv_official](https://t.me/wowtv_official) | Korea Economic TV stock and market updates |
| South Korea | [@jeilstock](https://t.me/jeilstock) | Korean equities research and company-analysis posts |

The runtime adds ticker-specific keyword lists to Telegram requests, `lastNDays=10`, and `maxMessages=100`; LIHKG receives ticker-specific search terms, `dateFrom=10d`, and `maxItems=50`; Naver receives the stock code, a 10-day `dateFrom`, and `maxResults=100`. The collector normalizes common field names for post text, timestamps, reactions, comments, forwards, views, and follower counts. Missing engagement values remain null in raw data and are zero-filled only while calculating engagement features. Each selected actor is run per ticker and may incur pay-per-event charges ([Telegram](https://apify.com/automation-lab/telegram-scraper), [LIHKG](https://apify.com/claude_code_reviewer/lihkg-scraper), [Naver](https://apify.com/hgservices/naver-stock-discussion-scraper)); check actor terms, source permissions, and your Apify spend limit before collection.

### Exa

Create an API key in the Exa dashboard and set `EXA_API_KEY`. For each ticker the collector performs relevant, recent (lookback-filtered), and top-relevance news searches. It persists title/text, source URL, publication date when Exa provides it, company, and retrieval pass. Missing provider publication dates are retained as missing; the pipeline does not invent dates.

### Optional LLM scorer

Set `LLM_API_KEY`, `LLM_BASE_URL`, and `LLM_MODEL` for an OpenAI-compatible chat completions endpoint. The expected response is JSON with `label` (`bullish`, `bearish`, `neutral`) and `confidence` between 0 and 1. If no key is set, the scored result is the FinBERT/VADER ensemble and the LLM score is null. FinBERT and VADER run locally; API failures are logged and do not replace their scores.

## Run

```powershell
# Collect the last 10 days of social/news data, download prices, score, train, and report
python run_pipeline.py

# Re-run features/models/reports from saved CSVs without calling Apify or Exa
python run_pipeline.py --no-collect

# Launch the dashboard in another terminal
streamlit run src/dashboard/app.py

# Focused tests
python -m pytest
```

Configure `PRICE_PERIOD` in `.env` (default `2y`) for the OHLCV history. Yahoo Finance symbols use `.HK` for Hong Kong and `.KS` for KOSPI listings. `DATA_DIR`, `OUTPUT_DIR`, `LOG_LEVEL`, and `REQUEST_TIMEOUT_SECONDS` can also be set in `.env`.

## Pipeline outputs

* `data/raw/social_posts.csv`, `news.csv`, and `prices_<ticker>.csv`
* `data/processed/social_scored.csv`, `news_scored.csv`, and `features.csv`
* `output/metrics.csv`: MAE, RMSE, MAPE, direction accuracy, precision, recall, and F1 for validation, untouched test, expanding walk-forward, and rolling-window slices
* `output/predictions.csv`: held-out predictions/actuals and the latest next-session forecast
* `output/technical_analysis.csv`: ticker, asset name, latest sentiment, direction, current price, 20/60-session support and resistance, predicted next price, and predicted return
* `output/feature_importance.csv`, `output/ranking_*.csv`, `output/models/*.joblib`
* `output/charts/*.html`: sentiment/news trends, social mention ranking, feature importance, prediction-vs-actual, and per-ticker support/resistance charts
* `output/FINAL_ASSIGNMENT_REPORT.md`: observed collection dates, source configuration, sentiment summaries, model metrics, predictions, technical levels, limitations, and reproduction steps
* `output/dashboard_screenshots/`: reserved for reviewer-generated browser screenshots; the pipeline does not create screenshots without a browser session.

The prediction target at row *t* is the next available market session's return and closing price. Exchange-local timestamps are normalized to the Hong Kong or Seoul date; sentiment is shifted before joining market rows to avoid same-session lookahead. Feature imputers are fit inside estimator pipelines. The chronological split is 60% train, 20% validation, and 20% test. Each ticker's model family is selected using validation RMSE; test metrics are calculated on the later test partition without selecting on its results. Expanding walk-forward and rolling-window evaluations start at the validation boundary. The final selected estimator is refit on all labeled history for the latest forecast.

Support and resistance are trailing 20-session extrema; trend uses 5/20-session moving averages. `bullish_probability` is a transparent score proxy derived from predicted return, **not** a calibrated probability. The dashboard and charts are available after at least one successful pipeline run.

## Reproducibility

* Use Python 3.11.9 and the exact dependency versions in `requirements.txt`; keep `.env` private.
* `random_state=42` is fixed for model fitting. Preserve raw CSVs and output CSVs for audit. Collection timestamps, source actor versions, Exa ranking, Yahoo Finance history, and FinBERT model revisions can change; record the run date, actor versions, API request inputs, and model revision when reproducing a run.
* The first FinBERT download and live provider responses are external dependencies. For fully repeatable model experiments, retain the scored input CSVs and use `--no-collect`.
* No orders are placed and no external trading account is accessed.

## Notes and limitations

Daily market rows use each provider's returned timestamps normalized to a date; the current version does not implement exchange-specific holidays or timezone-aware market-close cutoffs. Social relevance matching is delegated to the configured actor input, so configure actor queries carefully and audit ticker/company ambiguity. Data collection surfaces missing actor configuration as a warning and fails if it obtains no social posts. Model results on a small, noisy sample are not evidence of investment performance.
