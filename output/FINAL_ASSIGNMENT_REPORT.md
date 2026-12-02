# Final Assignment Report

## Execution status: NOT COMPLETE

This is a truthful status report, not a claim that data collection or modeling completed. The required `output/predictions.csv`, `output/metrics.csv`, `output/technical_analysis.csv`, model artifacts, and generated charts are not available because the pipeline could not import pandas in this Windows environment under either Python 3.14.3 or Python 3.11.9. Python reported that an Application Control policy blocked pandas' native extension DLLs. The pipeline stopped during imports, before calling Apify, Exa, or Yahoo Finance.

No live collection or paid Apify actor run was performed. No metrics, sentiment summaries, forecasts, or support/resistance values are fabricated below.

## Stocks in scope

| Exchange | Ticker | Company |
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

## Configured sources

| Market | Source | Apify actor | Configured Telegram channels |
|---|---|---|---|
| Hong Kong | LIHKG | `claude_code_reviewer~lihkg-scraper` | - |
| Hong Kong | Telegram | `automation-lab~telegram-scraper` | `hkexnews`, `marketfeed` |
| South Korea | Naver Finance | `hgservices~naver-stock-discussion-scraper` | - |
| South Korea | Telegram | `automation-lab~telegram-scraper` | `wowtv_official`, `jeilstock` |

Exa and Yahoo Finance integrations are configured in the project. The requested collection window is the most recent 10 days, but the observed data date range is **unavailable** because collection did not run.

## Results

| Requested result | Status |
|---|---|
| Social and Exa news records | Not collected |
| FinBERT/VADER/LLM sentiment summaries | Not generated; `LLM_API_KEY` is not configured, so LLM scoring is designed to disable gracefully |
| OHLCV history and aligned feature dataset | Not generated |
| XGBoost, LightGBM, and Random Forest models | Not trained |
| Validation, walk-forward, rolling-window, and out-of-sample metrics | Not generated |
| N+1 predictions and technical analysis | Not generated |
| HTML charts and dashboard screenshots | Not generated |

## Validation performed

- Dependency installation from the pinned `requirements.txt`: passed.
- `pip check`: passed.
- Focused actor-configuration and sentiment-fallback tests: 4 passed.
- `compileall`: passed.
- Full `pytest`: blocked at test collection because the Windows Application Control policy blocked native pandas/SciPy DLL imports.
- End-to-end pipeline: blocked at import for the same reason, before any provider requests.
- Streamlit startup: blocked because Windows Application Control prevented the environment's `streamlit.exe` from running.

## Limitations

- This environment policy must be resolved by its administrator or the project must be run in an approved Python environment; this report does not attempt to bypass that policy.
- No live API data was fetched; actor execution may incur Apify charges and should only be run in an environment where the complete pipeline can proceed.
- No model-performance or investment conclusions can be drawn without collected data and successful evaluation.
- The LLM scorer is optional and is disabled until an `LLM_API_KEY` is configured.

## Reproduction

1. Use Python 3.11.9 and create a fresh virtual environment.
2. Install dependencies with `python -m pip install -r requirements.txt`.
3. Copy `.env.example` to `.env` and configure valid Apify and Exa credentials; optionally configure `LLM_API_KEY`.
4. Confirm the environment allows importing pandas, SciPy, scikit-learn, PyTorch, and Streamlit.
5. Run `python run_pipeline.py`; this invokes configured actors and may incur charges.
6. Launch `streamlit run src/dashboard/app.py`.
7. Run `python -m pytest` and `python -m compileall -q src run_pipeline.py tests`.
