# SDV Pipeline — Synthetic Data Generator

A bank-grade synthetic data generation pipeline with LLM-driven constraint enforcement. Generates privacy-preserving synthetic datasets from real data, enforcing complex business rules via AWS Bedrock (Claude 3.5 Sonnet).

---

## Quick Start

### 1. Install

```bash
git clone <repository-url>
cd synthetic_data_gen

python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure AWS (required for LLM constraint generation)

```bash
aws configure          # enter Access Key, Secret Key, region: us-east-1
# or
export AWS_PROFILE=your-profile-name
```

### 3. Launch the UI

```bash
streamlit run app/main.py
```

Opens at `http://localhost:8501`. Upload a CSV, paste business rules, click **Generate Data**.

### 4. Or use the CLI

```bash
# Profile your data (no AWS needed)
python -m src.sdv_pipeline.cli profile data.csv

# Dry-run constraint validation (no AWS needed)
python -m src.sdv_pipeline.cli dry-run data.csv --rules rules.txt

# Full pipeline — generate synthetic data (requires AWS)
python -m src.sdv_pipeline.cli run data.csv \
  --rules rules.txt \
  --rows 500 \
  --seed 42

# With a specific model
python -m src.sdv_pipeline.cli run data.csv \
  --rules rules.txt \
  --bedrock-model-id global.anthropic.claude-sonnet-4-5-20250929-v1:0
```

---

## How It Works

Eight-stage pipeline:

```
1. Data Profiling          → column types, stats, PII detection
2. SDV Metadata Detection  → infer SDV column types
3. LLM Constraint Gen      → Claude reads rules → structured constraints (AWS Bedrock)
4. Constraint Compilation  → compile to SDV, programmable, post-processing layers
5. Metadata Application    → apply enhanced types (Faker providers, datetime formats)
6. SDV Synthesis           → GaussianCopula fit + sample
7. Post-Processing         → 10-stage constraint enforcement + repair
8. Final Output            → CSV + JSON report + artifacts
```

---

## Streamlit UI

Four screens:

| Screen | Description |
|--------|-------------|
| **Upload** | CSV or Parquet upload, auto-profiling, column type badges, data preview |
| **Configure** | Business rules text area, row count, seed, ID regex hints |
| **Running** | Live stage progress, elapsed timer, ETA hints for LLM and synthesis stages |
| **Results** | Metric cards, data preview (100 rows), constraint table, CSV + JSON downloads |

---

## CLI Commands

| Command | Purpose | AWS Required |
|---------|---------|:---:|
| `check` | Verify installation and AWS connectivity | No |
| `profile <file>` | Analyse data structure and column stats | No |
| `dry-run <file> --rules <file>` | Validate constraints without generating data | No |
| `run <file> --rules <file>` | Full synthetic data generation | Yes |
| `report <bundle>` | Analyse a saved pipeline result bundle | No |

```bash
python -m src.sdv_pipeline.cli run data.csv \
  --rules rules.txt \
  --size 1000 \
  --seed 42 \
  --region us-east-1
```

---

## Test Datasets

Ready-to-use datasets in `tests/datasets/`. Each folder contains `data.csv` and `business_rules.txt`.

### General Banking

| Dataset | Rows | Cols | Rules | Domain |
|---------|-----:|-----:|------:|--------|
| `customer_accounts/` | 500 | 9 | 10 | Retail banking — accounts, balances, credit scores |
| `insurance_claims/` | 1 000 | 14 | 13 | Insurance — claims lifecycle, approvals, fraud scores |
| `aml_monitoring/` | 1 500 | 17 | 14 | AML — transaction alerts, risk scores, SAR filing |

### Swap / Derivatives

| Dataset | Rows | Cols | Rules | Instrument |
|---------|-----:|-----:|------:|-----------|
| `irs_trades/` | 300 | 16 | 20 | Interest Rate Swap — fixed/floating legs, CCY↔index alignment |
| `cds_trades/` | 300 | 15 | 15 | Credit Default Swap — spread tiers by rating, ISDA restructuring clauses |
| `trs_trades/` | 300 | 15 | 14 | Total Return Swap — asset types, return vs funding leg parties |
| `equity_swap_trades/` | 300 | 14 | 17 | Equity Swap — index vs single-name rules, dividend treatment |

> The FX Swap dataset used in the original test suite lives at `tests/swap_trade_test/`.

### Notable constraint coverage across datasets

| Constraint type | Example dataset |
|----------------|----------------|
| `REGEX_MATCH` | All trade IDs (`IRS-00000001`, `CDS-00000001`, …) |
| `VALUE_IN_SET` | `floating_index`, `restructuring_clause`, `alert_type` |
| `INEQUALITY` (date) | `effective_date ≥ trade_date`, `maturity_date > effective_date` |
| `INEQUALITY` (value) | `approved_amount ≤ claim_amount` |
| `SCALAR_RANGE` | `fixed_rate`, `spread_bps`, `risk_score`, `fraud_score` |
| `CONDITIONAL` | SOFR→USD, Sanctions-Hit→risk≥75, Index→Excluded dividends |
| `UNIQUE` | All ID columns |
| `NULL_PATTERN` | `settlement_date` null unless status=Settled |

---

## Architecture

```
src/sdv_pipeline/
├── cli.py                        ← Typer CLI (5 commands)
├── core/
│   ├── pipeline.py               ← SyntheticDataPipeline orchestrator
│   ├── profiling/
│   │   ├── profiler.py           ← DataProfiler (semantic type detection, PII masking)
│   │   └── llm_interface.py      ← BedrockLLMInterface (Claude 3.5 Sonnet)
│   ├── constraints/
│   │   ├── compiler.py           ← ConstraintCompiler
│   │   └── factory.py            ← ProgrammableConstraintFactory (19+ types)
│   └── enforcement/
│       └── post_processor.py     ← PostProcessor (10-stage enforcement)
├── models/
│   ├── profile.py                ← DataProfile, ColumnProfile
│   ├── constraints.py            ← ConstraintSpec
│   └── metadata.py               ← EnhancedMetadata
app/
├── main.py                       ← Streamlit entry point
├── state.py                      ← Session state management
├── pipeline_runner.py            ← Background thread + queue
└── screens/
    ├── upload.py                 ← Screen 1
    ├── configure.py              ← Screen 2
    ├── running.py                ← Screen 3
    └── results.py                ← Screen 4
```

---

## AWS / Bedrock Model

The pipeline uses **Claude Sonnet 4.5** via a global inference profile by default:

```
global.anthropic.claude-sonnet-4-5-20250929-v1:0
```

Credentials are loaded from `.env` in the project root:

```
AWS_ACCESS_KEY_ID=...
AWS_SECRET_ACCESS_KEY=...
AWS_DEFAULT_REGION=us-east-1
```

Before running, ensure model access is enabled in **AWS Console → Bedrock → Model access**.

---

## Troubleshooting

**Verify credentials**
```bash
aws sts get-caller-identity
```

**Pipeline health check**
```bash
python -m src.sdv_pipeline.cli check
```

**Common data issues**
- CSV must have a header row
- Column names should use underscores, not spaces
- Date columns should be ISO format (`YYYY-MM-DD`)
# sdv
