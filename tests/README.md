# SDV Pipeline Test Suite

Complete testing guide for the SDV synthetic data generation pipeline.

## 🚀 Quick Start

### Run All Tests

```bash
# From project root directory

# Basic tests (no AWS required)
python tests/basic_test/simple_test.py
python tests/swap_trade_test/simple_swap_test.py

# LLM integration test (requires AWS)
python tests/swap_trade_test/llm_swap_test.py

# Complete CLI workflow test (requires AWS)
python tests/cli_test/cli_workflow_test.py
```

### Expected Results

- ✅ **Basic tests should pass** in under 10 seconds total
- ✅ **100% compliance** for all constraint validation
- ✅ **No AWS credentials required** for basic tests
- ✅ **LLM test requires AWS** but shows full pipeline capability

## 📋 Test Suite Overview

| Test                | Purpose                              | Runtime     | AWS Required |
| ------------------- | ------------------------------------ | ----------- | ------------ |
| **Basic Test**      | Customer transaction validation      | ~2 seconds  | No           |
| **Swap Test**       | Complex FX trading constraints       | ~3 seconds  | No           |
| **LLM Swap Test**   | Full LLM integration with real AI    | ~30 seconds | Yes          |
| **CLI Workflow**    | Complete CLI pipeline validation     | ~5 minutes  | Yes          |

## 🏦 Test 1: Basic Banking Test

### What It Tests

- Customer transaction processing
- Basic constraint enforcement
- Account type validation
- Unique ID management

### How to Run

```bash
# Option 1: Run simple test (recommended)
python tests/basic_test/simple_test.py

# Option 2: Run via CLI
python -m src.sdv_pipeline.cli dry-run tests/basic_test/customer_transactions.csv \
  --rules tests/basic_test/business_rules.txt
```

### Test Data

- **Dataset**: `customer_transactions.csv` (629 records, 200 customers)
- **Rules**: `business_rules.txt` (8 banking requirements)
- **Focus**: Customer ID uniqueness, account balance validation

### Expected Output

```
Simple Basic Pipeline Test
========================================
1. Loading data...
   ✓ 629 records
2. Creating constraints...
   ✓ 2 constraints
3. Compiling constraints...
   ✓ 1 post-processing actions
4. Post-processing...
   ✓ Processed 629 records
5. Evaluating...
   ✓ Compliance: 100.0%
✅ TEST PASSED
```

## 💱 Test 2: FX Swap Trading Test

### What It Tests

- Complex financial instrument constraints
- Group relationship enforcement
- Multi-stage post-processing
- Advanced business rule compliance

### How to Run

```bash
# Option 1: Run simple test (recommended)
python tests/swap_trade_test/simple_swap_test.py

# Option 2: Run via CLI
python -m src.sdv_pipeline.cli dry-run tests/swap_trade_test/fx_swap_trades.csv \
  --rules tests/swap_trade_test/business_rules.txt
```

### Test Data

- **Dataset**: `fx_swap_trades.csv` (1,025 trades, 525 swaps)
- **Rules**: `business_rules.txt` (14 FX trading requirements)
- **Focus**: Swap structure (exactly 2 trades per swap), value consistency

### Expected Output

```
Simple Swap Trade Pipeline Test
==================================================
1. Loading FX swap data...
   ✓ 1025 trades
   ✓ 525 unique swaps
2. Creating FX constraints...
   ✓ 4 key constraints
3. Compiling constraints...
   ✓ 3 post-processing actions
4. Post-processing (fixing swap structure)...
   ✓ Processed 1050 trades
   ✓ Total repairs: 38
5. Analyzing swap structure...
   ✓ Complete swaps (2 trades): 525
   ✓ Incomplete swaps: 0
6. Evaluating constraints...
   ✓ Compliance: 100.0%
✅ SWAP TEST PASSED
```

## 🤖 Test 3: LLM-Integrated Swap Test

### What It Tests
- **Full LLM pipeline** from business rules to constraints
- **AWS Bedrock integration** with Claude AI models
- **Business rule translation** into executable constraints
- **End-to-end validation** of complete system

### How to Run
```bash
# Option 1: Run LLM test directly (recommended)
python tests/swap_trade_test/llm_swap_test.py

# Option 2: Run via CLI with LLM
python -m src.sdv_pipeline.cli run tests/swap_trade_test/fx_swap_trades.csv \
  --rules tests/swap_trade_test/business_rules.txt \
  --output artifacts/llm_test/
```

### Prerequisites
- ✅ **AWS credentials configured**
- ✅ **Internet connection**
- ✅ **Bedrock access** in your AWS account
- ✅ **Claude model permissions**

### Test Data
- **Dataset**: `fx_swap_trades.csv` (1,025 trades, 525 swaps)
- **Rules**: `business_rules.txt` (14 FX trading requirements)
- **Focus**: Natural language → AI constraints → enforcement

### Expected Output
```
LLM-Integrated FX Swap Pipeline Test
===================================================
1. Loading FX swap data...
   ✓ 1025 trades loaded
   ✓ 525 unique swaps
   ✓ Columns: ['trade_id', 'swap_id', 'notional_amount', ...]

2. Profiling data structure...
   ✓ Data profile generated
   ✓ 8 columns profiled

3. Loading business rules...
   ✓ Business rules loaded (2847 characters)
   ✓ Rules preview:
      - FX SWAP TRADING BUSINESS RULES:
      - 1. SWAP STRUCTURE: Each swap must consist of exactly 2 trades
      - 2. TRADE UNIQUENESS: All trade IDs must be globally unique

4. Initializing LLM interface...
   ✓ LLM interface initialized
   ✓ Using Claude 3.5 Sonnet

5. Generating constraints with LLM...
   ✓ LLM generated 4 constraints
   ✓ Constraint types generated:
      - UNIQUE: HARD
      - GROUP_CARDINALITY: HARD
      - GROUP_SAME_VALUES: HARD
      - SCALAR_RANGE: HARD

6. Compiling LLM-generated constraints...
   ✓ 1 SDV constraints
   ✓ 0 programmable constraints
   ✓ 3 post-processing actions

7. Applying constraint enforcement...
   ✓ Processed 1050 trades
   ✓ Total repairs: 38

8. Validating FX swap structure...
   ✓ Total swaps analyzed: 525
   ✓ Complete swaps (2 trades): 525
   ✓ Incomplete swaps: 0

9. Evaluating constraint satisfaction...
   ✓ Overall compliance: 100.0%

10. Final Assessment
=========================
   🤖 LLM Generation: ✅ (4 constraints)
   ⚙️  Compilation: ✅ (3 actions)
   🏗️  Swap Structure: ✅ (525/525 complete)
   📊 Compliance: ✅ (100.0%)

🎉 LLM SWAP TEST PASSED!
   ✅ Full LLM pipeline working correctly
   ✅ Business rules → constraints → enforcement
   ✅ All FX swap requirements satisfied
```

### Troubleshooting LLM Test

**AWS Authentication Issues**:
```bash
# Check AWS credentials
aws sts get-caller-identity

# Verify Bedrock access
aws bedrock list-foundation-models --region us-east-1
```

**Model Access Issues**:
```bash
# Test specific Claude model
aws bedrock get-foundation-model \
  --model-identifier anthropic.claude-3-5-sonnet-20241022-v2:0 \
  --region us-east-1
```

**Common LLM Test Errors**:
| Error | Cause | Solution |
|-------|-------|----------|
| `NoCredentialsError` | No AWS credentials | Run `aws configure` |
| `AccessDenied` | No Bedrock permissions | Check IAM policy |
| `ModelNotFound` | Model not available | Use different region or model |
| `ThrottlingException` | Rate limits | Wait and retry |

## 🖥️ Test 4: Complete CLI Workflow Test

### What It Tests
- **Complete CLI pipeline** from installation check to reporting
- **All 5 CLI commands** with strict validation
- **Real-world workflow** using FX swap data with LLM
- **Production readiness** of the entire CLI interface

### How to Run
```bash
# Run complete CLI workflow test
python tests/cli_test/cli_workflow_test.py
```

### Prerequisites
- ✅ **AWS credentials configured**
- ✅ **Internet connection**
- ✅ **~5 minutes for complete workflow**
- ✅ **Disk space** for test artifacts

### Test Workflow (5 Stages)

#### Stage 1: Installation Check
```bash
python -m src.sdv_pipeline.cli check
```
- ✅ Registry v1.5.0 loaded
- ✅ All 40 constraints available
- ✅ AWS credentials verified

#### Stage 2: Data Profiling
```bash
python -m src.sdv_pipeline.cli profile fx_swap_trades.csv --output profile.json
```
- ✅ Profile generation successful
- ✅ 1,025 rows, 11 columns detected
- ✅ Valid JSON output structure

#### Stage 3: Constraint Validation (Dry Run)
```bash
python -m src.sdv_pipeline.cli dry-run fx_swap_trades.csv --rules business_rules.txt
```
- ✅ 14 business rules parsed
- ✅ Constraints compiled successfully
- ✅ No LLM calls (fast validation)

#### Stage 4: Full Synthesis Pipeline
```bash
python -m src.sdv_pipeline.cli run fx_swap_trades.csv --rules business_rules.txt --size 500
```
- ✅ LLM constraint generation
- ✅ 500 synthetic records created
- ✅ Perfect swap structure maintained
- ✅ All constraints satisfied

#### Stage 5: Report Generation
```bash
python -m src.sdv_pipeline.cli report run_*/
```
- ✅ Comprehensive analysis report
- ✅ Constraint satisfaction metrics
- ✅ Data quality assessment

### Expected Output
```
🚀 Starting Comprehensive CLI Workflow Test
⚠️  This test requires AWS credentials and ~3-5 minutes
📁 Test artifacts will be saved to: tests/cli_test/artifacts

============================================================
TEST 1: Installation Check
============================================================

🔧 Checking installation
   Command: python -m src.sdv_pipeline.cli check
   Status: ✅ SUCCESS
   Output: Checking SDV pipeline installation...

📊 Validation Results:
   Command success: ✅
   Registry version: ✅
   Constraints loaded: ✅
   Success message: ✅

============================================================
TEST 2: Data Profiling
============================================================

🔧 Generating data profile
   Command: python -m src.sdv_pipeline.cli profile fx_swap_trades.csv --output profile.json
   Status: ✅ SUCCESS

📋 Validating profile JSON
   ✅ Valid JSON loaded
   ✅ All required keys present: ['n_rows', 'columns']
   ✅ Columns data: 11 columns
   ✅ Row count: 1025 rows

============================================================
TEST 3: Constraint Validation (Dry Run)
============================================================

🔧 Running constraint validation
   Command: python -m src.sdv_pipeline.cli dry-run fx_swap_trades.csv --rules business_rules.txt
   Status: ✅ SUCCESS

📊 Validation Results:
   Command success: ✅
   Constraint output: ✅

============================================================
TEST 4: Full Synthesis Pipeline (LLM)
============================================================

🔧 Running full synthesis pipeline
   Command: python -m src.sdv_pipeline.cli run fx_swap_trades.csv --rules business_rules.txt --size 500
   Status: ✅ SUCCESS

📊 Command Results:
   Command success: ✅
   Run directory created: ✅

📁 Validating run directory: run_20241105_154022
   ✅ Found: metadata.json
   ✅ Found: synthetic_data.csv
   ✅ Found: constraint_report.json
   ✅ Found: processing_stats.json

📊 Validating synthetic data CSV
   ✅ CSV loaded: 525 rows, 11 columns
   ✅ Row count sufficient: 525 >= 100
   ✅ All expected columns present
   ✅ Data quality: 0.0% null values
   ✅ Swap structure: 262/262 complete swaps

   Run directory validation: ✅

============================================================
TEST 5: Report Generation
============================================================

🔧 Generating analysis report
   Command: python -m src.sdv_pipeline.cli report run_20241105_154022
   Status: ✅ SUCCESS

📊 Validation Results:
   Command success: ✅
   Report content: ✅

============================================================
FINAL ASSESSMENT
============================================================
   1. Installation Check: ✅ PASS
   2. Data Profiling: ✅ PASS
   3. Dry Run: ✅ PASS
   4. Full Synthesis: ✅ PASS
   5. Report Generation: ✅ PASS

📊 Overall Results:
   Success Rate: 100% (5/5 tests)
   Total Runtime: 287.3 seconds
   Artifacts Generated: 12 files

🎉 CLI WORKFLOW TEST PASSED!
   ✅ All CLI commands working correctly
   ✅ Full LLM integration successful
   ✅ Strict validation criteria met
   ✅ Production-ready CLI validated
```

### Test Artifacts Generated
```
tests/cli_test/artifacts/
├── profile.json                  # Data profile
├── run_20241105_154022/          # Synthesis results
│   ├── metadata.json             # Run metadata
│   ├── synthetic_data.csv        # 500 synthetic records
│   ├── constraint_report.json    # Compliance results
│   └── processing_stats.json     # Performance metrics
└── [Additional CLI outputs]
```

### Strict Validation Criteria
- ✅ **Zero tolerance** for command failures
- ✅ **Exact row/column counts** must match
- ✅ **JSON schema validation** for all outputs
- ✅ **Swap structure integrity** (2 trades per swap)
- ✅ **File existence checks** for all expected outputs
- ✅ **Content validation** for generated data

## 🔧 Installation Check

### Verify Setup

```bash
# Check all dependencies and configuration
python -m src.sdv_pipeline.cli check
```

### Expected Output

```
Checking SDV pipeline installation...
✓ Registry version: 1.5.0
✓ Constraints loaded: 40
✓ AWS credentials configured  # (Optional - only if configured)
✓ SDV version: 1.28.0
Installation check passed!
```

## 🐛 Troubleshooting

### Test Failures

**Import Errors**:

```bash
# Fix: Ensure you're in project root directory
cd /path/to/synthetic_data_gen
python tests/basic_test/simple_test.py
```

**Path Issues**:

```bash
# Fix: Check current directory
pwd  # Should show synthetic_data_gen directory
ls   # Should show src/, tests/, registry/, etc.
```

**Module Not Found**:

```bash
# Fix: Install dependencies
pip install -r requirements.txt

# Verify SDV installation
python -c "import sdv; print(f'SDV version: {sdv.__version__}')"
```

### Common Issues

| Error                                          | Cause                | Solution                          |
| ---------------------------------------------- | -------------------- | --------------------------------- |
| `ModuleNotFoundError: sdv`                     | Missing dependencies | `pip install -r requirements.txt` |
| `FileNotFoundError: customer_transactions.csv` | Wrong directory      | Run from project root             |
| `ImportError: sdv_pipeline`                    | Path issue           | Ensure `src/` directory exists    |

## 📊 Test Details

### Basic Test Metrics

- **Input**: 629 transaction records
- **Constraints**: 2 compiled constraints
- **Repairs**: 0 (clean data)
- **Performance**: ~2 seconds
- **Compliance**: 100%

### Swap Test Metrics

- **Input**: 1,025 trade records
- **Constraints**: 4 compiled constraints
- **Repairs**: 38 (structural fixes)
- **Performance**: ~3 seconds
- **Compliance**: 100%

### Constraint Types Tested

- `UNIQUE` - ID uniqueness validation
- `GROUP_CARDINALITY` - Fixed group sizes
- `GROUP_SAME_VALUES` - Value consistency within groups
- `SIGN_CONSTRAINT` - Non-negative amounts

## 🎯 Success Criteria

### All Tests Should Show

✅ **No import errors**
✅ **No file path errors**
✅ **100% constraint compliance**
✅ **Execution time < 10 seconds**
✅ **Clear success/failure messages**

### If Tests Fail

1. **Check installation**: `python -m src.sdv_pipeline.cli check`
2. **Verify directory**: `pwd` should show project root
3. **Check dependencies**: `pip install -r requirements.txt`
4. **Run individual tests** to isolate issues

## 🚀 Next Steps

After successful testing:

1. **Try CLI commands** with your own data
2. **Review constraint documentation** in `SUPPORTED_CONSTRAINTS.md`
3. **Explore advanced features** in project documentation
4. **Configure AWS** for LLM integration (optional)

The test suite validates that all core pipeline functionality works correctly without requiring external dependencies or credentials.
