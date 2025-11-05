# SDV Pipeline - Synthetic Data Generation

A synthetic data generation pipeline with 40 constraint types and LLM integration for banking and financial data.

## 🚀 Quick Start

### 1. Installation

```bash
# Clone the repository
git clone <repository-url>
cd synthetic_data_gen

# Install dependencies
pip install -r requirements.txt

# Verify installation
python -m src.sdv_pipeline.cli check
```

### 2. AWS Configuration (Optional - for LLM features)

```bash
# Set your AWS credentials
aws configure
# Enter: Access Key ID, Secret Access Key, Region

# Or use environment variables
export AWS_PROFILE=your-profile-name
export AWS_REGION=us-east-1
```

**Supported Regions:** `us-east-1`, `us-west-2`, `eu-west-1`, `ap-southeast-1`

### 3. CLI Usage

#### Basic Data Analysis

```bash
# Check installation
python -m src.sdv_pipeline.cli check

# Analyze your data
python -m src.sdv_pipeline.cli profile your_data.csv
```

#### Test Pipeline (No AWS Required)

```bash
# Test with sample data
python -m src.sdv_pipeline.cli dry-run tests/basic_test/customer_transactions.csv \
  --rules tests/basic_test/business_rules.txt
```

#### Full Pipeline with LLM (Requires AWS)

```bash
# Generate synthetic data
python -m src.sdv_pipeline.cli run your_data.csv \
  --rules business_rules.txt \
  --output artifacts/ \
  --size 1000
```

#### Configuration Options

```bash
# Change AWS region
python -m src.sdv_pipeline.cli run your_data.csv --region us-west-2

# Change Claude model (cost/speed trade-offs)
python -m src.sdv_pipeline.cli run your_data.csv \
  --model anthropic.claude-3-5-haiku-20241022-v1:0  # Faster, cheaper

python -m src.sdv_pipeline.cli run your_data.csv \
  --model anthropic.claude-3-5-sonnet-20241022-v2:0  # More capable, slower
```

### 4. File Setup

#### Your Data File (CSV format)

```csv
customer_id,branch_id,account_balance,account_type,quarterly_fees
CUST-001,NYC-001,15750.50,checking,127.50
CUST-002,LA-001,8923.75,savings,98.25
```

#### Business Rules File (Plain text)

```
BANKING REQUIREMENTS:
1. Each branch must have exactly 15 customers
2. Account balances must be non-negative
3. Account types: 40% checking, 30% savings, 20% credit, 10% investment
4. Customer IDs must be unique
```

### 5. Quick Test

```bash
# Run built-in test to verify everything works
python tests/basic_test/simple_test.py
```

## 📋 Available Commands

| Command   | Purpose                 | AWS Required |
| --------- | ----------------------- | ------------ |
| `check`   | Verify installation     | No           |
| `profile` | Analyze data structure  | No           |
| `dry-run` | Validate constraints    | No           |
| `run`     | Generate synthetic data | Yes          |
| `report`  | Analyze results         | No           |

## 🔧 Common Configurations

```bash
# Help for any command
python -m src.sdv_pipeline.cli --help
python -m src.sdv_pipeline.cli run --help

# Save outputs to specific directory
python -m src.sdv_pipeline.cli run data.csv --output my_results/

# Process larger datasets
python -m src.sdv_pipeline.cli run data.csv --size 5000
```

## 📚 Documentation

- **[Supported Constraints](SUPPORTED_CONSTRAINTS.md)** - Complete list of 40 constraint types
- **[Advanced Usage](docs/ADVANCED.md)** - Python API, custom constraints, architecture
- **[Examples](examples/)** - Sample data and business rules

## 🐛 Troubleshooting

**Installation Issues:**

```bash
python -m src.sdv_pipeline.cli check  # Shows missing dependencies
```

**AWS Issues:**

```bash
aws sts get-caller-identity  # Verify credentials
aws configure list          # Check configuration
```

**Data Issues:**

- CSV must have headers
- No spaces in column names (use underscores)
- Check file paths are correct
