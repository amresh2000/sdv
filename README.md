# SDV Pipeline - Synthetic Data Generation with Constraint Enforcement

A comprehensive synthetic data generation pipeline with 25+ constraint types, LLM integration, and robust post-processing enforcement for banking and financial data.

## 🚀 **Features**

- **25+ Constraint Types** - Comprehensive constraint library for data integrity
- **LLM Integration** - Natural language business rules → automated constraints
- **10-Stage Processing** - Deterministic constraint enforcement pipeline
- **Banking Domain** - Specialized for financial data patterns and regulations
- **Parameter Translation** - Automatic mapping between LLM output and implementation
- **Comprehensive Testing** - Real-world violation scenarios and validation

## 📋 **Quick Start**

### **Installation**

```bash
# Clone the repository
git clone <repository-url>
cd synthetic_data_gen

# Install dependencies
pip install -r requirements.txt

# Configure AWS credentials for LLM (optional)
aws configure
```

### **Basic Usage**

```python
from src.sdv_pipeline.core.llm_interface import BedrockLLMInterface
from src.sdv_pipeline.core.compiler import ConstraintCompiler
from src.sdv_pipeline.core.post_processor import PostProcessor

# 1. Initialize components
llm = BedrockLLMInterface(interactive=True)
compiler = ConstraintCompiler()
post_processor = PostProcessor(seed=42)

# 2. Load your data
import pandas as pd
df = pd.read_csv('your_data.csv')

# 3. Define business rules
business_rules = """
Banking Requirements:
1. Each branch must have exactly 15 customers
2. Account IDs must be unique
3. Account types: 40% checking, 30% savings, 20% credit, 10% investment
4. All regions (North, South, East, West) must be represented
"""

# 4. Generate constraints with LLM
enhanced_metadata, constraint_spec = llm.generate_constraints(
    profile=profile,
    sdv_metadata=metadata,
    user_rules=business_rules
)

# 5. Compile constraints
sdv_constraints, programmable_constraints, post_processing_actions = compiler.compile_constraints(constraint_spec)

# 6. Apply constraint enforcement
processed_df, stats = post_processor.process(df, post_processing_actions)

print(f"Processed {len(df)} → {len(processed_df)} rows")
print(f"Total repairs: {stats.get('total_repairs', 0)}")
```

### **Running Tests**

```bash
# Create comprehensive test dataset
python create_comprehensive_test_dataset.py

# Run comprehensive pipeline test
python test_comprehensive_llm_pipeline.py

# Run simulated LLM test (no AWS required)
python test_simulated_llm_pipeline.py
```

## 🎯 **Constraint Types**

### **Currently Supported (42 constraints)**

#### **🔧 Basic Value Constraints**
- **`UNIQUE`** - Globally unique values
- **`RANGE_CONST`** - Min/max value bounds
- **`VALUE_IN_SET`** - Whitelist validation
- **`VALUE_NOT_IN_SET`** - Blacklist validation *(New in Phase 1)*
- **`SIGN_CONSTRAINT`** - Positive/negative/non-negative constraints
- **`PRECISION_STEP`** - Decimal precision control *(New in Phase 1)*

#### **📊 Column Relationship Constraints**
- **`INEQUALITY`** - Column A ≤ Column B relationships
- **`DIFFERENCE_BOUND`** - Control differences between columns *(New in Phase 1)*
- **`SUM_EQUALS`** - Target column equals sum of source columns *(New in Phase 3)*
- **`CHAINED_INEQUALITY`** - Multi-column ordered relationships *(New in Phase 3)*
- **`FIXED_INCREMENTS`** - Values in specific increments
- **`REGEX_MATCH`** - Pattern matching validation
- **`LENGTH_PATTERN`** - String format requirements *(New in Phase 1)*

#### **👥 Group-Based Constraints**
- **`GROUP_CARDINALITY`** - Fixed rows per group
- **`GROUP_DISTINCT`** - Unique values within groups
- **`GROUP_EXISTS_IN_SET`** - Group value validation
- **`GROUP_ALL_DIFFERENT`** - Diverse profiles within groups *(New in Phase 1)*
- **`GROUP_SAME_VALUES`** - Consistent values within groups
- **`GROUP_SUM_EQUALS`** - Group-wise sum relationships *(New in Phase 3)*
- **`LAG_RELATION_WITHIN_GROUP`** - Temporal patterns within groups *(New in Phase 3)*
- **`MONOTONIC_WITHIN_GROUP`** - Ordering within groups *(New in Phase 1)*
- **`GROUP_QUOTA`** - Category quotas per group *(New in Phase 1)*

#### **🔗 Binary/Logic Constraints**
- **`ONE_HOT_ENCODING`** - Mutually exclusive binary columns
- **`AT_LEAST_ONE_TRUE`** - Minimum service requirements *(New in Phase 1)*
- **`AT_MOST_ONE_TRUE`** - Maximum exclusive selections *(New in Phase 1)*
- **`CO_OCCURRENCE`** - Conditional logic (if A then B)

#### **🌐 Global Dataset Constraints**
- **`GLOBAL_PROPORTION_HARD`** - Exact distribution enforcement
- **`COVERAGE_REQUIRED`** - Required value coverage
- **`FIXED_NULL_COMBINATIONS`** - Null pattern consistency
- **`DUPLICATE_POLICY`** - Duplicate handling strategies

#### **⏰ Temporal Constraints**
- **`TIME_GAP_RANGE`** - Temporal business rules *(New in Phase 1)*

#### **🗺️ Business Logic Constraints**
- **`CATEGORY_MAP`** - Business mapping rules (e.g., branch → region)
- **`FIXED_COMBINATIONS`** - Only allow training data combinations
- **`UNIQUE_COMBINATIONS`** - Multi-column uniqueness

## 📖 **Detailed Examples**

### **Banking Constraint Examples**

#### **1. Branch Customer Management**
```python
# Each branch must have exactly 15 customers
{
  "name": "GROUP_CARDINALITY",
  "params": {
    "groupby_columns": ["branch_id"],
    "cardinality": 15,
    "id_column": "customer_id"
  }
}
```

#### **2. Geographic Consistency**
```python
# NYC branches must be in North region
{
  "name": "CATEGORY_MAP",
  "params": {
    "driver_column": "branch_id",
    "dependent_column": "region",
    "category_map": {
      "NYC-001": "North",
      "NYC-002": "North",
      "LA-001": "West"
    }
  }
}
```

#### **3. Portfolio Distribution**
```python
# Maintain exact account type proportions
{
  "name": "GLOBAL_PROPORTION_HARD",
  "params": {
    "column": "account_type",
    "proportions": {
      "checking": 0.4,
      "savings": 0.3,
      "credit": 0.2,
      "investment": 0.1
    },
    "tolerance": 0.01
  }
}
```

#### **4. Service Access Requirements**
```python
# Every customer needs at least one service channel
{
  "name": "AT_LEAST_ONE_TRUE",
  "params": {
    "binary_columns": ["has_online_banking", "has_mobile_app", "has_phone_support"]
  }
}
```

#### **5. Rate Management**
```python
# Applied rate within 1.5% of base rate
{
  "name": "DIFFERENCE_BOUND",
  "params": {
    "first_column": "applied_rate",
    "second_column": "base_rate",
    "min_difference": -0.015,
    "max_difference": 0.015
  }
}
```

#### **6. Account Lifecycle**
```python
# Accounts open for 30 days to 3 years
{
  "name": "TIME_GAP_RANGE",
  "params": {
    "start_date": "account_opened",
    "end_date": "account_closed",
    "min_gap_days": 30,
    "max_gap_days": 1095
  }
}
```

#### **7. Data Format Standards**
```python
# Account numbers must follow ACC-XXXXXX format
{
  "name": "LENGTH_PATTERN",
  "params": {
    "target_column": "account_number",
    "expected_length": 10,
    "prefix": "ACC-"
  }
}
```

#### **8. Risk Management**
```python
# Block sanctioned risk categories
{
  "name": "VALUE_NOT_IN_SET",
  "params": {
    "target_column": "risk_category",
    "forbidden_values": ["BLACKLISTED", "SANCTIONED"]
  }
}
```

### **Advanced Phase 3 Constraints**

#### **9. Financial Calculation Integrity**
```python
# Total balance equals sum of component balances
{
  "name": "SUM_EQUALS",
  "params": {
    "sum_columns": ["checking_balance", "savings_balance", "investment_balance"],
    "target_column": "total_balance",
    "tolerance": 1.0
  }
}
```

#### **10. Customer Fee Reconciliation**
```python
# Quarterly fees equal monthly fee totals per customer
{
  "name": "GROUP_SUM_EQUALS",
  "params": {
    "groupby_columns": ["customer_id"],
    "sum_columns": ["monthly_fee_jan", "monthly_fee_feb", "monthly_fee_mar"],
    "target_column": "quarterly_fees",
    "tolerance": 5.0
  }
}
```

#### **11. Balance Growth Tracking**
```python
# Balance history non-decreasing within customer accounts
{
  "name": "LAG_RELATION_WITHIN_GROUP",
  "params": {
    "groupby_columns": ["customer_id"],
    "target_column": "balance_history",
    "lag": 1,
    "operation": "ge"
  }
}
```

#### **12. Service Tier Rate Hierarchy**
```python
# Rate progression: bronze ≤ silver ≤ gold ≤ platinum
{
  "name": "CHAINED_INEQUALITY",
  "params": {
    "columns": ["bronze_rate", "silver_rate", "gold_rate", "platinum_rate"],
    "strict": false
  }
}
```

## 🏗️ **Architecture**

### **Pipeline Components**

1. **Data Profiler** - Analyzes data structure and patterns
2. **LLM Interface** - Converts business rules to constraints
3. **Constraint Compiler** - Translates parameters and routes enforcement
4. **Post-Processor** - 10-stage constraint enforcement engine
5. **Validation Framework** - Comprehensive testing and reporting

### **Constraint Processing Stages**

```
Stage 1: Basic Validation    → VALUE_IN_SET, SIGN_CONSTRAINT, RANGE_CONST
Stage 2: Column Relations    → INEQUALITY, DIFFERENCE_BOUND, TIME_GAP_RANGE
Stage 3: Business Logic     → CATEGORY_MAP, CO_OCCURRENCE
Stage 4: Binary Logic       → AT_LEAST_ONE_TRUE, AT_MOST_ONE_TRUE
Stage 5: Null Patterns      → FIXED_NULL_COMBINATIONS
Stage 6: Group Constraints  → GROUP_CARDINALITY, GROUP_DISTINCT, MONOTONIC_WITHIN_GROUP
Stage 7: Precision          → FIXED_INCREMENTS, PRECISION_STEP
Stage 8: Hierarchy          → (Reserved for future hierarchy constraints)
Stage 9: Global Distribution → GLOBAL_PROPORTION_HARD, COVERAGE_REQUIRED
Stage 10: Final Cleanup     → DUPLICATE_POLICY
```

### **Parameter Translation**

The system automatically translates between LLM naming conventions and implementation parameters:

```python
# LLM generates this:
{
  "name": "GROUP_CARDINALITY",
  "params": {
    "groupby": "branch_id",     # LLM uses singular
    "count": 15                 # LLM uses 'count'
  }
}

# Compiler translates to:
{
  "name": "GROUP_CARDINALITY",
  "params": {
    "groupby_columns": ["branch_id"],  # Implementation expects array
    "cardinality": 15,                 # Implementation uses 'cardinality'
    "id_column": "customer_id"         # Auto-inferred missing parameter
  }
}
```

## 🧪 **Testing**

### **Test Scenarios**

- **Simulated LLM Pipeline** - Test constraint logic without AWS calls
- **Comprehensive LLM Pipeline** - Full end-to-end with real LLM
- **Individual Constraint Testing** - Unit tests for each constraint type
- **Violation Analysis** - Systematic violation detection and repair

### **Sample Test Datasets**

```bash
# High-priority constraints (7 types)
tests/high_priority_constraints/banking_test_dataset_7_constraints.csv

# Comprehensive dataset (25+ constraint violations)
comprehensive_banking_test_dataset.csv
```

### **Running Specific Tests**

```python
# Test individual constraints
from src.sdv_pipeline.core.post_processor import PostProcessor

post_processor = PostProcessor(seed=42)
processed_df, stats = post_processor.process(df, [constraint_action])

# Validate results
print(f"Violations fixed: {stats.get('repaired', 0)}")
```

## 📊 **Performance & Monitoring**

### **Execution Statistics**

The pipeline provides detailed statistics:

```python
{
  "total_repairs": 301,
  "stages_processed": 8,
  "repair_breakdown": {
    "GROUP_CARDINALITY": 45,
    "PRECISION_STEP": 200,
    "AT_LEAST_ONE_TRUE": 14
  },
  "original_rows": 200,
  "processed_rows": 198
}
```

### **Constraint Success Rates**

- **Phase 1 Validation**: 100% success rate (372 violations → 0)
- **Phase 3 Validation**: 100% success rate (101 violations → 0)
- **LLM Integration**: 8/10 new constraints successfully generated
- **Parameter Translation**: Automatic mapping for all constraint types

## 🔧 **Configuration**

### **Environment Variables**

```bash
# AWS Configuration (optional - for LLM integration)
AWS_PROFILE=your-profile
AWS_REGION=us-east-1

# Pipeline Configuration
SDV_PIPELINE_SEED=42
SDV_PIPELINE_VALIDATION_LEVEL=strict
```

### **Pipeline Settings**

```python
# Post-processor configuration
post_processor = PostProcessor(
    seed=42,                    # Deterministic execution
    validation_level="strict",  # Error handling level
    max_iterations=3           # Constraint iteration limit
)

# LLM interface configuration
llm = BedrockLLMInterface(
    interactive=True,          # Allow manual intervention
    model="anthropic.claude-3-sonnet-20240229-v1:0"
)
```

## 📚 **Advanced Usage**

### **Custom Constraint Development**

To add new constraints:

1. **Define in Registry** (`registry/constraints.v1.3.0.json`)
2. **Add Parameter Translation** (`src/sdv_pipeline/core/compiler.py`)
3. **Implement Enforcement** (`src/sdv_pipeline/core/post_processor.py`)
4. **Add Routing** (post-processor constraint mapping)
5. **Test Implementation** (unit and integration tests)

### **Business Rule Integration**

```python
# Complex business rules example
business_rules = """
COMPREHENSIVE BANKING REQUIREMENTS:

1. CUSTOMER MANAGEMENT: Each branch maintains exactly 15 customers for operational efficiency
2. GEOGRAPHIC CONSISTENCY: Branch codes determine regions (NYC→North, LA→West, MIA→South)
3. PORTFOLIO BALANCE: 40% checking, 30% savings, 20% credit, 10% investment accounts
4. SERVICE ACCESS: Every customer must have at least one digital service enabled
5. RATE COMPLIANCE: Applied rates within 1.5% of base rates for fair lending
6. DATA PRECISION: All financial amounts rounded to 2 decimal places
7. TEMPORAL RULES: Accounts open minimum 30 days, maximum 3 years
8. FORMAT STANDARDS: Account numbers follow ACC-XXXXXX pattern
9. RISK MANAGEMENT: No blacklisted or sanctioned risk categories allowed
10. COMPLIANCE: Audit fields (compliance_flag, kyc_verified) null together
"""

# Pipeline automatically generates appropriate constraints
constraint_spec = llm.generate_constraints(profile, metadata, business_rules)
```

## 🐛 **Troubleshooting**

### **Common Issues**

**LLM Integration Errors**:
```bash
# Check AWS credentials
aws sts get-caller-identity

# Test with simulated LLM instead
python test_simulated_llm_pipeline.py
```

**Constraint Compilation Errors**:
```python
# Check parameter translation
compiler = ConstraintCompiler()
translated = compiler._translate_llm_parameters(constraint)
print(f"Translated params: {translated.params}")
```

**Data Processing Failures**:
```python
# Enable detailed logging
import logging
logging.basicConfig(level=logging.DEBUG)

# Check constraint enforcement
result_df, stats = post_processor.process(df, actions)
print(f"Processing stats: {stats}")
```

### **Performance Optimization**

- Use deterministic seeds for reproducible results
- Process constraints in appropriate stages
- Monitor memory usage for large datasets
- Batch similar constraint types together

## 🎯 **Roadmap**

### **Phase 3: Advanced Constraints**
- `SUM_EQUALS` - Column sum relationships
- `GROUP_SUM_EQUALS` - Group-wise sum validation
- `LAG_RELATION_WITHIN_GROUP` - Temporal relationships
- `CHAINED_INEQUALITY` - Multi-column ordering

### **Phase 4: Enterprise Features**
- Performance optimization for large datasets
- Advanced validation frameworks
- Enhanced error recovery
- Constraint optimization algorithms

## 🤝 **Contributing**

1. Fork the repository
2. Create feature branch (`git checkout -b feature/new-constraint`)
3. Implement with tests
4. Update documentation
5. Submit pull request

## 📄 **License**

This project is licensed under the MIT License - see the LICENSE file for details.

## 📞 **Support**

For issues and questions:
- Create GitHub issue for bugs/feature requests
- Review test files for usage examples
- Check troubleshooting section for common problems

---

**SDV Pipeline** - Comprehensive synthetic data generation with intelligent constraint enforcement.