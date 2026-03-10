# Supported Constraints — 37 Types

Complete reference for all constraints available in the SDV Pipeline, with parameters and examples.

---

## SDV Built-in (6)

These are enforced natively by the SDV framework during synthesis.

| # | Name | Purpose |
|---|------|---------|
| 1 | `INEQUALITY` | `low ≤ high` between two columns |
| 2 | `RANGE_CONST` | `min ≤ column ≤ max` with scalar constants |
| 3 | `UNIQUE` | Globally unique column values |
| 4 | `UNIQUE_COMBINATIONS` | Unique combinations across multiple columns |
| 5 | `COMPOSITE_KEY` | Alias for `UNIQUE_COMBINATIONS` |
| 6 | `FIXED_COMBINATIONS` | Only allow value combinations seen in training data |

---

## Post-Processor (25)

Enforced after synthesis via a 10-stage repair loop.

### Value Validation
| # | Name | Key Params |
|---|------|-----------|
| 7 | `SIGN_CONSTRAINT` | `column`, `sign` (nonneg / nonpos / pos) |
| 8 | `VALUE_IN_SET` | `column`, `value_set` |
| 9 | `VALUE_NOT_IN_SET` | `target_column`, `forbidden_values` |
| 10 | `REGEX_MATCH` | `column`, `pattern` |
| 11 | `LENGTH_PATTERN` | `target_column`, `expected_length`, `prefix`, `suffix` |
| 12 | `SCALAR_RANGE` | `column`, `min_value`, `max_value` |
| 13 | `PRECISION_STEP` | `column`, `decimals`, `step` |
| 14 | `FIXED_INCREMENTS` | `column`, `increment` |

### Column Relationships
| # | Name | Key Params |
|---|------|-----------|
| 15 | `DIFFERENCE_BOUND` | `first_column`, `second_column`, `min_difference`, `max_difference` |
| 16 | `TIME_GAP_RANGE` | `date_column`, `groupby_columns`, `min_gap_days`, `max_gap_days` |
| 17 | `SUM_EQUALS` | `sum_columns`, `target_column`, `tolerance` |
| 18 | `CHAINED_INEQUALITY` | `columns` (ordered list), `strict` |

### Group-Based
| # | Name | Key Params |
|---|------|-----------|
| 19 | `GROUP_CARDINALITY` | `groupby_columns`, `cardinality`, `id_column` |
| 20 | `GROUP_DISTINCT` | `groupby_columns`, `target_column` |
| 21 | `GROUP_EXISTS_IN_SET` | `groupby_columns`, `target_column`, `allowed_values` |
| 22 | `GROUP_ALL_DIFFERENT` | `groupby_columns`, `target_columns` |
| 23 | `GROUP_SAME_VALUES` | `groupby_columns`, `target_columns` |
| 24 | `MONOTONIC_WITHIN_GROUP` | `groupby_columns`, `target_column`, `order` |
| 25 | `GROUP_QUOTA` | `groupby_columns`, `target_column`, `category_quotas` |
| 26 | `GROUP_SUM_EQUALS` | `groupby_columns`, `sum_columns`, `target_column`, `tolerance` |
| 27 | `LAG_RELATION_WITHIN_GROUP` | `groupby_columns`, `target_column`, `lag`, `operation` |

### Binary Logic
| # | Name | Key Params |
|---|------|-----------|
| 28 | `ONE_HOT_ENCODING` | `columns`, `exactly_one` |
| 29 | `AT_LEAST_ONE_TRUE` | `binary_columns` |
| 30 | `AT_MOST_ONE_TRUE` | `binary_columns` |

### Business Logic
| # | Name | Key Params |
|---|------|-----------|
| 31 | `CATEGORY_MAP` | `driver_column`, `dependent_column`, `category_map` |
| 32 | `CO_OCCURRENCE` | `condition_column`, `condition_value`, `target_column`, `target_value` |

### Global / Dataset-Level
| # | Name | Key Params |
|---|------|-----------|
| 33 | `GLOBAL_PROPORTION_HARD` | `column`, `proportions`, `tolerance` |
| 34 | `COVERAGE_REQUIRED` | `column`, `required_values`, `min_coverage` |
| 35 | `FIXED_NULL_COMBINATIONS` | `columns`, `null_patterns` |
| 36 | `DUPLICATE_POLICY` | `columns`, `policy`, `max_duplicates` |

---

## Aliases (1)

| # | Name | Equivalent To |
|---|------|--------------|
| 37 | `RANGE_BETWEEN_COLS` | Two `INEQUALITY` constraints (`low ≤ mid ≤ high`) |

---

## Conditional (`when`) Clause

Any constraint can be made conditional by adding a `when` array:

```json
{
  "name": "SCALAR_RANGE",
  "params": { "column": "credit_score", "min_value": 700, "max_value": 850 },
  "when": [{ "column": "account_type", "op": "=", "value": "Premium" }]
}
```

Supported operators: `=`, `!=`, `in`, `not in`, `>`, `>=`, `<`, `<=`, `isnull`, `notnull`

---

## Enforcement Stages

| Stage | What runs |
|-------|----------|
| 1 | `SIGN_CONSTRAINT`, `VALUE_IN_SET`, `VALUE_NOT_IN_SET`, `REGEX_MATCH`, `LENGTH_PATTERN`, `SCALAR_RANGE` |
| 2 | `INEQUALITY`, `RANGE_CONST`, `DIFFERENCE_BOUND`, `CHAINED_INEQUALITY` |
| 3 | `CATEGORY_MAP`, `CO_OCCURRENCE`, `LAG_RELATION_WITHIN_GROUP` |
| 4 | `ONE_HOT_ENCODING`, `AT_LEAST_ONE_TRUE`, `AT_MOST_ONE_TRUE` |
| 5 | `FIXED_COMBINATIONS`, `FIXED_NULL_COMBINATIONS` |
| 6 | `UNIQUE`, `UNIQUE_COMBINATIONS`, `GROUP_CARDINALITY`, `GROUP_DISTINCT`, `GROUP_ALL_DIFFERENT`, `GROUP_SAME_VALUES`, `MONOTONIC_WITHIN_GROUP`, `GROUP_QUOTA`, `SUM_EQUALS`, `GROUP_SUM_EQUALS` |
| 7 | `PRECISION_STEP`, `FIXED_INCREMENTS`, `TIME_GAP_RANGE` |
| 9 | `GLOBAL_PROPORTION_HARD`, `COVERAGE_REQUIRED` |
| 10 | `DUPLICATE_POLICY` |
