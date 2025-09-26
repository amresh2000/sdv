# Instructions.md — Golden Source for AI Coders

**Project:** Pack-Free SDV Constraint Pipeline (CLI-first), bank/UAT ready
**Primary model:** Claude 3.5 via AWS Bedrock (`us-east-1`)
**Goal:** From a single tabular dataset + plain-English rules → produce synthetic data that (1) preserves distributions, (2) satisfies business rules with bank-grade guarantees, (3) passes privacy checks, and (4) is reproducible and auditable.

---

## 0) Scope & Non-Goals

**In scope**

* Single-table synthetic generation using SDV.
* English → **internal DSL (“Constraint Spec”)** mapping with LLM.
* Enhanced SDV metadata with Faker providers & ID regex hints.
* Deterministic post-processing to achieve **HARD** constraint satisfaction (target ≥ **99.5% CSR**).
* CLI MVP (Streamlit later uses same core).

**Out of scope (MVP)**

* Multi-table/relational synthesis (future).
* MILP/ILP global optimizations, portfolio VaR targets, path-dependent simulators.
* Enterprise SDV bundles (we implement equivalents in our utility pack).

---

## 1) Architecture (High Level)

**Modules**

1. **I/O & CLI Orchestrator**

   * Loads dataset (CSV/Parquet), writes artifacts to `--output-dir/run_<timestamp>/`.
2. **Profiler**

   * Builds **Data Profile**: names, inferred dtypes, null %, uniques, min/max, top-K, 3–5 samples/col; light semantic tags (email/phone/iban/etc).
3. **LLM Interface (Bedrock)**

   * Sends Profile + Raw SDV Metadata + User Rules + Registry + Schemas.
   * Receives **EnhancedMetadata** + **ConstraintSpec** (strict JSON).
   * Region default **`us-east-1`**; model ID Claude 3.5 Sonnet.
4. **Validator & Feasibility**

   * JSON Schema validation (strict).
   * Column/dtype checks.
   * Feasibility on **real data** (pre-fit compliance %).
   * Conflict detection (contradictions).
5. **Compiler**

   * Maps DSL entries to **SDV built-ins** + **Utility-Pack constraints/post-processors**.
   * Orders enforcement deterministically.
6. **Synthesizer**

   * Builds SDV metadata; trains model; samples rows.
7. **Post-Processing Engine**

   * Applies deterministic repairs to meet HARD rules; logs adjustments.
8. **Evaluator & Gates**

   * **CSR per rule**, drift (KS/JSD), correlation drift (optional).
   * Privacy: duplicate suppression, NN distance, PII scan.
   * Gate logic for PASS/FAIL.
9. **Reporting**

   * Writes `synthetic.csv`, `EnhancedMetadata.json`, `constraints.json`, `profile.json`, `run_report.json`, optional `run_report.md`.

**Determinism**

* Always set/run with a **seed** (recorded in report).
* Fixed **enforcement order** (see §6).
* Minimal-change principle in repairs.

---

## 2) Core Data Contracts (Golden Truth)

> **Do not deviate.** All tooling must read/write these exact structures.

### 2.1 Data Profile (input to LLM, stored as `profile.json`)

* `n_rows`: int
* `columns`: array of objects with:

  * `name` (string; exact from source)
  * `dtype` (one of: `numeric|categorical|datetime|boolean|text|unknown`)
  * `unique` (int), `null_pct` (float)
  * Optional: `min`/`max` (numeric/datetime), `top_values` (dict), `examples` (array)
  * Optional `semantic` (e.g., email, phone, iban, cc_number)

### 2.2 EnhancedMetadata (LLM output, stored as `EnhancedMetadata.json`)

* `columns`: array of:

  * `name` (string; exact)
  * `sdv_type` (`numerical|categorical|datetime|boolean|text`)
  * Optional: `datetime_format` (e.g., `%Y-%m-%d`)
  * Optional: `faker_provider` (e.g., `company`, `name`, `address`, `phone_number`, `email`, `credit_card_number`, `iban`)
  * Optional: `id_regex` (string; human-readable regex covering ≥90% samples)
  * Optional: `notes` (short rationale)

**Policy**

* Use Faker **only** to **redact/replace** PII-like columns **before training** while preserving observable structure (length, prefix, digit/alpha ratio) where feasible.

### 2.3 ConstraintSpec (LLM output, stored as `constraints.json`)

* `constraints`: array of:

  * `name` (string; **must** be in Registry)
  * `params` (object; exact keys per Registry name)
  * Optional `when`: array of predicates:

    * `{column, op ∈ ["=","!=","in","not in",">",">=","<","<=","isnull","notnull"], value}`
  * Optional `severity`: `HARD|SOFT` (default HARD)
  * Optional `confidence`: float [0,1]

**Notes**

* Unsupported rules must be emitted as `{name:"UNSUPPORTED", params:{reason, closest_approx?}}`.

---

## 3) LLM Usage Policy (Claude 3.5 via Bedrock)

* **Region default:** `us-east-1`.
* **Model ID:** `anthropic.claude-3-5-sonnet-20240620-v1:0` (or updated bank-approved equivalent).
* **The LLM must only produce:**

  1. `EnhancedMetadata` JSON
  2. `ConstraintSpec` JSON
     separated by a single line `---` **or** as two tool calls (if tool-calling is used).

**Never** allow the LLM to:

* Generate/modify Python code.
* Invent constraint names or parameters not in the Registry.
* Reference columns not present in `profile.json`.

**Validation Loop**

1. Validate JSON against schemas.
2. If invalid → one self-repair turn (send validator errors).
3. If still invalid → tiny, deterministic clarifications in CLI (column choice/operator), then re-ask the LLM or patch locally.

---

## 4) Decision Rubric (Simple vs Complex Lane)

* **Simple lane (metadata-only)** if:

  * No group-level constraints in `ConstraintSpec`, **and**
  * Row-level rules only (range/ineq/not-null/value-in-set/regex), **and**
  * Feasibility on real data ≥ **85–90%** for each HARD rule.
* **Complex lane** otherwise (apply full constraint plan).

Record the lane in the run report.

---

## 5) Compiler Rules (DSL → Enforcement)

**Mapping priorities**

* Prefer **SDV built-ins** where available:

  * `INEQUALITY`, `ScalarRange (RANGE_CONST)`, `Unique`, `UniqueCombinations`, `FixedCombinations`, `FixedIncrements`, `OneHotEncoding` (if available).
* For everything else, use **Utility-Pack**:

  * Transform-space modeling where beneficial (e.g., OneHot → label; Inequality → base+delta; FixedCombinations → composite key).
  * Deterministic **post-processors** for group/structural rules and quotas.

**Column-bounded ranges**

* Express “X between Y and Z” as **two `INEQUALITY`** rules.

**Strictness**

* `strict: true` implies a minimal ε nudge policy after sampling.

**When-scoped rules**

* Apply post-processors only to rows where all `when` predicates hold.

---

## 6) Enforcement Order (Deterministic)

1. **Row sanitation:**

   * `VALUE_NOT_IN_SET`, `REGEX_MATCH`, `LENGTH_PATTERN`, `CHECKSUM_LUHN`, `NOT_NULL`, `SIGN_CONSTRAINT`, `PRECISION_STEP`.
2. **Temporal order & gaps:**

   * `INEQUALITY`, `CHAINED_INEQUALITY`, `RANGE_BETWEEN_COLS`, `TIME_GAP_RANGE`.
3. **Conditional row rules:**

   * `CO_OCCURRENCE`, `CATEGORY_MAP`, `MIXED_SCALES`.
4. **Binary/OHE structure:**

   * `AT_MOST_ONE_TRUE`, `AT_LEAST_ONE_TRUE`, `ONE_HOT_ENCODING`.
5. **Membership/combos/nulls:**

   * `FIXED_COMBINATIONS`, `FIXED_NULL_COMBINATIONS`, `FOREIGN_KEY_IN_SET`.
6. **Group structure & arithmetic:**

   * `COMPOSITE_KEY/UNIQUE_COMBINATIONS`, `GROUP_DISTINCT`, `GROUP_CARDINALITY`, `GROUP_EXISTS_IN_SET`, `GROUP_PAIRWISE_OPPOSITE`, `GROUP_ALL_DIFFERENT`, `GROUP_SUM_EQUALS`, `GROUP_QUOTA`.
7. **Quantization:**

   * `FIXED_INCREMENTS`.
8. **Hierarchy:**

   * `SELF_REFERENTIAL_HIERARCHY`, `HIERARCHY_DEPTH_CAP`.
9. **Global:**

   * `GLOBAL_PROPORTION_HARD`, `COVERAGE_REQUIRED`.
10. **Duplicates/final polish:**

* `DUPLICATE_POLICY`.

Log counts of changes per stage.

---

## 7) Evaluation & Gates

**Constraint Satisfaction Rate (CSR)**

* Compute CSR per constraint.
* Gate: **HARD** rules must achieve **≥ 99.5%** CSR (configurable).
* If failure: report offenders, suggested remedial action (widen tolerance, adjust `when`, switch to SOFT), and return **FAIL** unless user opts to re-run with changes.

**Drift**

* **Numeric:** KS statistic per column.
* **Categorical:** Jensen–Shannon divergence per column.
* Highlight top offenders; include correlation drift (optional).

**Privacy**

* Exact duplicates vs. real: **0 allowed**.
* Nearest-neighbour distance: enforce minimum threshold (config).
* PII scan post-generation (emails, phone, cc): must match fakerized patterns, not original data.

**Run verdict**

* PASS only if: all HARD CSR gates pass, privacy passes, drift within bank thresholds.

---

## 8) Artifact Contract (per run)

Write to `--output-dir/run_<YYYYmmdd_HHMMSS>/`:

* `synthetic.csv`
* `profile.json` (the Data Profile)
* `EnhancedMetadata.json` (LLM output)
* `constraints.json` (ConstraintSpec)
* `run_report.json` (see below)
* Optional: `run_report.md` (human summary)

**run_report.json (required fields)**

* `version` (semver of pipeline/registry)
* `seed`
* `lane` (`simple|complex`)
* `input_summary` (row count, column list, hash/signature)
* `constraints_applied` (full ConstraintSpec with compiler notes; built-in vs custom)
* `feasibility_real` (per constraint)
* `csr_synthetic` (per constraint + pass/fail)
* `drift` (per column)
* `privacy` (duplicates, NN distance stats, PII flags)
* `repairs_log` (counts/deltas per constraint or stage)
* `warnings` and `notes`

---

## 9) Error Handling & UX Rules (CLI)

* **Invalid LLM JSON** → one automatic self-repair attempt (send validator errors); then minimal interactive disambiguation (column/operator); abort with clear message if still invalid.
* **Unknown column** in LLM output → reject and list valid names.
* **Feasibility red** (<60% real compliance) on HARD rule → prompt to (a) add `when`, (b) relax tolerance, (c) switch to SOFT, or (d) abort.
* **Contradictory constraints** (e.g., group count 2 and 3 on same key) → force user to pick one or scope.
* **CSR failure on HARD** → offer immediate re-run with recommended adjustments; otherwise FAIL.

---

## 10) Registry & Versioning

* Maintain a **Constraint Registry** (names, param schemas, enforcement mode, order position, feasibility metric).
* Version the registry (`registry_version`) and include it in `run_report.json`.
* Any change to names/params/order → bump **minor**; breaking changes → bump **major**.

---

## 11) Testing & Acceptance

**Unit tests (per constraint)**

* Positive/negative examples; feasibility computation; post-repair produces valid rows; CSR ≥ target on synthetic toy sets.

**Integration tests**

* End-to-end on small datasets covering:

  * Dates order, OHE, fixed increments, fixed combinations.
  * Group cardinality + exists-in-set + sum-equals.
  * Mixed scales per category.
  * Hierarchy (no self-loops, root allowed).
  * Global proportions.

**Acceptance criteria**

* Repeated runs with same seed produce identical artifacts.
* All HARD constraints pass CSR gate (≥99.5%).
* Privacy checks pass; no exact duplicates; NN min distance above threshold.
* Drift metrics within configured bands.

---

## 12) Security & Privacy

* **Do not** send raw datasets off-box beyond Bedrock prompt content limits; include only the **Profile** and **small samples** per column.
* Fakerize PII before training; never write real PII to artifacts.
* Strip prompt/response logs of any literal real values beyond samples already disclosed in Profile.

---

## 13) Configuration Knobs (must support)

* `--input` file path; `--output-dir`
* `--rows` (`match|N`)
* `--seed`
* `--csr-threshold` (default 0.995)
* `--nn-min-distance`
* `--bedrock-region` (default `us-east-1`)
* `--bedrock-model-id` (default Claude 3.5 Sonnet)
* `--interactive` (enable tiny clarifications)
* `--dry-run` (parse + feasibility only)

---

## 14) Developer Do/Don’t

**Do**

* Enforce schema validation relentlessly.
* Keep enforcement order deterministic.
* Log every repair class with counts.
* Favor transform-space strategies when they improve acceptance.
* Keep code paths auditable (no dynamic code from LLM).

**Don’t**

* Add new constraint names without updating the Registry + version.
* Allow LLM to emit free-form code or unknown parameters.
* Mutate user data silently; always log repairs.

---

## 15) Hand-offs to Next Prompts

* **Next prompt (you will ask):** *Exact LLM Prompt*
  → We’ll supply the precise Bedrock prompt/tool-calling template that forces output of `EnhancedMetadata` and `ConstraintSpec`.

* **Following prompt:** *Whole list of constraints & specs*
  → We’ll deliver the **complete Registry**: every constraint name, param schema, cues, enforcement mode, and feasibility/CSR metric references.

---

**This document is the single source of truth.**
If any ambiguity arises during code generation, **fall back to this file**: schemas, order, gates, and contracts override all else.
