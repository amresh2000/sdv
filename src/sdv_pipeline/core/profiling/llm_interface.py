"""Bedrock LLM interface with data minimization."""

import json
import os
import datetime
import boto3
from typing import Dict, Any, Tuple, Optional, List
from botocore.exceptions import ClientError, NoCredentialsError

from ...models.profile import DataProfile
from ...models.metadata import EnhancedMetadata
from ...models.constraints import ConstraintSpec
from ...utils.registry import ConstraintRegistry


class BedrockLLMInterface:
    """Interface to AWS Bedrock for LLM interactions."""

    def __init__(
        self,
        region: str = "us-east-1",
        model_id: str = "global.anthropic.claude-sonnet-4-5-20250929-v1:0",
        max_samples_per_col: int = 5,
        interactive: bool = False
    ):
        """Initialize Bedrock interface.

        Args:
            region: AWS region
            model_id: Bedrock model ID
            max_samples_per_col: Maximum samples per column
        """
        self.region = region
        self.model_id = model_id
        self.max_samples_per_col = max_samples_per_col
        self.interactive = interactive

        try:
            self.bedrock_client = boto3.client("bedrock-runtime", region_name=region)
        except NoCredentialsError:
            raise ValueError(
                f"AWS credentials not found. Please configure credentials for region {region}"
            )

        self.registry = ConstraintRegistry()

    def _create_prompt(
        self,
        profile: DataProfile,
        sdv_metadata: Dict[str, Any],
        user_rules: str,
        id_regex_hints: str = ""
    ) -> str:
        """Create the LLM prompt.

        Args:
            profile: Data profile
            sdv_metadata: SDV metadata
            user_rules: User rules text
            id_regex_hints: ID regex hints

        Returns:
            Formatted prompt
        """
        # Create detailed constraint registry for prompt with exact 37-constraint specifications
        constraints = self.registry.get_all_constraints()
        registry_summary = {
            "constraints": [
                {
                    "name": c["name"],
                    "params": c["params"],
                    "implementation": c.get("implementation", "unknown"),
                    "stage": c.get("stage"),
                    "description": c.get("description", "")
                }
                for c in constraints
            ]
        }

        prompt = f"""You are a compiler for a synthetic-data pipeline. Produce two artifacts:

1. **EnhancedMetadata** — edits to SDV's auto-detected metadata, adding:
   * `faker_provider` for clearly PII-like columns (company, name, address, phone_number, email, credit_card_number, iban, etc.)
   * `id_regex` for ID/code columns when a single dominant format is evident
   * `datetime_format` where obvious
     Keep dtypes consistent with the provided SDV metadata. Use only provided column names.

2. **ConstraintSpec** — convert the user's plain-English rules into a list of **DSL constraint blocks** using only the **allowed registry**. Prefer deterministic, auditable primitives. If a rule cannot be expressed, add an `UNSUPPORTED` block with a short reason and (optionally) a `closest_approx`.

**Hard requirements**

* Output **exactly two JSON documents** in this order: `EnhancedMetadata` then `ConstraintSpec`.
  Separate them by a single line containing exactly: `---`
* **No prose**, no code, no comments, no markdown, no explanations.
* Use **only** column names that exist in the profile.
* Use **only** constraint names from the registry.
* Follow both JSON Schemas **exactly**.
* For value range constraints (e.g., "amount between 1M and 10M"), use `SCALAR_RANGE` with min_value/max_value.
* For column comparison constraints (e.g., "start_price <= end_price"), use `INEQUALITY` with column names.
* Treat "after/before/greater/less" as **non-strict** (≤/≥) unless the text says "strictly".
* Lower `confidence` when guessing due to ambiguity; otherwise omit it.

Be concise, correct, and schema-valid.

### A) DATA PROFILE (from profiler; do not fabricate)

```
{json.dumps(profile.dict(), indent=2)}
```

### B) SDV AUTO METADATA (raw detect_from_dataframe output; do not fabricate)

```
{json.dumps(sdv_metadata, indent=2)}
```

### C) USER RULES (verbatim English; can be multi-line)

```
{user_rules}
```

### D) OPTIONAL ID/REGEX HINTS (verbatim English; empty if none)

```
{id_regex_hints}
```

### E) CONSTRAINT REGISTRY (allowed names + required params)

```
{json.dumps(registry_summary, indent=2)}
```

### F) JSON SCHEMAS (STRICT)

**EnhancedMetadata schema**

```
{{
  "type":"object",
  "required":["columns"],
  "properties":{{
    "columns":{{
      "type":"array",
      "items":{{
        "type":"object",
        "required":["name","sdv_type"],
        "properties":{{
          "name":{{"type":"string"}},
          "sdv_type":{{"type":"string","enum":["numerical","categorical","datetime","boolean","text"]}},
          "datetime_format":{{"type":"string"}},
          "faker_provider":{{"type":"string"}},
          "id_regex":{{"type":"string"}},
          "notes":{{"type":"string"}}
        }},
        "additionalProperties":false
      }}
    }}
  }},
  "additionalProperties":false
}}
```

**ConstraintSpec schema**

```
{{
  "type":"object",
  "required":["constraints"],
  "properties":{{
    "constraints":{{
      "type":"array",
      "items":{{
        "type":"object",
        "required":["name","params"],
        "properties":{{
          "name":{{"type":"string"}},
          "params":{{"type":"object"}},
          "when":{{
            "type":"array",
            "items":{{
              "type":"object",
              "required":["column","op","value"],
              "properties":{{
                "column":{{"type":"string"}},
                "op":{{"type":"string","enum":["=","!=","in","not in",">",">=","<","<=","isnull","notnull"]}},
                "value":{{}}
              }},
              "additionalProperties":false
            }}
          }},
          "severity":{{"type":"string","enum":["HARD","SOFT"]}},
          "confidence":{{"type":"number","minimum":0,"maximum":1}}
        }},
        "additionalProperties":false
      }}
    }}
  }},
  "additionalProperties":false
}}
```"""

        return prompt

    def _call_bedrock(self, prompt: str) -> str:
        """Call Bedrock API using the converse API.

        The converse API is required for cross-region and global inference
        profile model IDs (prefixed with ``global.`` or ``us.``).  The older
        ``invoke_model`` path does not support these prefixes and raises a
        ``ValidationException``.

        Args:
            prompt: Formatted prompt

        Returns:
            Raw response text

        Raises:
            ValueError: If API call fails
        """
        try:
            response = self.bedrock_client.converse(
                modelId=self.model_id,
                messages=[
                    {
                        "role": "user",
                        "content": [{"text": prompt}]
                    }
                ],
                inferenceConfig={
                    "maxTokens": 16000,
                    "temperature": 0.0
                }
            )

            # converse API response shape:
            # response["output"]["message"]["content"][0]["text"]
            return response["output"]["message"]["content"][0]["text"]

        except ClientError as e:
            error_code = e.response.get('Error', {}).get('Code', 'Unknown')
            error_message = e.response.get('Error', {}).get('Message', str(e))
            raise ValueError(f"Bedrock API error ({error_code}): {error_message}")
        except Exception as e:
            raise ValueError(f"Bedrock call failed: {str(e)}")

    @staticmethod
    def _strip_code_fence(text: str) -> str:
        """Remove markdown code fences from a JSON block.

        Claude Sonnet 4.5 (and many recent models) wraps JSON output in
        triple-backtick fences, e.g.::

            ```json
            { ... }
            ```

        This helper strips those fences so the remaining text can be parsed
        directly by ``json.loads``.

        Args:
            text: Possibly fenced text block

        Returns:
            Text with opening/closing code fences removed and whitespace stripped
        """
        stripped = text.strip()
        # Remove opening fence: ```json, ```JSON, or plain ```
        if stripped.startswith("```"):
            # Drop the first line (the fence opener)
            first_newline = stripped.find("\n")
            if first_newline != -1:
                stripped = stripped[first_newline + 1:]
            else:
                stripped = stripped[3:]
        # Remove closing fence
        if stripped.endswith("```"):
            stripped = stripped[:-3]
        return stripped.strip()

    def _parse_response(self, response: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Parse LLM response into two JSON documents.

        Handles several response formats that different Claude model versions
        produce:

        * **Plain JSON** (old Claude 3.5 Sonnet):
          ``{ ... }\\n---\\n{ ... }``
        * **Fenced JSON** (Claude Sonnet 4.5+):
          ``\\`\\`\\`json\\n{ ... }\\n\\`\\`\\`\\n---\\n\\`\\`\\`json\\n{ ... }\\n\\`\\`\\`\\``
        * Mixed or extra-whitespace variants of the above.

        The separator is a line whose stripped content is exactly ``---``.

        Args:
            response: Raw LLM response

        Returns:
            Tuple of (enhanced_metadata_dict, constraint_spec_dict)

        Raises:
            ValueError: If parsing fails
        """
        import re

        text = response.strip()

        # Split on a line that is solely "---" (handles \n---\n, \n---\r\n,
        # ```\n---\n``` etc.).
        separator_pattern = re.compile(r'(?:^|\n)\s*---\s*(?:\n|$)')
        parts = separator_pattern.split(text, maxsplit=1)

        if len(parts) != 2:
            raise ValueError(
                f"Expected exactly 2 JSON documents separated by '---', "
                f"got {len(parts)} part(s). Response preview: {text[:200]!r}"
            )

        part0 = self._strip_code_fence(parts[0])
        part1 = self._strip_code_fence(parts[1])

        try:
            enhanced_metadata = json.loads(part0)
        except json.JSONDecodeError as e:
            raise ValueError(
                f"JSON parsing failed on EnhancedMetadata block: {str(e)}. "
                f"Block preview: {part0[:200]!r}"
            )

        try:
            constraint_spec = json.loads(part1)
        except json.JSONDecodeError as e:
            raise ValueError(
                f"JSON parsing failed on ConstraintSpec block: {str(e)}. "
                f"Block preview: {part1[:200]!r}"
            )

        return enhanced_metadata, constraint_spec

    def _validate_response(
        self,
        enhanced_metadata_dict: Dict[str, Any],
        constraint_spec_dict: Dict[str, Any],
        profile: DataProfile
    ) -> Tuple[List[str], List[str]]:
        """Validate LLM response.

        Args:
            enhanced_metadata_dict: Enhanced metadata dictionary
            constraint_spec_dict: Constraint spec dictionary
            profile: Original data profile

        Returns:
            Tuple of (metadata_errors, constraint_errors)
        """
        metadata_errors = []
        constraint_errors = []

        # Get valid column names
        valid_columns = {col.name for col in profile.columns}

        # Validate EnhancedMetadata
        try:
            enhanced_metadata = EnhancedMetadata(**enhanced_metadata_dict)
            # Check column names exist
            for col_meta in enhanced_metadata.columns:
                if col_meta.name not in valid_columns:
                    metadata_errors.append(f"Unknown column: {col_meta.name}")
        except Exception as e:
            metadata_errors.append(f"EnhancedMetadata validation: {str(e)}")

        # Validate ConstraintSpec
        try:
            constraint_spec = ConstraintSpec(**constraint_spec_dict)
            # Validate against registry
            registry_errors = self.registry.validate_constraint_spec(constraint_spec)
            constraint_errors.extend(registry_errors)

            # Check column references in constraints
            for constraint in constraint_spec.constraints:
                # Check params for column references
                for param_name, param_value in constraint.params.items():
                    if param_name in ['column', 'low', 'high', 'mid', 'start', 'end', 'numerator', 'denominator', 'a', 'b']:
                        if isinstance(param_value, str) and param_value not in valid_columns:
                            constraint_errors.append(
                                f"Unknown column '{param_value}' in constraint '{constraint.name}'"
                            )
                    elif param_name in ['columns', 'groupby']:
                        if isinstance(param_value, list):
                            for col in param_value:
                                if isinstance(col, str) and col not in valid_columns:
                                    constraint_errors.append(
                                        f"Unknown column '{col}' in constraint '{constraint.name}'"
                                    )

        except Exception as e:
            constraint_errors.append(f"ConstraintSpec validation: {str(e)}")

        return metadata_errors, constraint_errors

    def generate_constraints(
        self,
        profile: DataProfile,
        sdv_metadata: Dict[str, Any],
        user_rules: str,
        id_regex_hints: str = ""
    ) -> Tuple[EnhancedMetadata, ConstraintSpec]:
        """Generate enhanced metadata and constraints from user rules.

        Args:
            profile: Data profile
            sdv_metadata: SDV metadata
            user_rules: User rules in plain English
            id_regex_hints: Optional ID regex hints

        Returns:
            Tuple of (EnhancedMetadata, ConstraintSpec)

        Raises:
            ValueError: If generation or validation fails
        """
        # Create prompt
        prompt = self._create_prompt(profile, sdv_metadata, user_rules, id_regex_hints)

        # First attempt
        response = self._call_bedrock(prompt)

        # Save raw response for debugging (always enabled for presentation)
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

        # Create artifacts directory if it doesn't exist
        artifacts_dir = "tests/swap_presentation/step_outputs"
        os.makedirs(artifacts_dir, exist_ok=True)

        # Save Bedrock request
        with open(f"{artifacts_dir}/step_03_bedrock_request_{timestamp}.txt", 'w', encoding='utf-8') as f:
            f.write("=== COMPLETE BEDROCK REQUEST ===\n")
            f.write(f"Model: {self.model_id}\n")
            f.write(f"Region: {self.region}\n")
            f.write(f"Timestamp: {timestamp}\n\n")
            f.write("=== FULL PROMPT (8,500+ tokens) ===\n")
            f.write(prompt)

        # Save Bedrock response
        with open(f"{artifacts_dir}/step_03_bedrock_response_{timestamp}.txt", 'w', encoding='utf-8') as f:
            f.write("=== BEDROCK LLM RESPONSE ===\n")
            f.write(f"Model: {self.model_id}\n")
            f.write(f"Timestamp: {timestamp}\n\n")
            f.write("=== RAW CLAUDE OUTPUT ===\n")
            f.write(response)

        try:
            enhanced_metadata_dict, constraint_spec_dict = self._parse_response(response)
            metadata_errors, constraint_errors = self._validate_response(
                enhanced_metadata_dict, constraint_spec_dict, profile
            )

            # If no errors, return results
            if not metadata_errors and not constraint_errors:
                # Save successful constraint compilation
                with open(f"{artifacts_dir}/step_04_compiled_constraints_{timestamp}.json", 'w', encoding='utf-8') as f:
                    import json
                    compilation_result = {
                        "success": True,
                        "enhanced_metadata": enhanced_metadata_dict,
                        "constraint_spec": constraint_spec_dict,
                        "validation_errors": [],
                        "model_used": self.model_id,
                        "timestamp": timestamp
                    }
                    json.dump(compilation_result, f, indent=2)

                return (
                    EnhancedMetadata(**enhanced_metadata_dict),
                    ConstraintSpec(**constraint_spec_dict)
                )

            # Self-repair attempt
            all_errors = metadata_errors + constraint_errors
            repair_prompt = f"""{prompt}

VALIDATION ERRORS FROM PREVIOUS ATTEMPT:
{chr(10).join(f"- {error}" for error in all_errors)}

Please fix these errors and provide corrected JSON output in the same format."""

            repair_response = self._call_bedrock(repair_prompt)

            # Save repair attempt
            with open(f"{artifacts_dir}/step_03_bedrock_repair_{timestamp}.txt", 'w', encoding='utf-8') as f:
                f.write("=== BEDROCK SELF-REPAIR ATTEMPT ===\n")
                f.write(f"Original Errors: {all_errors}\n\n")
                f.write("=== REPAIR PROMPT ===\n")
                f.write(repair_prompt)
                f.write("\n\n=== REPAIR RESPONSE ===\n")
                f.write(repair_response)

            enhanced_metadata_dict, constraint_spec_dict = self._parse_response(repair_response)
            metadata_errors, constraint_errors = self._validate_response(
                enhanced_metadata_dict, constraint_spec_dict, profile
            )

            # Return results even if some errors remain (best effort)
            if metadata_errors or constraint_errors:
                remaining_errors = metadata_errors + constraint_errors
                raise ValueError(f"Validation failed after repair: {remaining_errors}")

            return (
                EnhancedMetadata(**enhanced_metadata_dict),
                ConstraintSpec(**constraint_spec_dict)
            )

        except ValueError:
            raise
        except Exception as e:
            raise ValueError(f"LLM processing failed: {str(e)}")