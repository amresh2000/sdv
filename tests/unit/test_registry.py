"""Unit tests for constraint registry functionality."""

import json
import pytest
from pathlib import Path
from jsonschema import ValidationError

from sdv_pipeline.utils.registry import ConstraintRegistry
from sdv_pipeline.models.constraints import ConstraintSpec, Constraint


class TestConstraintRegistry:
    """Test constraint registry loading and validation."""

    def test_registry_loads_successfully(self):
        """Test that the registry loads without errors."""
        registry = ConstraintRegistry()
        version = registry.get_version()
        assert version is not None
        assert isinstance(version, str)

    def test_registry_contains_required_constraints(self):
        """Test that registry contains all expected constraints."""
        registry = ConstraintRegistry()
        constraints = registry.get_all_constraints()

        # Check minimum number of constraints
        assert len(constraints) >= 32, f"Expected at least 32 constraints, got {len(constraints)}"

        # Check for specific constraint types
        required_constraints = [
            "VALUE_NOT_IN_SET",
            "REGEX_MATCH",
            "LENGTH_PATTERN",
            "CHECKSUM_LUHN",
            "NOT_NULL",
            "INEQUALITY",
            "RANGE_BETWEEN_COLS",
            "CO_OCCURRENCE",
            "UNIQUE_COMBINATIONS",
            "GROUP_CARDINALITY",
            "FIXED_INCREMENTS",
            "DUPLICATE_POLICY"
        ]

        constraint_names = [c["name"] for c in constraints]
        for required in required_constraints:
            assert required in constraint_names, f"Missing required constraint: {required}"

    def test_constraint_parameter_schemas(self):
        """Test that all constraints have valid parameter schemas."""
        registry = ConstraintRegistry()
        constraints = registry.get_all_constraints()

        for constraint in constraints:
            # Check required fields
            assert "name" in constraint
            assert "param_schema" in constraint
            assert "implementation" in constraint
            assert "stage" in constraint

            # Check parameter schema is valid JSON Schema
            param_schema = constraint["param_schema"]
            assert isinstance(param_schema, dict)
            assert "type" in param_schema

            # Check implementation type
            implementation = constraint["implementation"]
            assert implementation in ["sdv_builtin", "programmable", "postprocessor", "alias"]

            # Check stage is valid
            stage = constraint["stage"]
            assert isinstance(stage, int)
            assert 1 <= stage <= 10

    def test_get_constraint_by_name(self):
        """Test getting specific constraints by name."""
        registry = ConstraintRegistry()

        # Test getting a known constraint
        inequality = registry.get_constraint("INEQUALITY")
        assert inequality is not None
        assert inequality["name"] == "INEQUALITY"
        assert "param_schema" in inequality

        # Test getting non-existent constraint
        nonexistent = registry.get_constraint("NONEXISTENT_CONSTRAINT")
        assert nonexistent is None

    def test_constraint_spec_validation(self):
        """Test constraint spec model validation."""
        # Valid constraint spec
        valid_spec_data = {
            "constraints": [
                {
                    "name": "INEQUALITY",
                    "params": {
                        "low_column": "start_date",
                        "high_column": "end_date",
                        "strict": False
                    },
                    "severity": "HARD"
                }
            ]
        }

        # Should not raise exception
        constraint_spec = ConstraintSpec(**valid_spec_data)
        assert len(constraint_spec.constraints) == 1
        assert constraint_spec.constraints[0].name == "INEQUALITY"

    def test_constraint_spec_validation_fails_on_invalid_data(self):
        """Test constraint spec validation fails on invalid data."""
        # Invalid constraint spec - missing required params
        invalid_spec_data = {
            "constraints": [
                {
                    "name": "INEQUALITY",
                    "params": {},  # Missing required parameters
                    "severity": "HARD"
                }
            ]
        }

        # Should create the spec but validation should fail at registry level
        constraint_spec = ConstraintSpec(**invalid_spec_data)
        registry = ConstraintRegistry()

        # Validate constraint against registry schema
        constraint = constraint_spec.constraints[0]
        registry_entry = registry.get_constraint(constraint.name)

        with pytest.raises(ValidationError):
            from jsonschema import validate
            validate(constraint.params, registry_entry["param_schema"])

    def test_registry_stage_ordering(self):
        """Test that constraints are properly organized by stages."""
        registry = ConstraintRegistry()
        constraints = registry.get_all_constraints()

        # Group by stages
        stages = {}
        for constraint in constraints:
            stage = constraint["stage"]
            if stage not in stages:
                stages[stage] = []
            stages[stage].append(constraint["name"])

        # Check that we have constraints in different stages
        assert len(stages) >= 5, "Should have constraints in multiple stages"

        # Check specific stage constraints
        stage_1_constraints = stages.get(1, [])
        stage_6_constraints = stages.get(6, [])

        # Stage 1 should contain row sanitation constraints
        sanitation_constraints = ["VALUE_NOT_IN_SET", "REGEX_MATCH", "NOT_NULL"]
        for constraint in sanitation_constraints:
            if constraint in [c["name"] for c in constraints]:
                constraint_obj = registry.get_constraint(constraint)
                assert constraint_obj["stage"] == 1, f"{constraint} should be in stage 1"

    def test_alias_constraints(self):
        """Test that alias constraints properly reference targets."""
        registry = ConstraintRegistry()
        constraints = registry.get_all_constraints()

        # Find alias constraints
        aliases = [c for c in constraints if c["implementation"] == "alias"]

        for alias in aliases:
            assert "class_or_fn" in alias, f"Alias {alias['name']} missing target reference"
            target = alias["class_or_fn"]

            # Target should exist in registry
            target_constraint = registry.get_constraint(target)
            assert target_constraint is not None, f"Alias target {target} not found in registry"

    def test_programmable_constraints_have_classes(self):
        """Test that programmable constraints reference valid classes."""
        registry = ConstraintRegistry()
        constraints = registry.get_all_constraints()

        # Find programmable constraints
        programmable = [c for c in constraints if c["implementation"] == "programmable"]

        for constraint in programmable:
            assert "class_or_fn" in constraint, f"Programmable constraint {constraint['name']} missing class reference"
            class_path = constraint["class_or_fn"]
            assert isinstance(class_path, str), "Class path should be string"
            assert "." in class_path, "Class path should be importable module.class format"

    def test_postprocessor_constraints_have_functions(self):
        """Test that postprocessor constraints reference valid functions."""
        registry = ConstraintRegistry()
        constraints = registry.get_all_constraints()

        # Find postprocessor constraints
        postprocessors = [c for c in constraints if c["implementation"] == "postprocessor"]

        for constraint in postprocessors:
            assert "class_or_fn" in constraint, f"Postprocessor constraint {constraint['name']} missing function reference"
            function_path = constraint["class_or_fn"]
            assert isinstance(function_path, str), "Function path should be string"
            assert "." in function_path, "Function path should be importable module.function format"

    def test_registry_json_schema_compliance(self):
        """Test that the registry file complies with its JSON schema."""
        registry_path = Path(__file__).parent.parent.parent / "registry" / "constraints.v1.2.0.json"
        schema_path = Path(__file__).parent.parent.parent / "registry" / "constraint_schema.json"

        assert registry_path.exists(), "Registry file not found"

        if schema_path.exists():
            # Load and validate against schema
            with open(registry_path, 'r') as f:
                registry_data = json.load(f)

            with open(schema_path, 'r') as f:
                schema = json.load(f)

            from jsonschema import validate
            validate(registry_data, schema)


class TestConstraintModels:
    """Test constraint model classes."""

    def test_constraint_creation(self):
        """Test creating constraint objects."""
        constraint = Constraint(
            name="INEQUALITY",
            params={"low_column": "start", "high_column": "end"},
            severity="HARD"
        )

        assert constraint.name == "INEQUALITY"
        assert constraint.params["low_column"] == "start"
        assert constraint.severity == "HARD"
        assert constraint.confidence is None

    def test_constraint_with_when_predicates(self):
        """Test constraint with conditional predicates."""
        constraint = Constraint(
            name="VALUE_NOT_IN_SET",
            params={"column": "status", "values": ["invalid"]},
            when=[{"column": "type", "operator": "=", "value": "active"}],
            severity="SOFT"
        )

        assert len(constraint.when) == 1
        assert constraint.when[0]["column"] == "type"
        assert constraint.when[0]["operator"] == "="
        assert constraint.when[0]["value"] == "active"

    def test_constraint_spec_creation(self):
        """Test creating constraint specification."""
        constraints = [
            Constraint(
                name="NOT_NULL",
                params={"column": "id"},
                severity="HARD"
            ),
            Constraint(
                name="INEQUALITY",
                params={"low_column": "start", "high_column": "end"},
                severity="HARD"
            )
        ]

        spec = ConstraintSpec(constraints=constraints)
        assert len(spec.constraints) == 2
        assert spec.constraints[0].name == "NOT_NULL"
        assert spec.constraints[1].name == "INEQUALITY"