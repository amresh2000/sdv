"""Constraint registry loader with validation."""

import json
import os
from pathlib import Path
from typing import Dict, List, Any
from jsonschema import validate, ValidationError

from ..models.constraints import ConstraintSpec


class ConstraintRegistry:
    """Constraint registry loader and validator."""

    def __init__(self, registry_path: str = None, schema_path: str = None):
        """Initialize registry loader.

        Args:
            registry_path: Path to constraints JSON file
            schema_path: Path to schema JSON file
        """
        if registry_path is None:
            # Default to bundled registry
            base_dir = Path(__file__).parent.parent.parent.parent
            registry_path = base_dir / "registry" / "constraints.v1.4.0.json"

        if schema_path is None:
            # Default to bundled schema
            base_dir = Path(__file__).parent.parent.parent.parent
            schema_path = base_dir / "registry" / "constraint_schema.json"

        self.registry_path = Path(registry_path)
        self.schema_path = Path(schema_path)
        self._registry_data: Dict[str, Any] = None
        self._schema_data: Dict[str, Any] = None

    def _load_schema(self) -> Dict[str, Any]:
        """Load and cache schema."""
        if self._schema_data is None:
            if not self.schema_path.exists():
                raise FileNotFoundError(f"Schema file not found: {self.schema_path}")

            with open(self.schema_path, 'r') as f:
                self._schema_data = json.load(f)

        return self._schema_data

    def _load_registry(self) -> Dict[str, Any]:
        """Load and validate registry."""
        if self._registry_data is None:
            if not self.registry_path.exists():
                raise FileNotFoundError(f"Registry file not found: {self.registry_path}")

            with open(self.registry_path, 'r') as f:
                self._registry_data = json.load(f)

            # Validate against schema
            schema = self._load_schema()
            try:
                validate(self._registry_data, schema)
            except ValidationError as e:
                raise ValueError(f"Registry validation failed: {e.message}")

            # Convert mode to implementation for backward compatibility
            self._convert_mode_to_implementation()

        return self._registry_data

    def _convert_mode_to_implementation(self):
        """Convert mode field to implementation field for backward compatibility."""
        mode_to_implementation = {
            "SDV": "sdv_builtin",
            "CUSTOM": "postprocessor",
            "ALIAS": "alias",
            "DIAGNOSTIC": "diagnostic"
        }

        for constraint in self._registry_data["constraints"]:
            if "mode" in constraint and "implementation" not in constraint:
                constraint["implementation"] = mode_to_implementation.get(
                    constraint["mode"], "postprocessor"
                )

    def get_version(self) -> str:
        """Get registry version."""
        registry = self._load_registry()
        return registry["registry_version"]

    def get_all_constraints(self) -> List[Dict[str, Any]]:
        """Get all constraint definitions."""
        registry = self._load_registry()
        return registry["constraints"]

    def get_constraint(self, name: str) -> Dict[str, Any]:
        """Get specific constraint definition.

        Args:
            name: Constraint name

        Returns:
            Constraint definition

        Raises:
            ValueError: If constraint not found
        """
        constraints = self.get_all_constraints()
        for constraint in constraints:
            if constraint["name"] == name:
                return constraint

        raise ValueError(f"Constraint not found: {name}")

    def validate_constraint_spec(self, spec: ConstraintSpec) -> List[str]:
        """Validate a constraint specification against registry.

        Args:
            spec: Constraint specification to validate

        Returns:
            List of validation errors (empty if valid)
        """
        errors = []

        for constraint in spec.constraints:
            try:
                constraint_def = self.get_constraint(constraint.name)
            except ValueError:
                errors.append(f"Unknown constraint: {constraint.name}")
                continue

            # Validate required parameters
            required_params = []
            for param_name, param_def in constraint_def["params"].items():
                if "default" not in param_def:
                    required_params.append(param_name)

            for required_param in required_params:
                if required_param not in constraint.params:
                    errors.append(
                        f"Missing required parameter '{required_param}' "
                        f"for constraint '{constraint.name}'"
                    )

        return errors

    def get_constraints_by_stage(self) -> Dict[int, List[Dict[str, Any]]]:
        """Get constraints grouped by enforcement stage.

        Returns:
            Dictionary mapping stage number to list of constraints
        """
        constraints = self.get_all_constraints()
        stages = {}

        for constraint in constraints:
            stage = constraint.get("stage")
            if stage is not None:
                if stage not in stages:
                    stages[stage] = []
                stages[stage].append(constraint)

        return stages

    def get_constraints_by_implementation(self) -> Dict[str, List[Dict[str, Any]]]:
        """Get constraints grouped by implementation type.

        Returns:
            Dictionary mapping implementation type to list of constraints
        """
        constraints = self.get_all_constraints()
        implementations = {}

        for constraint in constraints:
            impl_type = constraint.get("implementation", "unknown")
            if impl_type not in implementations:
                implementations[impl_type] = []
            implementations[impl_type].append(constraint)

        return implementations