"""Constraint compiler - map DSL to enforcement actions."""

from typing import Dict, List, Any, Tuple, Optional
from dataclasses import dataclass
import logging

from ..models.constraints import ConstraintSpec, Constraint
from ..utils.registry import ConstraintRegistry


@dataclass
class EnforcementAction:
    """Action to be taken during post-processing."""

    constraint_name: str
    stage: int
    mode: str  # SDV, CUSTOM, ALIAS
    action_type: str  # sdv_constraint, post_processor, alias_expansion
    params: Dict[str, Any]
    severity: str = "HARD"
    when_conditions: Optional[List[Dict[str, Any]]] = None


class ConstraintCompiler:
    """Compile constraint specifications into enforcement plan."""

    def __init__(self):
        """Initialize compiler."""
        self.registry = ConstraintRegistry()
        self.logger = logging.getLogger(__name__)

    def _expand_aliases(self, constraint: Constraint) -> List[Constraint]:
        """Expand alias constraints into their constituent parts.

        Args:
            constraint: Constraint to expand

        Returns:
            List of expanded constraints
        """
        constraint_def = self.registry.get_constraint(constraint.name)

        if constraint_def["mode"] != "ALIAS":
            return [constraint]

        expanded = []

        if constraint.name == "COMPOSITE_KEY":
            # Alias for UNIQUE_COMBINATIONS
            expanded.append(Constraint(
                name="UNIQUE_COMBINATIONS",
                params={"columns": constraint.params["columns"]},
                when=constraint.when,
                severity=constraint.severity,
                confidence=constraint.confidence
            ))

        elif constraint.name == "RANGE_BETWEEN_COLS":
            # Expand to two INEQUALITY constraints: low <= mid and mid <= high
            strict = constraint.params.get("strict", False)

            # low <= mid
            expanded.append(Constraint(
                name="INEQUALITY",
                params={
                    "low": constraint.params["low"],
                    "high": constraint.params["mid"],
                    "strict": strict
                },
                when=constraint.when,
                severity=constraint.severity,
                confidence=constraint.confidence
            ))

            # mid <= high
            expanded.append(Constraint(
                name="INEQUALITY",
                params={
                    "low": constraint.params["mid"],
                    "high": constraint.params["high"],
                    "strict": strict
                },
                when=constraint.when,
                severity=constraint.severity,
                confidence=constraint.confidence
            ))

        return expanded

    def _map_to_sdv_constraint(self, constraint: Constraint) -> Optional[Dict[str, Any]]:
        """Map constraint to SDV built-in constraint.

        Args:
            constraint: Constraint to map

        Returns:
            SDV constraint dictionary or None if not mappable
        """
        constraint_def = self.registry.get_constraint(constraint.name)

        if constraint_def["mode"] != "SDV":
            return None

        # Map to SDV constraint types
        if constraint.name == "INEQUALITY":
            return {
                "constraint_class": "Inequality",
                "constraint_parameters": {
                    "low_column_name": constraint.params["low"],
                    "high_column_name": constraint.params["high"],
                    "strict_boundaries": constraint.params.get("strict", False)
                }
            }

        elif constraint.name == "RANGE_CONST":
            return {
                "constraint_class": "ScalarRange",
                "constraint_parameters": {
                    "column_name": constraint.params["column"],
                    "low_value": constraint.params["min"],
                    "high_value": constraint.params["max"],
                    "strict_boundaries": False
                }
            }

        elif constraint.name == "UNIQUE":
            return {
                "constraint_class": "Unique",
                "constraint_parameters": {
                    "column_names": [constraint.params["column"]]
                }
            }

        elif constraint.name == "UNIQUE_COMBINATIONS":
            return {
                "constraint_class": "UniqueCombinations",
                "constraint_parameters": {
                    "column_names": constraint.params["columns"]
                }
            }

        elif constraint.name == "FIXED_COMBINATIONS":
            return {
                "constraint_class": "FixedCombinations",
                "constraint_parameters": {
                    "column_names": constraint.params["columns"]
                }
            }

        elif constraint.name == "FIXED_INCREMENTS":
            return {
                "constraint_class": "FixedIncrements",
                "constraint_parameters": {
                    "column_name": constraint.params["column"],
                    "increment_value": constraint.params["increment"]
                }
            }

        # OneHotEncoding - will check availability in synthesizer
        elif constraint.name == "ONE_HOT_ENCODING":
            return {
                "constraint_class": "OneHotEncoding",
                "constraint_parameters": {
                    "column_names": constraint.params["columns"]
                }
            }

        return None

    def _create_post_processor_action(self, constraint: Constraint) -> EnforcementAction:
        """Create post-processor action for custom constraint.

        Args:
            constraint: Constraint to process

        Returns:
            EnforcementAction for post-processing
        """
        constraint_def = self.registry.get_constraint(constraint.name)

        return EnforcementAction(
            constraint_name=constraint.name,
            stage=constraint_def["stage"],
            mode="CUSTOM",
            action_type="post_processor",
            params=constraint.params,
            severity=constraint.severity or "HARD",
            when_conditions=constraint.when
        )

    def compile_constraints(self, constraint_spec: ConstraintSpec) -> Tuple[List[Dict[str, Any]], List[EnforcementAction]]:
        """Compile constraint specification into SDV constraints and post-processing plan.

        Args:
            constraint_spec: Constraint specification to compile

        Returns:
            Tuple of (sdv_constraints, post_processing_actions)
        """
        sdv_constraints = []
        post_processing_actions = []

        # First pass: expand aliases
        expanded_constraints = []
        for constraint in constraint_spec.constraints:
            if constraint.name == "UNSUPPORTED":
                self.logger.warning(f"Unsupported constraint: {constraint.params.get('reason', 'Unknown')}")
                continue

            expanded = self._expand_aliases(constraint)
            expanded_constraints.extend(expanded)

        # Second pass: map to SDV or post-processors
        for constraint in expanded_constraints:
            # Try to map to SDV built-in first
            sdv_constraint = self._map_to_sdv_constraint(constraint)

            if sdv_constraint:
                # Add when conditions if present
                if constraint.when:
                    sdv_constraint["constraint_parameters"]["handling_strategy"] = "transform"
                    # Note: SDV when conditions would be handled differently
                    # For now, we'll handle when-scoped constraints in post-processing

                sdv_constraints.append(sdv_constraint)
                self.logger.info(f"Mapped {constraint.name} to SDV constraint")

            else:
                # Create post-processor action
                action = self._create_post_processor_action(constraint)
                post_processing_actions.append(action)
                self.logger.info(f"Mapped {constraint.name} to post-processor (stage {action.stage})")

        # Sort post-processing actions by stage for deterministic ordering
        post_processing_actions.sort(key=lambda x: (x.stage, x.constraint_name))

        return sdv_constraints, post_processing_actions

    def get_enforcement_stages(self, actions: List[EnforcementAction]) -> Dict[int, List[EnforcementAction]]:
        """Group enforcement actions by stage.

        Args:
            actions: List of enforcement actions

        Returns:
            Dictionary mapping stage number to actions
        """
        stages = {}
        for action in actions:
            if action.stage not in stages:
                stages[action.stage] = []
            stages[action.stage].append(action)

        return stages