"""Constraint compiler - map DSL to enforcement actions."""

from typing import Dict, List, Any, Tuple, Optional
from dataclasses import dataclass
import logging

from ..models.constraints import ConstraintSpec, Constraint
from ..utils.registry import ConstraintRegistry
from .constraint_factory import ProgrammableConstraintFactory


@dataclass
class EnforcementAction:
    """Action to be taken during post-processing."""

    constraint_name: str
    stage: int
    implementation: str  # sdv_builtin, programmable, postprocessor, alias
    action_type: str  # sdv_constraint, post_processor, alias_expansion
    params: Dict[str, Any]
    severity: str = "HARD"
    when_conditions: Optional[List[Dict[str, Any]]] = None


class ConstraintCompiler:
    """Compile constraint specifications into enforcement plan."""

    def __init__(self):
        """Initialize compiler."""
        self.registry = ConstraintRegistry()
        self.programmable_factory = ProgrammableConstraintFactory()
        self.logger = logging.getLogger(__name__)

    def _expand_aliases(self, constraint: Constraint) -> List[Constraint]:
        """Expand alias constraints into their constituent parts.

        Args:
            constraint: Constraint to expand

        Returns:
            List of expanded constraints
        """
        constraint_def = self.registry.get_constraint(constraint.name)

        if constraint_def["implementation"] != "alias":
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

    def _translate_llm_parameters(self, constraint: Constraint) -> Constraint:
        """Translate LLM-generated parameters to registry-expected parameters.

        Args:
            constraint: Constraint with LLM-generated parameters

        Returns:
            Constraint with translated parameters
        """
        # Handle GROUP_DISTINCT - keep the correct semantic meaning
        # GROUP_DISTINCT correctly means "values should be unique within each group"
        # This is handled by the standard parameter translation below

        # Parameter translation mappings for other constraints
        param_translations = {
            "GROUP_CARDINALITY": {
                "groupby": "groupby_columns",  # string -> array
                "count": "cardinality"         # count -> cardinality
            },
            "VALUE_IN_SET": {
                "values": "value_set"          # values -> value_set
            },
            "GROUP_DISTINCT": {
                "groupby": "groupby_columns",  # groupby -> groupby_columns
                "columns": "target_column"     # columns -> target_column (single)
            },
            "RATIO_BOUND": {
                "min": "min_ratio",            # min -> min_ratio
                "max": "max_ratio",            # max -> max_ratio
                "numerator": "numerator_column", # maintain consistency
                "denominator": "denominator_column" # maintain consistency
            }
        }

        if constraint.name not in param_translations:
            return constraint

        # Apply parameter translations
        translated_params = {}
        translation_map = param_translations[constraint.name]

        for llm_param, registry_param in translation_map.items():
            if llm_param in constraint.params:
                value = constraint.params[llm_param]

                # Handle special conversions
                if constraint.name == "GROUP_CARDINALITY":
                    if llm_param == "groupby":
                        # Convert string to array
                        translated_params[registry_param] = [value] if isinstance(value, str) else value
                    else:
                        translated_params[registry_param] = value
                elif constraint.name == "GROUP_DISTINCT":
                    if llm_param == "groupby":
                        # Convert string to array for groupby_columns
                        translated_params[registry_param] = [value] if isinstance(value, str) else value
                    elif llm_param == "columns":
                        # Convert array to single string for target_column
                        translated_params[registry_param] = value[0] if isinstance(value, list) and len(value) > 0 else value
                    else:
                        translated_params[registry_param] = value
                else:
                    # Default: direct mapping
                    translated_params[registry_param] = value

        # Copy any parameters that don't need translation
        for param_name, param_value in constraint.params.items():
            if param_name not in translation_map:
                translated_params[param_name] = param_value

        # Create new constraint with translated parameters
        return Constraint(
            name=constraint.name,
            params=translated_params,
            when=constraint.when,
            severity=constraint.severity,
            confidence=constraint.confidence
        )

    def _map_to_sdv_constraint(self, constraint: Constraint) -> Optional[Dict[str, Any]]:
        """Map constraint to SDV built-in constraint.

        Args:
            constraint: Constraint to map

        Returns:
            SDV constraint dictionary or None if not mappable
        """
        constraint_def = self.registry.get_constraint(constraint.name)

        if constraint_def["implementation"] != "sdv_builtin":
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
                "constraint_class": "FixedCombinations",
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
            implementation=constraint_def["implementation"],
            action_type="post_processor",
            params=constraint.params,
            severity=constraint.severity or "HARD",
            when_conditions=constraint.when
        )

    def compile_constraints(self, constraint_spec: ConstraintSpec) -> Tuple[List[Dict[str, Any]], List[Any], List[EnforcementAction]]:
        """Compile constraint specification into SDV constraints and post-processing plan.

        Args:
            constraint_spec: Constraint specification to compile

        Returns:
            Tuple of (sdv_constraints, programmable_constraints, post_processing_actions)
        """
        sdv_constraints = []
        programmable_constraints = []
        post_processing_actions = []

        # First pass: expand aliases and translate parameters
        expanded_constraints = []
        for constraint in constraint_spec.constraints:
            if constraint.name == "UNSUPPORTED":
                self.logger.warning(f"Unsupported constraint: {constraint.params.get('reason', 'Unknown')}")
                continue

            # Apply parameter translation first
            translated_constraint = self._translate_llm_parameters(constraint)
            if translated_constraint is None:
                # Constraint was skipped during translation
                continue

            self.logger.debug(f"Translated {constraint.name} params: {constraint.params} -> {translated_constraint.params}")

            # Then expand aliases
            expanded = self._expand_aliases(translated_constraint)
            expanded_constraints.extend(expanded)

        # Second pass: route to appropriate enforcement method
        for constraint in expanded_constraints:
            constraint_def = self.registry.get_constraint(constraint.name)
            implementation = constraint_def.get("implementation", "unknown")

            if implementation == "sdv_builtin":
                # Map to SDV built-in constraint
                sdv_constraint = self._map_to_sdv_constraint(constraint)
                if sdv_constraint:
                    # Handle when conditions by routing to post-processing
                    if constraint.when:
                        self.logger.info(f"Routing {constraint.name} with when conditions to post-processing")
                        post_processing_actions.append(self._create_post_processor_action(constraint))
                    else:
                        sdv_constraints.append(sdv_constraint)
                        self.logger.info(f"Mapped {constraint.name} to SDV constraint")
                else:
                    self.logger.warning(f"Failed to map SDV constraint: {constraint.name}")

            elif implementation == "postprocessor":
                # Create post-processor action
                action = self._create_post_processor_action(constraint)
                post_processing_actions.append(action)
                self.logger.info(f"Mapped {constraint.name} to post-processor (stage {action.stage})")

            elif implementation == "programmable":
                # Create programmable constraint instance
                try:
                    programmable_constraint = self.programmable_factory.create_constraint(
                        constraint.name, constraint.params
                    )

                    # Handle when conditions by routing to post-processing
                    if constraint.when:
                        self.logger.info(f"Routing programmable {constraint.name} with when conditions to post-processing")
                        action = self._create_post_processor_action(constraint)
                        post_processing_actions.append(action)
                    else:
                        programmable_constraints.append(programmable_constraint)
                        self.logger.info(f"Created programmable constraint: {constraint.name}")

                except Exception as e:
                    self.logger.error(f"Failed to create programmable constraint {constraint.name}: {str(e)}")
                    # Fall back to post-processing
                    action = self._create_post_processor_action(constraint)
                    post_processing_actions.append(action)

            else:
                self.logger.error(f"Unknown implementation type '{implementation}' for constraint {constraint.name}")
                raise ValueError(f"Unsupported constraint implementation: {implementation}")

        # Sort post-processing actions by stage for deterministic ordering
        post_processing_actions.sort(key=lambda x: (x.stage, x.constraint_name))

        return sdv_constraints, programmable_constraints, post_processing_actions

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