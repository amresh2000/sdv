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
            },
            "CATEGORY_MAP": {
                "driver": "driver_column",     # driver -> driver_column
                "dependent": "dependent_column", # dependent -> dependent_column
                "mapping": "category_map"      # mapping -> category_map
            },
            "GLOBAL_PROPORTION_HARD": {
                "proportions": "proportions",  # maintain proportions
                "target_column": "column",     # target_column -> column
                "column": "column"             # LLM generates 'column' directly
            },
            "COVERAGE_REQUIRED": {
                "target_column": "column",     # target_column -> column
                "required": "required_values", # required -> required_values
                "coverage": "min_coverage",    # coverage -> min_coverage
                "column": "column",            # LLM generates 'column' directly
                "min_counts": "required_values" # LLM min_counts -> required_values
            },
            "GROUP_EXISTS_IN_SET": {
                "groupby": "groupby_columns",  # groupby -> groupby_columns
                "target": "target_column",     # target -> target_column
                "allowed": "allowed_values",   # allowed -> allowed_values
                "column": "target_column",     # LLM 'column' -> target_column
                "values": "allowed_values"     # LLM 'values' -> allowed_values
            },
            "FIXED_NULL_COMBINATIONS": {
                "target_columns": "columns",   # target_columns -> columns
                "patterns": "null_patterns",   # patterns -> null_patterns
                "columns": "columns",          # LLM generates 'columns' directly
                "allowed_patterns": "null_patterns" # LLM allowed_patterns -> null_patterns
            },
            "DUPLICATE_POLICY": {
                "target_columns": "columns",   # target_columns -> columns
                "strategy": "policy",          # strategy -> policy
                "max_allowed": "max_duplicates" # max_allowed -> max_duplicates
            },
            # New Phase 1 constraints
            "GROUP_ALL_DIFFERENT": {
                "groupby": "groupby_columns",  # groupby -> groupby_columns
                "columns": "target_columns"    # columns -> target_columns
            },
            "AT_LEAST_ONE_TRUE": {
                "columns": "binary_columns"    # columns -> binary_columns
            },
            "AT_MOST_ONE_TRUE": {
                "columns": "binary_columns"    # columns -> binary_columns
            },
            "VALUE_NOT_IN_SET": {
                "column": "target_column",     # column -> target_column
                "blacklist": "forbidden_values", # blacklist -> forbidden_values
                "values": "forbidden_values"   # LLM 'values' -> forbidden_values
            },
            "LENGTH_PATTERN": {
                "column": "target_column",     # column -> target_column
                "length": "expected_length",   # length -> expected_length
                "prefix": "prefix",            # maintain prefix
                "suffix": "suffix"             # maintain suffix
            },
            "DIFFERENCE_BOUND": {
                "column_a": "first_column",    # column_a -> first_column
                "column_b": "second_column",   # column_b -> second_column
                "min": "min_difference",       # min -> min_difference
                "max": "max_difference"        # max -> max_difference
            },
            "TIME_GAP_RANGE": {
                "start_column": "start_date",  # start_column -> start_date
                "end_column": "end_date",      # end_column -> end_date
                "min_days": "min_gap_days",    # min_days -> min_gap_days
                "max_days": "max_gap_days"     # max_days -> max_gap_days
            },
            "MONOTONIC_WITHIN_GROUP": {
                "groupby": "groupby_columns",  # groupby -> groupby_columns
                "column": "target_column",     # column -> target_column
                "direction": "order"           # direction -> order
            },
            "GROUP_QUOTA": {
                "groupby": "groupby_columns",  # groupby -> groupby_columns
                "column": "target_column",     # column -> target_column
                "quotas": "category_quotas"    # quotas -> category_quotas
            },
            "PRECISION_STEP": {
                "column": "target_column",     # column -> target_column
                "precision": "decimal_places", # precision -> decimal_places
                "step": "step_size"            # step -> step_size
            },
            # Phase 3 constraints
            "SUM_EQUALS": {
                "sum_columns": "sum_columns",  # maintain sum_columns
                "target_column": "target_column", # maintain target_column
                "tolerance": "tolerance"       # maintain tolerance
            },
            "GROUP_SUM_EQUALS": {
                "groupby": "groupby_columns",  # groupby -> groupby_columns
                "sum_columns": "sum_columns",  # maintain sum_columns
                "sum_column": "sum_columns",   # LLM sum_column -> sum_columns (swap logic)
                "target_column": "target_column", # maintain target_column
                "tolerance": "tolerance"       # maintain tolerance
            },
            "LAG_RELATION_WITHIN_GROUP": {
                "groupby": "groupby_columns",  # groupby -> groupby_columns
                "column": "target_column",     # column -> target_column
                "lag": "lag",                  # maintain lag
                "operation": "operation"       # maintain operation
            },
            "CHAINED_INEQUALITY": {
                "columns": "columns",          # maintain columns
                "strict": "strict"             # maintain strict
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
                elif constraint.name == "COVERAGE_REQUIRED":
                    if llm_param == "min_counts":
                        # Convert LLM min_counts dict to required_values list
                        translated_params[registry_param] = list(value.keys()) if isinstance(value, dict) else value
                    else:
                        translated_params[registry_param] = value
                elif constraint.name == "FIXED_NULL_COMBINATIONS":
                    if llm_param == "allowed_patterns":
                        # Convert LLM string patterns to boolean patterns
                        if isinstance(value, list) and all(isinstance(p, str) for p in value):
                            boolean_patterns = []
                            for pattern in value:
                                # Convert '00' -> [True, True], '11' -> [False, False]
                                bool_pattern = [c == '0' for c in pattern]
                                boolean_patterns.append(bool_pattern)
                            translated_params[registry_param] = boolean_patterns
                        else:
                            translated_params[registry_param] = value
                    else:
                        translated_params[registry_param] = value
                elif constraint.name == "GROUP_EXISTS_IN_SET":
                    if llm_param == "groupby":
                        # Convert string to array
                        translated_params[registry_param] = [value] if isinstance(value, str) else value
                    else:
                        translated_params[registry_param] = value
                elif constraint.name == "GROUP_ALL_DIFFERENT":
                    if llm_param == "groupby":
                        # Convert string to array for groupby_columns
                        translated_params[registry_param] = [value] if isinstance(value, str) else value
                    else:
                        translated_params[registry_param] = value
                elif constraint.name == "MONOTONIC_WITHIN_GROUP":
                    if llm_param == "groupby":
                        # Convert string to array for groupby_columns
                        translated_params[registry_param] = [value] if isinstance(value, str) else value
                    elif llm_param == "direction":
                        # Ensure direction is valid (ascending/descending)
                        direction_map = {"asc": "ascending", "desc": "descending", "increasing": "ascending", "decreasing": "descending"}
                        translated_params[registry_param] = direction_map.get(value.lower(), value) if isinstance(value, str) else value
                    else:
                        translated_params[registry_param] = value
                elif constraint.name == "GROUP_QUOTA":
                    if llm_param == "groupby":
                        # Convert string to array for groupby_columns
                        translated_params[registry_param] = [value] if isinstance(value, str) else value
                    else:
                        translated_params[registry_param] = value
                elif constraint.name == "GROUP_SUM_EQUALS":
                    if llm_param == "groupby":
                        # Convert string to array for groupby_columns
                        translated_params[registry_param] = [value] if isinstance(value, str) else value
                    else:
                        translated_params[registry_param] = value
                elif constraint.name == "LAG_RELATION_WITHIN_GROUP":
                    if llm_param == "groupby":
                        # Convert string to array for groupby_columns
                        translated_params[registry_param] = [value] if isinstance(value, str) else value
                    else:
                        translated_params[registry_param] = value
                else:
                    # Default: direct mapping
                    translated_params[registry_param] = value

        # Copy any parameters that don't need translation
        for param_name, param_value in constraint.params.items():
            if param_name not in translation_map:
                translated_params[param_name] = param_value

        # Special handling for GROUP_SUM_EQUALS: LLM often swaps target and sum parameters
        if constraint.name == "GROUP_SUM_EQUALS":
            # Check if target_column looks like a calculation expression
            target = translated_params.get("target_column", "")
            sum_col = translated_params.get("sum_columns", "")

            if "+" in str(target) and "+" not in str(sum_col):
                # LLM put calculation in target_column, swap them
                if isinstance(target, str) and "+" in target:
                    # Parse sum columns from expression like "monthly_fee_jan + monthly_fee_feb + monthly_fee_mar"
                    sum_columns = [col.strip() for col in target.split("+")]
                    translated_params["sum_columns"] = sum_columns
                    translated_params["target_column"] = sum_col

            # Handle sum_column (singular) -> sum_columns (array)
            if "sum_column" in constraint.params and "sum_columns" not in translated_params:
                sum_col = constraint.params["sum_column"]
                translated_params["sum_columns"] = [sum_col] if isinstance(sum_col, str) else sum_col

        # Post-processing: Handle missing required parameters for LLM constraints
        if constraint.name == "GROUP_CARDINALITY":
            # If LLM didn't specify id_column, try to infer it from context
            if "id_column" not in translated_params:
                # Common patterns: customer_id for branch grouping, user_id for group grouping
                groupby_cols = translated_params.get("groupby_columns", [])
                if groupby_cols:
                    groupby_col = groupby_cols[0] if isinstance(groupby_cols, list) else groupby_cols
                    if "branch" in groupby_col.lower():
                        translated_params["id_column"] = "customer_id"
                    elif "customer" in groupby_col.lower():
                        translated_params["id_column"] = "user_id"
                    else:
                        # Default fallback - use the first ID-like column we can guess
                        translated_params["id_column"] = "id"

        elif constraint.name == "COVERAGE_REQUIRED":
            # Ensure min_coverage is set if not present
            if "min_coverage" not in translated_params:
                translated_params["min_coverage"] = 1.0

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