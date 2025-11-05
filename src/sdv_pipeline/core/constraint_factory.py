"""Constraint factory for creating programmable constraints from registry definitions."""

import logging
from typing import Dict, Any, Union

from .programmable_constraints import (
    InequalityConstraint,
    SumEqualsConstraint,
    RegexMatchConstraint,
    PrecisionStepConstraint,
    SignConstraint,
    RangeConstConstraint,
    CoOccurrenceConstraint,
    CategoryMapConstraint,
    ValueInSetConstraint,
    RatioBoundConstraint,
    TimeGapRangeConstraint,
    ChainedInequalityConstraint,
    UniqueCombinationsConstraint,
    ScalarRangeConstraint
)
from .group_constraints import (
    GroupDistinctConstraint,
    GroupExistsInSetConstraint,
    GroupSumEqualsConstraint,
    MonotonicWithinGroupConstraint,
    LagRelationWithinGroupConstraint
)
# Note: TimeGapRangeConstraint and ChainedInequalityConstraint moved to post_processor
# Hierarchy constraints removed as they were not fully integrated
from .global_constraints import (
    GlobalProportionHardConstraint,
    CoverageRequiredConstraint,
    FixedNullCombinationsConstraint,
    DuplicatePolicyConstraint
)


class ProgrammableConstraintFactory:
    """Factory for creating programmable constraint instances."""

    def __init__(self):
        """Initialize constraint factory."""
        self.logger = logging.getLogger(__name__)

        # Map constraint names to their implementation classes
        self.constraint_classes = {
            # Core programmable constraints
            "SUM_EQUALS": SumEqualsConstraint,
            "REGEX_MATCH": RegexMatchConstraint,
            "PRECISION_STEP": PrecisionStepConstraint,
            "CO_OCCURRENCE": CoOccurrenceConstraint,
            "CATEGORY_MAP": CategoryMapConstraint,
            "VALUE_IN_SET": ValueInSetConstraint,
            "RATIO_BOUND": RatioBoundConstraint,
            "TIME_GAP_RANGE": TimeGapRangeConstraint,
            "CHAINED_INEQUALITY": ChainedInequalityConstraint,
            "UNIQUE_COMBINATIONS": UniqueCombinationsConstraint,
            "SCALAR_RANGE": ScalarRangeConstraint,

            # Group constraints
            "GROUP_DISTINCT": GroupDistinctConstraint,
            "GROUP_EXISTS_IN_SET": GroupExistsInSetConstraint,
            "GROUP_SUM_EQUALS": GroupSumEqualsConstraint,
            "MONOTONIC_WITHIN_GROUP": MonotonicWithinGroupConstraint,
            "LAG_RELATION_WITHIN_GROUP": LagRelationWithinGroupConstraint,

            # Global and pattern constraints
            "GLOBAL_PROPORTION_HARD": GlobalProportionHardConstraint,
            "COVERAGE_REQUIRED": CoverageRequiredConstraint,
            "FIXED_NULL_COMBINATIONS": FixedNullCombinationsConstraint,
            "DUPLICATE_POLICY": DuplicatePolicyConstraint,
        }

    def create_constraint(self, constraint_name: str, params: Dict[str, Any]) -> Union[Any, None]:
        """Create a programmable constraint instance.

        Args:
            constraint_name: Name of the constraint from registry
            params: Constraint parameters

        Returns:
            Programmable constraint instance or None if creation fails

        Raises:
            ValueError: If constraint name is not supported
        """
        if constraint_name not in self.constraint_classes:
            available = list(self.constraint_classes.keys())
            raise ValueError(
                f"Unsupported programmable constraint: {constraint_name}. "
                f"Available: {available}"
            )

        constraint_class = self.constraint_classes[constraint_name]

        try:
            if constraint_name == "SUM_EQUALS":
                return constraint_class(
                    sum_columns=params["sum_columns"],
                    target_column=params["target_column"],
                    tolerance=params.get("tolerance", 1e-6)
                )

            elif constraint_name == "REGEX_MATCH":
                return constraint_class(
                    column=params["column"],
                    pattern=params["pattern"]
                )

            elif constraint_name == "PRECISION_STEP":
                return constraint_class(
                    column=params["column"],
                    decimals=params.get("decimals"),
                    step=params.get("step")
                )

            elif constraint_name == "CO_OCCURRENCE":
                return constraint_class(
                    condition_column=params["condition_column"],
                    condition_value=params["condition_value"],
                    target_column=params["target_column"],
                    target_value=params["target_value"]
                )

            elif constraint_name == "CATEGORY_MAP":
                return constraint_class(
                    driver_column=params["driver_column"],
                    dependent_column=params["dependent_column"],
                    category_map=params["category_map"]
                )

            # Group constraints
            elif constraint_name == "GROUP_DISTINCT":
                return constraint_class(
                    groupby_columns=params["groupby_columns"],
                    target_column=params["target_column"]
                )

            elif constraint_name == "GROUP_EXISTS_IN_SET":
                return constraint_class(
                    groupby_columns=params["groupby_columns"],
                    target_column=params["target_column"],
                    allowed_values=params["allowed_values"]
                )

            elif constraint_name == "GROUP_SUM_EQUALS":
                return constraint_class(
                    groupby_columns=params["groupby_columns"],
                    sum_columns=params["sum_columns"],
                    target_column=params["target_column"],
                    tolerance=params.get("tolerance", 1e-6)
                )

            elif constraint_name == "MONOTONIC_WITHIN_GROUP":
                return constraint_class(
                    groupby_columns=params["groupby_columns"],
                    target_column=params["target_column"],
                    direction=params.get("direction", "ascending")
                )

            elif constraint_name == "LAG_RELATION_WITHIN_GROUP":
                return constraint_class(
                    groupby_columns=params["groupby_columns"],
                    target_column=params["target_column"],
                    lag=params.get("lag", 1),
                    operation=params.get("operation", "ge")
                )

            # Global and pattern constraints
            elif constraint_name == "GLOBAL_PROPORTION_HARD":
                return constraint_class(
                    column=params["column"],
                    proportions=params["proportions"],
                    tolerance=params.get("tolerance", 0.01),
                    strategy=params.get("strategy", "proportional")
                )

            elif constraint_name == "COVERAGE_REQUIRED":
                return constraint_class(
                    column=params["column"],
                    required_values=params["required_values"],
                    min_coverage=params.get("min_coverage", 1.0)
                )

            elif constraint_name == "FIXED_NULL_COMBINATIONS":
                return constraint_class(
                    columns=params["columns"],
                    allow_new_patterns=params.get("allow_new_patterns", False),
                    min_pattern_frequency=params.get("min_pattern_frequency", 1)
                )

            elif constraint_name == "DUPLICATE_POLICY":
                return constraint_class(
                    columns=params["columns"],
                    policy=params.get("policy", "keep_first"),
                    max_duplicates=params.get("max_duplicates", 0)
                )

            # Missing constraints from registry
            elif constraint_name == "VALUE_IN_SET":
                return constraint_class(
                    column=params["column"],
                    value_set=params["value_set"]
                )

            elif constraint_name == "RATIO_BOUND":
                return constraint_class(
                    numerator_column=params["numerator_column"],
                    denominator_column=params["denominator_column"],
                    min_ratio=params["min_ratio"],
                    max_ratio=params["max_ratio"]
                )

            elif constraint_name == "TIME_GAP_RANGE":
                return constraint_class(
                    date_column=params["date_column"],
                    groupby_columns=params["groupby_columns"],
                    min_gap_days=params.get("min_gap_days", 0),
                    max_gap_days=params.get("max_gap_days", 365)
                )

            elif constraint_name == "CHAINED_INEQUALITY":
                return constraint_class(
                    columns=params["columns"],
                    strict=params.get("strict", False)
                )

            elif constraint_name == "UNIQUE_COMBINATIONS":
                return constraint_class(
                    column_names=params["column_names"]
                )

            elif constraint_name == "SCALAR_RANGE":
                return constraint_class(
                    column=params["column"],
                    min_value=params["min_value"],
                    max_value=params["max_value"],
                    strict_boundaries=params.get("strict_boundaries", False)
                )

            else:
                # This shouldn't happen due to the check above, but just in case
                raise ValueError(f"Unhandled constraint type: {constraint_name}")

        except KeyError as e:
            missing_param = str(e).strip("'")
            self.logger.error(f"Missing required parameter '{missing_param}' for {constraint_name}")
            raise ValueError(f"Missing required parameter '{missing_param}' for {constraint_name}")

        except Exception as e:
            self.logger.error(f"Failed to create {constraint_name} constraint: {str(e)}")
            raise ValueError(f"Failed to create {constraint_name}: {str(e)}")

    def get_supported_constraints(self) -> list:
        """Get list of supported programmable constraint names.

        Returns:
            List of constraint names
        """
        return list(self.constraint_classes.keys())

    def validate_constraint_params(self, constraint_name: str, params: Dict[str, Any]) -> Dict[str, str]:
        """Validate constraint parameters.

        Args:
            constraint_name: Name of the constraint
            params: Parameters to validate

        Returns:
            Dictionary of validation errors (empty if valid)
        """
        errors = {}

        if constraint_name not in self.constraint_classes:
            errors["constraint_name"] = f"Unsupported constraint: {constraint_name}"
            return errors

        # Define required parameters for each constraint
        required_params = {
            # Core programmable constraints
            "SUM_EQUALS": ["sum_columns", "target_column"],
            "REGEX_MATCH": ["column", "pattern"],
            "PRECISION_STEP": ["column"],
            "CO_OCCURRENCE": ["condition_column", "condition_value", "target_column", "target_value"],
            "CATEGORY_MAP": ["driver_column", "dependent_column", "category_map"],
            "VALUE_IN_SET": ["column", "value_set"],
            "RATIO_BOUND": ["numerator_column", "denominator_column", "min_ratio", "max_ratio"],
            "TIME_GAP_RANGE": ["date_column", "groupby_columns"],
            "CHAINED_INEQUALITY": ["columns"],
            "UNIQUE_COMBINATIONS": ["column_names"],
            "SCALAR_RANGE": ["column", "min_value", "max_value"],

            # Group constraints
            "GROUP_DISTINCT": ["groupby_columns", "target_column"],
            "GROUP_EXISTS_IN_SET": ["groupby_columns", "target_column", "allowed_values"],
            "GROUP_SUM_EQUALS": ["groupby_columns", "sum_columns", "target_column"],
            "MONOTONIC_WITHIN_GROUP": ["groupby_columns", "target_column"],
            "LAG_RELATION_WITHIN_GROUP": ["groupby_columns", "target_column"],

            # Global and pattern constraints
            "GLOBAL_PROPORTION_HARD": ["column", "proportions"],
            "COVERAGE_REQUIRED": ["column", "required_values"],
            "FIXED_NULL_COMBINATIONS": ["columns", "null_patterns"],
            "DUPLICATE_POLICY": ["columns"],
        }

        # Check required parameters
        for required_param in required_params.get(constraint_name, []):
            if required_param not in params:
                errors[required_param] = f"Missing required parameter: {required_param}"

        # Constraint-specific validation
        try:
            if constraint_name == "PRECISION_STEP":
                if "decimals" in params and params["decimals"] is not None:
                    try:
                        decimals = int(params["decimals"])
                        if decimals < 0:
                            errors["decimals"] = "decimals must be non-negative"
                    except (ValueError, TypeError):
                        errors["decimals"] = "decimals must be an integer"

                if "step" in params and params["step"] is not None:
                    try:
                        step = float(params["step"])
                        if step <= 0:
                            errors["step"] = "step must be positive"
                    except (ValueError, TypeError):
                        errors["step"] = "step must be numeric"

            elif constraint_name == "SUM_EQUALS":
                if "sum_columns" in params:
                    if not isinstance(params["sum_columns"], list) or len(params["sum_columns"]) == 0:
                        errors["sum_columns"] = "sum_columns must be a non-empty list"

                if "tolerance" in params and params["tolerance"] is not None:
                    try:
                        tolerance = float(params["tolerance"])
                        if tolerance < 0:
                            errors["tolerance"] = "tolerance must be non-negative"
                    except (ValueError, TypeError):
                        errors["tolerance"] = "tolerance must be numeric"

            elif constraint_name == "CATEGORY_MAP":
                if "category_map" in params:
                    if not isinstance(params["category_map"], dict):
                        errors["category_map"] = "category_map must be a dictionary"
                    elif len(params["category_map"]) == 0:
                        errors["category_map"] = "category_map cannot be empty"

            # Group constraint validations
            if constraint_name in ["GROUP_DISTINCT", "GROUP_EXISTS_IN_SET", "GROUP_SUM_EQUALS",
                                   "MONOTONIC_WITHIN_GROUP", "LAG_RELATION_WITHIN_GROUP"]:
                if "groupby_columns" in params:
                    if not isinstance(params["groupby_columns"], list) or len(params["groupby_columns"]) == 0:
                        errors["groupby_columns"] = "groupby_columns must be a non-empty list"

            elif constraint_name == "GROUP_EXISTS_IN_SET":
                if "allowed_values" in params:
                    if not isinstance(params["allowed_values"], list) or len(params["allowed_values"]) == 0:
                        errors["allowed_values"] = "allowed_values must be a non-empty list"

            elif constraint_name == "MONOTONIC_WITHIN_GROUP":
                if "direction" in params and params["direction"] not in ["ascending", "descending"]:
                    errors["direction"] = "direction must be 'ascending' or 'descending'"

            elif constraint_name == "LAG_RELATION_WITHIN_GROUP":
                if "lag" in params:
                    try:
                        lag = int(params["lag"])
                        if lag <= 0:
                            errors["lag"] = "lag must be positive"
                    except (ValueError, TypeError):
                        errors["lag"] = "lag must be an integer"

                if "operation" in params and params["operation"] not in ["ge", "le", "gt", "lt", "eq"]:
                    errors["operation"] = "operation must be one of: ge, le, gt, lt, eq"

            # Global constraint validations
            elif constraint_name == "GLOBAL_PROPORTION_HARD":
                if "proportions" in params:
                    if not isinstance(params["proportions"], dict):
                        errors["proportions"] = "proportions must be a dictionary"
                    else:
                        try:
                            total = sum(float(v) for v in params["proportions"].values())
                            if abs(total - 1.0) > 0.01:
                                errors["proportions"] = "proportions must sum to approximately 1.0"
                        except (ValueError, TypeError):
                            errors["proportions"] = "proportion values must be numeric"

                if "tolerance" in params:
                    try:
                        tolerance = float(params["tolerance"])
                        if tolerance < 0 or tolerance > 1:
                            errors["tolerance"] = "tolerance must be between 0 and 1"
                    except (ValueError, TypeError):
                        errors["tolerance"] = "tolerance must be numeric"

            elif constraint_name == "COVERAGE_REQUIRED":
                if "required_values" in params:
                    if not isinstance(params["required_values"], list) or len(params["required_values"]) == 0:
                        errors["required_values"] = "required_values must be a non-empty list"

                if "min_coverage" in params:
                    try:
                        coverage = float(params["min_coverage"])
                        if coverage < 0 or coverage > 1:
                            errors["min_coverage"] = "min_coverage must be between 0 and 1"
                    except (ValueError, TypeError):
                        errors["min_coverage"] = "min_coverage must be numeric"

            elif constraint_name == "FIXED_NULL_COMBINATIONS":
                if "null_patterns" in params:
                    if not isinstance(params["null_patterns"], list):
                        errors["null_patterns"] = "null_patterns must be a list"

            elif constraint_name == "DUPLICATE_POLICY":
                if "policy" in params and params["policy"] not in ["keep_first", "keep_last", "remove_all"]:
                    errors["policy"] = "policy must be one of: keep_first, keep_last, remove_all"

                if "max_duplicates" in params:
                    try:
                        max_dup = int(params["max_duplicates"])
                        if max_dup < 0:
                            errors["max_duplicates"] = "max_duplicates must be non-negative"
                    except (ValueError, TypeError):
                        errors["max_duplicates"] = "max_duplicates must be an integer"

        except Exception as e:
            errors["validation"] = f"Validation error: {str(e)}"

        return errors