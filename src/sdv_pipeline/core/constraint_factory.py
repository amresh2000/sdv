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
    CategoryMapConstraint
)
from .group_constraints import (
    GroupCardinalityConstraint,
    GroupDistinctConstraint,
    GroupExistsInSetConstraint,
    GroupSumEqualsConstraint,
    MonotonicWithinGroupConstraint,
    LagRelationWithinGroupConstraint
)
from .hierarchy_constraints import (
    SelfReferentialHierarchyConstraint,
    HierarchyDepthCapConstraint,
    TimeGapRangeConstraint,
    ChainedInequalityConstraint
)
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
            "INEQUALITY_PROG": InequalityConstraint,
            "SUM_EQUALS": SumEqualsConstraint,
            "REGEX_MATCH": RegexMatchConstraint,
            "PRECISION_STEP": PrecisionStepConstraint,
            "SIGN_CONSTRAINT_PROG": SignConstraint,
            "RANGE_CONST_PROG": RangeConstConstraint,
            "CO_OCCURRENCE": CoOccurrenceConstraint,
            "CATEGORY_MAP": CategoryMapConstraint,

            # Group constraints
            "GROUP_CARDINALITY": GroupCardinalityConstraint,
            "GROUP_DISTINCT": GroupDistinctConstraint,
            "GROUP_EXISTS_IN_SET": GroupExistsInSetConstraint,
            "GROUP_SUM_EQUALS": GroupSumEqualsConstraint,
            "MONOTONIC_WITHIN_GROUP": MonotonicWithinGroupConstraint,
            "LAG_RELATION_WITHIN_GROUP": LagRelationWithinGroupConstraint,

            # Hierarchical and temporal constraints
            "SELF_REFERENTIAL_HIERARCHY": SelfReferentialHierarchyConstraint,
            "HIERARCHY_DEPTH_CAP": HierarchyDepthCapConstraint,
            "TIME_GAP_RANGE": TimeGapRangeConstraint,
            "CHAINED_INEQUALITY": ChainedInequalityConstraint,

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
            if constraint_name == "INEQUALITY_PROG":
                return constraint_class(
                    low_column=params["low"],
                    high_column=params["high"],
                    strict=params.get("strict", False),
                    epsilon=params.get("epsilon", 1e-6)
                )

            elif constraint_name == "SUM_EQUALS":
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

            elif constraint_name == "SIGN_CONSTRAINT_PROG":
                return constraint_class(
                    column=params["column"],
                    sign=params["sign"]
                )

            elif constraint_name == "RANGE_CONST_PROG":
                return constraint_class(
                    column=params["column"],
                    min_value=params["min"],
                    max_value=params["max"]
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
            elif constraint_name == "GROUP_CARDINALITY":
                return constraint_class(
                    groupby_columns=params["groupby_columns"],
                    cardinality=params["cardinality"],
                    id_column=params["id_column"],
                    id_template=params.get("id_template", "{group}-{seq:04d}")
                )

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

            # Hierarchical and temporal constraints
            elif constraint_name == "SELF_REFERENTIAL_HIERARCHY":
                return constraint_class(
                    child_column=params["child_column"],
                    parent_column=params["parent_column"],
                    max_depth=params.get("max_depth", 10)
                )

            elif constraint_name == "HIERARCHY_DEPTH_CAP":
                return constraint_class(
                    child_column=params["child_column"],
                    parent_column=params["parent_column"],
                    level_column=params["level_column"],
                    max_depth=params["max_depth"]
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
                    null_patterns=params["null_patterns"]
                )

            elif constraint_name == "DUPLICATE_POLICY":
                return constraint_class(
                    columns=params["columns"],
                    policy=params.get("policy", "keep_first"),
                    max_duplicates=params.get("max_duplicates", 0)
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
            "INEQUALITY_PROG": ["low", "high"],
            "SUM_EQUALS": ["sum_columns", "target_column"],
            "REGEX_MATCH": ["column", "pattern"],
            "PRECISION_STEP": ["column"],
            "SIGN_CONSTRAINT_PROG": ["column", "sign"],
            "RANGE_CONST_PROG": ["column", "min", "max"],
            "CO_OCCURRENCE": ["condition_column", "condition_value", "target_column", "target_value"],
            "CATEGORY_MAP": ["driver_column", "dependent_column", "category_map"],

            # Group constraints
            "GROUP_CARDINALITY": ["groupby_columns", "cardinality", "id_column"],
            "GROUP_DISTINCT": ["groupby_columns", "target_column"],
            "GROUP_EXISTS_IN_SET": ["groupby_columns", "target_column", "allowed_values"],
            "GROUP_SUM_EQUALS": ["groupby_columns", "sum_columns", "target_column"],
            "MONOTONIC_WITHIN_GROUP": ["groupby_columns", "target_column"],
            "LAG_RELATION_WITHIN_GROUP": ["groupby_columns", "target_column"],

            # Hierarchical and temporal constraints
            "SELF_REFERENTIAL_HIERARCHY": ["child_column", "parent_column"],
            "HIERARCHY_DEPTH_CAP": ["child_column", "parent_column", "level_column", "max_depth"],
            "TIME_GAP_RANGE": ["date_column", "groupby_columns"],
            "CHAINED_INEQUALITY": ["columns"],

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
            if constraint_name == "SIGN_CONSTRAINT_PROG" and "sign" in params:
                valid_signs = ["pos", "neg", "nonneg", "nonpos"]
                if params["sign"] not in valid_signs:
                    errors["sign"] = f"Invalid sign '{params['sign']}'. Must be one of: {valid_signs}"

            elif constraint_name == "RANGE_CONST_PROG":
                if "min" in params and "max" in params:
                    try:
                        min_val = float(params["min"])
                        max_val = float(params["max"])
                        if min_val >= max_val:
                            errors["range"] = "min must be less than max"
                    except (ValueError, TypeError):
                        errors["range"] = "min and max must be numeric"

            elif constraint_name == "PRECISION_STEP":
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
            elif constraint_name == "GROUP_CARDINALITY":
                if "cardinality" in params:
                    try:
                        cardinality = int(params["cardinality"])
                        if cardinality <= 0:
                            errors["cardinality"] = "cardinality must be positive"
                    except (ValueError, TypeError):
                        errors["cardinality"] = "cardinality must be an integer"

                if "groupby_columns" in params:
                    if not isinstance(params["groupby_columns"], list) or len(params["groupby_columns"]) == 0:
                        errors["groupby_columns"] = "groupby_columns must be a non-empty list"

            elif constraint_name in ["GROUP_DISTINCT", "GROUP_EXISTS_IN_SET", "GROUP_SUM_EQUALS",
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

            # Hierarchical constraint validations
            elif constraint_name in ["SELF_REFERENTIAL_HIERARCHY", "HIERARCHY_DEPTH_CAP"]:
                if "max_depth" in params:
                    try:
                        max_depth = int(params["max_depth"])
                        if max_depth <= 0:
                            errors["max_depth"] = "max_depth must be positive"
                    except (ValueError, TypeError):
                        errors["max_depth"] = "max_depth must be an integer"

            elif constraint_name == "TIME_GAP_RANGE":
                if "min_gap_days" in params:
                    try:
                        min_gap = int(params["min_gap_days"])
                        if min_gap < 0:
                            errors["min_gap_days"] = "min_gap_days must be non-negative"
                    except (ValueError, TypeError):
                        errors["min_gap_days"] = "min_gap_days must be an integer"

                if "max_gap_days" in params:
                    try:
                        max_gap = int(params["max_gap_days"])
                        if max_gap <= 0:
                            errors["max_gap_days"] = "max_gap_days must be positive"
                    except (ValueError, TypeError):
                        errors["max_gap_days"] = "max_gap_days must be an integer"

                if "min_gap_days" in params and "max_gap_days" in params:
                    try:
                        if int(params["min_gap_days"]) >= int(params["max_gap_days"]):
                            errors["gap_range"] = "min_gap_days must be less than max_gap_days"
                    except (ValueError, TypeError):
                        pass  # Individual validation will catch type errors

            elif constraint_name == "CHAINED_INEQUALITY":
                if "columns" in params:
                    if not isinstance(params["columns"], list) or len(params["columns"]) < 2:
                        errors["columns"] = "columns must be a list with at least 2 elements"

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