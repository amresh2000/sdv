"""Hierarchical and temporal constraint implementations for Phase 2."""

import logging
from typing import Dict, List, Any, Optional, Union, Tuple
from datetime import datetime, timedelta
import pandas as pd
import numpy as np

from .programmable_constraints import BaseProgrammableConstraint


class SelfReferentialHierarchyConstraint(BaseProgrammableConstraint):
    """Enforce self-referential hierarchy with parent-child relationships."""

    def __init__(self, id_column: str, parent_column: str,
                 max_depth: Optional[int] = None, allow_cycles: bool = False):
        """Initialize self-referential hierarchy constraint.

        Args:
            id_column: Column containing entity IDs
            parent_column: Column containing parent IDs (references id_column)
            max_depth: Maximum allowed hierarchy depth (None for unlimited)
            allow_cycles: Whether to allow cycles in the hierarchy
        """
        super().__init__(
            columns=[id_column, parent_column],
            constraint_name="SELF_REFERENTIAL_HIERARCHY",
            id_column=id_column,
            parent_column=parent_column,
            max_depth=max_depth,
            allow_cycles=allow_cycles
        )
        self.id_column = id_column
        self.parent_column = parent_column
        self.max_depth = max_depth
        self.allow_cycles = allow_cycles

    def _fit(self, data: pd.DataFrame) -> None:
        """Fit by analyzing hierarchy structure."""
        # Build hierarchy tree
        self.hierarchy_stats = self._analyze_hierarchy(data)

    def _analyze_hierarchy(self, data: pd.DataFrame) -> Dict[str, Any]:
        """Analyze hierarchy structure and detect issues."""
        stats = {
            "total_nodes": len(data),
            "root_nodes": 0,
            "leaf_nodes": 0,
            "max_observed_depth": 0,
            "cycles_detected": [],
            "orphan_nodes": [],
            "depth_distribution": {}
        }

        # Get unique IDs and parent relationships
        all_ids = set(data[self.id_column].dropna())
        parent_map = {}
        child_map = {}

        for _, row in data.iterrows():
            node_id = row[self.id_column]
            parent_id = row[self.parent_column]

            if pd.notna(node_id):
                if pd.notna(parent_id):
                    parent_map[node_id] = parent_id
                    if parent_id not in child_map:
                        child_map[parent_id] = []
                    child_map[parent_id].append(node_id)
                else:
                    # Root node
                    stats["root_nodes"] += 1

        # Find leaf nodes (nodes without children)
        for node_id in all_ids:
            if node_id not in child_map:
                stats["leaf_nodes"] += 1

        # Detect cycles and calculate depths
        visited = set()
        path = set()

        def dfs_check_cycles_and_depth(node_id, depth=0):
            if node_id in path:
                # Cycle detected
                cycle_path = list(path) + [node_id]
                stats["cycles_detected"].append(cycle_path)
                return depth

            if node_id in visited:
                return depth

            visited.add(node_id)
            path.add(node_id)

            max_child_depth = depth
            if node_id in child_map:
                for child_id in child_map[node_id]:
                    child_depth = dfs_check_cycles_and_depth(child_id, depth + 1)
                    max_child_depth = max(max_child_depth, child_depth)

            path.remove(node_id)

            # Update depth statistics
            if depth in stats["depth_distribution"]:
                stats["depth_distribution"][depth] += 1
            else:
                stats["depth_distribution"][depth] = 1

            stats["max_observed_depth"] = max(stats["max_observed_depth"], depth)

            return max_child_depth

        # Start DFS from root nodes
        for node_id in all_ids:
            if node_id not in parent_map:  # Root node
                dfs_check_cycles_and_depth(node_id)

        # Find orphan nodes (nodes whose parents don't exist)
        for node_id, parent_id in parent_map.items():
            if parent_id not in all_ids:
                stats["orphan_nodes"].append(node_id)

        return stats

    def _transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Transform by adding hierarchy metadata."""
        result = data.copy()

        # Add hierarchy validation columns
        valid_hierarchy_col = "valid_hierarchy"
        depth_col = f"{self.id_column}_depth"
        has_cycle_col = f"{self.id_column}_has_cycle"

        result[valid_hierarchy_col] = True
        result[depth_col] = 0
        result[has_cycle_col] = False

        # Calculate depth for each node
        parent_map = {}
        for _, row in result.iterrows():
            node_id = row[self.id_column]
            parent_id = row[self.parent_column]
            if pd.notna(node_id) and pd.notna(parent_id):
                parent_map[node_id] = parent_id

        def calculate_depth(node_id, visited=None):
            if visited is None:
                visited = set()

            if node_id in visited:
                return -1  # Cycle detected

            if node_id not in parent_map:
                return 0  # Root node

            visited.add(node_id)
            parent_depth = calculate_depth(parent_map[node_id], visited.copy())

            if parent_depth == -1:
                return -1  # Cycle in parent chain

            return parent_depth + 1

        # Update each row with hierarchy information
        for idx, row in result.iterrows():
            node_id = row[self.id_column]

            if pd.notna(node_id):
                depth = calculate_depth(node_id)

                if depth == -1:
                    # Cycle detected
                    result.at[idx, has_cycle_col] = True
                    result.at[idx, valid_hierarchy_col] = False
                    result.at[idx, depth_col] = 0
                else:
                    result.at[idx, depth_col] = depth

                    # Check max depth constraint
                    if self.max_depth is not None and depth > self.max_depth:
                        result.at[idx, valid_hierarchy_col] = False

                    # Check cycle constraint
                    if not self.allow_cycles and result.at[idx, has_cycle_col]:
                        result.at[idx, valid_hierarchy_col] = False

        return result

    def _reverse_transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Enforce hierarchy constraints by fixing violations."""
        result = data.copy()

        valid_hierarchy_col = "valid_hierarchy"
        depth_col = f"{self.id_column}_depth"
        has_cycle_col = f"{self.id_column}_has_cycle"

        if valid_hierarchy_col not in result.columns:
            return result

        modifications = []

        # Fix cycle violations by breaking cycles
        if not self.allow_cycles:
            cycle_violations = result[result[has_cycle_col] == True]
            for idx in cycle_violations.index:
                # Break cycle by setting parent to null (making it a root)
                result.at[idx, self.parent_column] = np.nan
                modifications.append(f"Broke cycle: set {result.at[idx, self.id_column]} parent to null")

        # Fix depth violations by moving nodes closer to root
        if self.max_depth is not None:
            depth_violations = result[result[depth_col] > self.max_depth]
            for idx in depth_violations.index:
                # Find a valid parent at allowed depth
                current_depth = result.at[idx, depth_col]
                reduction_needed = current_depth - self.max_depth

                # Try to find a parent at the right level
                valid_parents = result[
                    (result[depth_col] == self.max_depth - 1) &
                    (result[valid_hierarchy_col] == True)
                ]

                if len(valid_parents) > 0:
                    new_parent = valid_parents.iloc[0][self.id_column]
                    old_parent = result.at[idx, self.parent_column]
                    result.at[idx, self.parent_column] = new_parent
                    modifications.append(f"Moved {result.at[idx, self.id_column]} from parent {old_parent} to {new_parent}")
                else:
                    # Make it a root node if no valid parent found
                    result.at[idx, self.parent_column] = np.nan
                    modifications.append(f"Made {result.at[idx, self.id_column]} a root node")

        # Clean up tracking columns
        for col in [valid_hierarchy_col, depth_col, has_cycle_col]:
            if col in result.columns:
                result = result.drop(columns=[col])

        if modifications:
            self.logger.info(f"Hierarchy fixes: {modifications}")

        return result

    def _is_valid(self, data: pd.DataFrame) -> pd.Series:
        """Check if hierarchy constraints are satisfied."""
        result = pd.Series(True, index=data.index)

        # Rebuild hierarchy for validation
        stats = self._analyze_hierarchy(data)

        # Mark nodes involved in cycles as invalid
        if not self.allow_cycles and stats["cycles_detected"]:
            cycle_nodes = set()
            for cycle in stats["cycles_detected"]:
                cycle_nodes.update(cycle)

            cycle_mask = data[self.id_column].isin(cycle_nodes)
            result[cycle_mask] = False

        # Mark nodes exceeding max depth as invalid
        if self.max_depth is not None:
            parent_map = {}
            for _, row in data.iterrows():
                node_id = row[self.id_column]
                parent_id = row[self.parent_column]
                if pd.notna(node_id) and pd.notna(parent_id):
                    parent_map[node_id] = parent_id

            def get_depth(node_id, visited=None):
                if visited is None:
                    visited = set()
                if node_id in visited or node_id not in parent_map:
                    return 0
                visited.add(node_id)
                return 1 + get_depth(parent_map[node_id], visited)

            for idx, row in data.iterrows():
                node_id = row[self.id_column]
                if pd.notna(node_id):
                    depth = get_depth(node_id)
                    if depth > self.max_depth:
                        result.at[idx] = False

        return result


class HierarchyDepthCapConstraint(BaseProgrammableConstraint):
    """Enforce maximum depth in hierarchical data."""

    def __init__(self, hierarchy_columns: List[str], max_depth: int):
        """Initialize hierarchy depth cap constraint.

        Args:
            hierarchy_columns: Ordered list of hierarchy columns (root to leaf)
            max_depth: Maximum allowed depth (number of non-null levels)
        """
        super().__init__(
            columns=hierarchy_columns,
            constraint_name="HIERARCHY_DEPTH_CAP",
            hierarchy_columns=hierarchy_columns,
            max_depth=max_depth
        )
        self.hierarchy_columns = hierarchy_columns
        self.max_depth = max_depth

    def _fit(self, data: pd.DataFrame) -> None:
        """Fit by analyzing depth patterns."""
        depth_stats = []

        for _, row in data.iterrows():
            depth = 0
            for col in self.hierarchy_columns:
                if pd.notna(row[col]):
                    depth += 1
                else:
                    break
            depth_stats.append(depth)

        self.depth_distribution = {
            "max_observed": max(depth_stats) if depth_stats else 0,
            "avg_depth": np.mean(depth_stats) if depth_stats else 0,
            "depth_counts": pd.Series(depth_stats).value_counts().to_dict()
        }

    def _transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Transform by adding depth tracking."""
        result = data.copy()

        # Add depth tracking column
        depth_col = "hierarchy_depth"
        result[depth_col] = 0

        # Calculate depth for each row
        for idx, row in result.iterrows():
            depth = 0
            for col in self.hierarchy_columns:
                if pd.notna(row[col]):
                    depth += 1
                else:
                    break
            result.at[idx, depth_col] = depth

        # Add violation indicator
        violation_col = "depth_violation"
        result[violation_col] = result[depth_col] > self.max_depth

        return result

    def _reverse_transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Enforce depth cap by truncating hierarchy levels."""
        result = data.copy()

        depth_col = "hierarchy_depth"
        violation_col = "depth_violation"

        if depth_col not in result.columns:
            return result

        violations = result[result[violation_col] == True]
        modifications = []

        for idx in violations.index:
            # Truncate hierarchy at max_depth
            for i, col in enumerate(self.hierarchy_columns):
                if i >= self.max_depth:
                    if pd.notna(result.at[idx, col]):
                        result.at[idx, col] = np.nan
                        modifications.append(f"Row {idx}: cleared {col}")

        # Clean up tracking columns
        for col in [depth_col, violation_col]:
            if col in result.columns:
                result = result.drop(columns=[col])

        if modifications:
            self.logger.info(f"Hierarchy depth truncations: {len(modifications)} modifications")

        return result

    def _is_valid(self, data: pd.DataFrame) -> pd.Series:
        """Check if hierarchy depth is within limits."""
        result = pd.Series(True, index=data.index)

        for idx, row in data.iterrows():
            depth = 0
            for col in self.hierarchy_columns:
                if pd.notna(row[col]):
                    depth += 1
                else:
                    break

            if depth > self.max_depth:
                result.at[idx] = False

        return result


class TimeGapRangeConstraint(BaseProgrammableConstraint):
    """Enforce time gaps between consecutive events within specified ranges."""

    def __init__(self, time_column: str, groupby_columns: Optional[List[str]] = None,
                 min_gap: Optional[Union[str, timedelta]] = None,
                 max_gap: Optional[Union[str, timedelta]] = None,
                 gap_unit: str = "days"):
        """Initialize time gap range constraint.

        Args:
            time_column: Column containing datetime values
            groupby_columns: Optional columns to group by (gaps enforced within groups)
            min_gap: Minimum allowed gap between consecutive times
            max_gap: Maximum allowed gap between consecutive times
            gap_unit: Unit for gap measurement ("days", "hours", "minutes", "seconds")
        """
        all_columns = [time_column] + (groupby_columns or [])
        super().__init__(
            columns=all_columns,
            constraint_name="TIME_GAP_RANGE",
            time_column=time_column,
            groupby_columns=groupby_columns or [],
            min_gap=min_gap,
            max_gap=max_gap,
            gap_unit=gap_unit
        )
        self.time_column = time_column
        self.groupby_columns = groupby_columns or []
        self.min_gap = self._parse_gap(min_gap)
        self.max_gap = self._parse_gap(max_gap)
        self.gap_unit = gap_unit

    def _parse_gap(self, gap: Optional[Union[str, timedelta]]) -> Optional[timedelta]:
        """Parse gap specification into timedelta."""
        if gap is None:
            return None

        if isinstance(gap, timedelta):
            return gap

        if isinstance(gap, str):
            # Simple parsing for common formats like "2 days", "1 hour"
            parts = gap.strip().split()
            if len(parts) == 2:
                try:
                    value = float(parts[0])
                    unit = parts[1].lower().rstrip('s')  # Remove plural 's'

                    if unit in ['day', 'days']:
                        return timedelta(days=value)
                    elif unit in ['hour', 'hours']:
                        return timedelta(hours=value)
                    elif unit in ['minute', 'minutes']:
                        return timedelta(minutes=value)
                    elif unit in ['second', 'seconds']:
                        return timedelta(seconds=value)
                except ValueError:
                    pass

        return None

    def _fit(self, data: pd.DataFrame) -> None:
        """Fit by analyzing time gap patterns."""
        # Convert time column to datetime if needed
        time_data = pd.to_datetime(data[self.time_column], errors='coerce')

        gap_stats = []

        if self.groupby_columns:
            for group_key, group_data in data.groupby(self.groupby_columns):
                group_times = pd.to_datetime(group_data[self.time_column], errors='coerce').sort_values()
                group_times = group_times.dropna()

                if len(group_times) > 1:
                    gaps = group_times.diff().dropna()
                    gap_stats.extend([gap.total_seconds() for gap in gaps])
        else:
            sorted_times = time_data.sort_values().dropna()
            if len(sorted_times) > 1:
                gaps = sorted_times.diff().dropna()
                gap_stats.extend([gap.total_seconds() for gap in gaps])

        self.gap_statistics = {
            "mean_gap_seconds": np.mean(gap_stats) if gap_stats else 0,
            "median_gap_seconds": np.median(gap_stats) if gap_stats else 0,
            "min_gap_seconds": np.min(gap_stats) if gap_stats else 0,
            "max_gap_seconds": np.max(gap_stats) if gap_stats else 0,
            "total_gaps_analyzed": len(gap_stats)
        }

    def _transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Transform by adding gap tracking."""
        result = data.copy()

        # Convert time column to datetime
        result[self.time_column] = pd.to_datetime(result[self.time_column], errors='coerce')

        # Add gap tracking columns
        gap_col = f"{self.time_column}_gap_seconds"
        gap_valid_col = f"{self.time_column}_gap_valid"

        result[gap_col] = np.nan
        result[gap_valid_col] = True

        # Calculate gaps
        if self.groupby_columns:
            for group_key, group_data in result.groupby(self.groupby_columns):
                group_indices = group_data.index
                sorted_indices = group_data.sort_values(self.time_column).index

                # Calculate time differences
                for i in range(1, len(sorted_indices)):
                    current_idx = sorted_indices[i]
                    prev_idx = sorted_indices[i-1]

                    current_time = result.at[current_idx, self.time_column]
                    prev_time = result.at[prev_idx, self.time_column]

                    if pd.notna(current_time) and pd.notna(prev_time):
                        gap = (current_time - prev_time).total_seconds()
                        result.at[current_idx, gap_col] = gap

                        # Check gap constraints
                        gap_valid = True
                        if self.min_gap and gap < self.min_gap.total_seconds():
                            gap_valid = False
                        if self.max_gap and gap > self.max_gap.total_seconds():
                            gap_valid = False

                        result.at[current_idx, gap_valid_col] = gap_valid
        else:
            sorted_indices = result.sort_values(self.time_column).index

            for i in range(1, len(sorted_indices)):
                current_idx = sorted_indices[i]
                prev_idx = sorted_indices[i-1]

                current_time = result.at[current_idx, self.time_column]
                prev_time = result.at[prev_idx, self.time_column]

                if pd.notna(current_time) and pd.notna(prev_time):
                    gap = (current_time - prev_time).total_seconds()
                    result.at[current_idx, gap_col] = gap

                    # Check gap constraints
                    gap_valid = True
                    if self.min_gap and gap < self.min_gap.total_seconds():
                        gap_valid = False
                    if self.max_gap and gap > self.max_gap.total_seconds():
                        gap_valid = False

                    result.at[current_idx, gap_valid_col] = gap_valid

        return result

    def _reverse_transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Enforce time gap constraints by adjusting timestamps."""
        result = data.copy()

        gap_col = f"{self.time_column}_gap_seconds"
        gap_valid_col = f"{self.time_column}_gap_valid"

        if gap_valid_col not in result.columns:
            return result

        modifications = []

        # Process violations
        if self.groupby_columns:
            for group_key, group_data in result.groupby(self.groupby_columns):
                sorted_indices = group_data.sort_values(self.time_column).index
                self._fix_group_gaps(result, sorted_indices, modifications, group_key)
        else:
            sorted_indices = result.sort_values(self.time_column).index
            self._fix_group_gaps(result, sorted_indices, modifications, "global")

        # Clean up tracking columns
        for col in [gap_col, gap_valid_col]:
            if col in result.columns:
                result = result.drop(columns=[col])

        if modifications:
            self.logger.info(f"Time gap adjustments: {len(modifications)} modifications")

        return result

    def _fix_group_gaps(self, data: pd.DataFrame, sorted_indices: pd.Index,
                       modifications: List[str], group_name: str) -> None:
        """Fix time gaps within a group."""
        gap_valid_col = f"{self.time_column}_gap_valid"

        for i in range(1, len(sorted_indices)):
            current_idx = sorted_indices[i]

            if not data.at[current_idx, gap_valid_col]:
                prev_idx = sorted_indices[i-1]
                current_time = data.at[current_idx, self.time_column]
                prev_time = data.at[prev_idx, self.time_column]

                if pd.notna(current_time) and pd.notna(prev_time):
                    gap_seconds = (current_time - prev_time).total_seconds()

                    # Adjust timestamp to satisfy constraints
                    if self.min_gap and gap_seconds < self.min_gap.total_seconds():
                        # Increase gap to minimum
                        new_time = prev_time + self.min_gap
                        data.at[current_idx, self.time_column] = new_time
                        modifications.append(f"Group {group_name}: increased gap from {gap_seconds}s to {self.min_gap.total_seconds()}s")

                    elif self.max_gap and gap_seconds > self.max_gap.total_seconds():
                        # Decrease gap to maximum
                        new_time = prev_time + self.max_gap
                        data.at[current_idx, self.time_column] = new_time
                        modifications.append(f"Group {group_name}: decreased gap from {gap_seconds}s to {self.max_gap.total_seconds()}s")

    def _is_valid(self, data: pd.DataFrame) -> pd.Series:
        """Check if time gaps are within specified ranges."""
        result = pd.Series(True, index=data.index)

        # Convert time column to datetime
        time_data = pd.to_datetime(data[self.time_column], errors='coerce')

        if self.groupby_columns:
            for group_key, group_data in data.groupby(self.groupby_columns):
                group_indices = group_data.index
                group_times = time_data.loc[group_indices].sort_values()

                # Check gaps within group
                for i in range(1, len(group_times)):
                    current_time = group_times.iloc[i]
                    prev_time = group_times.iloc[i-1]

                    if pd.notna(current_time) and pd.notna(prev_time):
                        gap_seconds = (current_time - prev_time).total_seconds()

                        gap_valid = True
                        if self.min_gap and gap_seconds < self.min_gap.total_seconds():
                            gap_valid = False
                        if self.max_gap and gap_seconds > self.max_gap.total_seconds():
                            gap_valid = False

                        if not gap_valid:
                            current_idx = group_times.index[i]
                            result.at[current_idx] = False
        else:
            sorted_times = time_data.sort_values()

            for i in range(1, len(sorted_times)):
                current_time = sorted_times.iloc[i]
                prev_time = sorted_times.iloc[i-1]

                if pd.notna(current_time) and pd.notna(prev_time):
                    gap_seconds = (current_time - prev_time).total_seconds()

                    gap_valid = True
                    if self.min_gap and gap_seconds < self.min_gap.total_seconds():
                        gap_valid = False
                    if self.max_gap and gap_seconds > self.max_gap.total_seconds():
                        gap_valid = False

                    if not gap_valid:
                        current_idx = sorted_times.index[i]
                        result.at[current_idx] = False

        return result


class ChainedInequalityConstraint(BaseProgrammableConstraint):
    """Enforce chained inequalities across multiple columns: col1 <= col2 <= col3 <= ..."""

    def __init__(self, columns: List[str], strict: bool = False,
                 allow_equal: bool = True, epsilon: float = 1e-6):
        """Initialize chained inequality constraint.

        Args:
            columns: Ordered list of columns for inequality chain
            strict: Use strict inequalities (< instead of <=)
            allow_equal: Allow equal consecutive values
            epsilon: Small value for adjustments
        """
        super().__init__(
            columns=columns,
            constraint_name="CHAINED_INEQUALITY",
            chained_columns=columns,
            strict=strict,
            allow_equal=allow_equal,
            epsilon=epsilon
        )
        self.chained_columns = columns
        self.strict = strict
        self.allow_equal = allow_equal
        self.epsilon = epsilon

    def _fit(self, data: pd.DataFrame) -> None:
        """Fit by analyzing inequality patterns."""
        compliance_stats = []

        for _, row in data.iterrows():
            values = [row[col] for col in self.chained_columns if pd.notna(row[col])]

            if len(values) > 1:
                # Check if sequence is monotonic
                is_compliant = True
                for i in range(1, len(values)):
                    if self.strict:
                        if values[i] <= values[i-1]:
                            is_compliant = False
                            break
                    else:
                        if values[i] < values[i-1]:
                            is_compliant = False
                            break
                        elif not self.allow_equal and values[i] == values[i-1]:
                            is_compliant = False
                            break

                compliance_stats.append(1.0 if is_compliant else 0.0)

        self.inequality_stats = {
            "compliance_rate": np.mean(compliance_stats) if compliance_stats else 1.0,
            "rows_analyzed": len(compliance_stats)
        }

    def _transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Transform by adding inequality tracking."""
        result = data.copy()

        # Add compliance tracking
        compliance_col = "chained_inequality_valid"
        result[compliance_col] = True

        # Check each row
        for idx, row in result.iterrows():
            values = []
            for col in self.chained_columns:
                if pd.notna(row[col]):
                    values.append(row[col])

            if len(values) > 1:
                # Check compliance
                is_compliant = True
                for i in range(1, len(values)):
                    if self.strict:
                        if values[i] <= values[i-1]:
                            is_compliant = False
                            break
                    else:
                        if values[i] < values[i-1]:
                            is_compliant = False
                            break
                        elif not self.allow_equal and values[i] == values[i-1]:
                            is_compliant = False
                            break

                result.at[idx, compliance_col] = is_compliant

        return result

    def _reverse_transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """Enforce chained inequality by adjusting values."""
        result = data.copy()

        compliance_col = "chained_inequality_valid"

        if compliance_col not in result.columns:
            return result

        violations = result[result[compliance_col] == False]
        modifications = []

        for idx in violations.index:
            row_values = {}
            for col in self.chained_columns:
                if pd.notna(result.at[idx, col]):
                    row_values[col] = result.at[idx, col]

            if len(row_values) > 1:
                # Sort columns by their position in the chain
                sorted_cols = [col for col in self.chained_columns if col in row_values]

                # Adjust values to maintain order
                for i in range(1, len(sorted_cols)):
                    current_col = sorted_cols[i]
                    prev_col = sorted_cols[i-1]

                    current_val = result.at[idx, current_col]
                    prev_val = result.at[idx, prev_col]

                    # Adjust current value if needed
                    if self.strict:
                        if current_val <= prev_val:
                            new_val = prev_val + self.epsilon + abs(prev_val) * 1e-6
                            result.at[idx, current_col] = new_val
                            modifications.append(f"Row {idx}: {current_col} {current_val} → {new_val}")
                    else:
                        if current_val < prev_val:
                            new_val = prev_val
                            result.at[idx, current_col] = new_val
                            modifications.append(f"Row {idx}: {current_col} {current_val} → {new_val}")
                        elif not self.allow_equal and current_val == prev_val:
                            new_val = prev_val + self.epsilon
                            result.at[idx, current_col] = new_val
                            modifications.append(f"Row {idx}: {current_col} {current_val} → {new_val}")

        # Clean up tracking column
        result = result.drop(columns=[compliance_col])

        if modifications:
            self.logger.info(f"Chained inequality adjustments: {modifications}")

        return result

    def _is_valid(self, data: pd.DataFrame) -> pd.Series:
        """Check if chained inequality is satisfied."""
        result = pd.Series(True, index=data.index)

        for idx, row in data.iterrows():
            values = []
            for col in self.chained_columns:
                if pd.notna(row[col]):
                    values.append(row[col])

            if len(values) > 1:
                # Check compliance
                for i in range(1, len(values)):
                    if self.strict:
                        if values[i] <= values[i-1]:
                            result.at[idx] = False
                            break
                    else:
                        if values[i] < values[i-1]:
                            result.at[idx] = False
                            break
                        elif not self.allow_equal and values[i] == values[i-1]:
                            result.at[idx] = False
                            break

        return result