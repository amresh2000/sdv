"""CLI interface for SDV pipeline."""

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd
import typer
from rich.console import Console
from rich.table import Table

from .core.profiler import DataProfiler
from .core.llm_interface import BedrockLLMInterface
from .core.compiler import ConstraintCompiler
from .core.synthesizer import SDVSynthesizer
from .core.post_processor import PostProcessor
from .core.evaluator import ConstraintSatisfactionEvaluator
from .core.privacy import PrivacyEngine
from .core.drift_evaluator import DriftEvaluator
from .core.quality_gates import QualityGates
from .core.reporter import SyntheticDataReporter
from .utils.registry import ConstraintRegistry

app = typer.Typer(help="Bank-grade synthetic data generation pipeline")
console = Console()


def load_dataset(input_path: str) -> pd.DataFrame:
    """Load dataset from file.

    Args:
        input_path: Path to input file

    Returns:
        Loaded dataframe

    Raises:
        typer.Exit: If loading fails
    """
    try:
        path = Path(input_path)
        if not path.exists():
            console.print(f"[red]Error: Input file not found: {input_path}[/red]")
            raise typer.Exit(1)

        if path.suffix.lower() == '.csv':
            df = pd.read_csv(input_path)
        elif path.suffix.lower() in ['.parquet', '.pq']:
            df = pd.read_parquet(input_path)
        else:
            console.print(f"[red]Error: Unsupported file type: {path.suffix}[/red]")
            console.print("Supported formats: .csv, .parquet")
            raise typer.Exit(1)

        if df.empty:
            console.print(f"[red]Error: Dataset is empty[/red]")
            raise typer.Exit(1)

        return df

    except Exception as e:
        console.print(f"[red]Error loading dataset: {str(e)}[/red]")
        raise typer.Exit(1)


def create_output_directory(base_dir: str) -> Path:
    """Create timestamped output directory.

    Args:
        base_dir: Base output directory

    Returns:
        Path to created directory
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(base_dir) / f"run_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


@app.command()
def profile(
    input_path: str = typer.Argument(..., help="Path to input dataset"),
    output_dir: str = typer.Option("./artifacts", help="Output directory"),
    seed: int = typer.Option(42, help="Random seed for reproducibility"),
    max_llm_samples_per_col: int = typer.Option(5, help="Max samples per column for LLM"),
):
    """Profile dataset and generate profile.json."""
    console.print(f"[blue]Profiling dataset: {input_path}[/blue]")

    # Set random seed
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)

    # Load dataset
    df = load_dataset(input_path)
    console.print(f"Loaded dataset: {len(df)} rows, {len(df.columns)} columns")

    # Create profiler
    profiler = DataProfiler(max_samples_per_column=max_llm_samples_per_col)

    # Generate profile
    profile = profiler.profile_dataset(df)

    # Create output directory
    run_dir = create_output_directory(output_dir)

    # Write profile
    profile_path = run_dir / "profile.json"
    with open(profile_path, 'w') as f:
        json.dump(profile.dict(), f, indent=2, default=str)

    # Display summary
    table = Table(title="Column Summary")
    table.add_column("Column")
    table.add_column("Type")
    table.add_column("Unique")
    table.add_column("Null %")
    table.add_column("Semantic")

    for col in profile.columns:
        table.add_row(
            col.name,
            col.dtype,
            str(col.unique),
            f"{col.null_pct:.2%}",
            col.semantic or ""
        )

    console.print(table)
    console.print(f"[green]Profile written to: {profile_path}[/green]")


@app.command()
def dry_run(
    input_path: str = typer.Argument(..., help="Path to input dataset"),
    rules: str = typer.Option(..., help="Plain-English constraint rules"),
    output_dir: str = typer.Option("./artifacts", help="Output directory"),
    seed: int = typer.Option(42, help="Random seed for reproducibility"),
    max_llm_samples_per_col: int = typer.Option(5, help="Max samples per column for LLM"),
    bedrock_region: str = typer.Option("us-east-1", help="AWS Bedrock region"),
    bedrock_model_id: str = typer.Option(
        "anthropic.claude-3-5-sonnet-20240620-v1:0", help="Bedrock model ID"
    ),
    id_regex_hints: str = typer.Option("", help="Optional ID regex hints"),
):
    """Parse rules and validate (no synthesis)."""
    console.print(f"[blue]Dry run: {input_path}[/blue]")
    console.print(f"Rules: {rules}")

    # Set random seed
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)

    # Load dataset
    df = load_dataset(input_path)

    # Create profiler and LLM interface
    profiler = DataProfiler(max_samples_per_column=max_llm_samples_per_col)
    llm_interface = BedrockLLMInterface(
        region=bedrock_region,
        model_id=bedrock_model_id,
        max_samples_per_col=max_llm_samples_per_col
    )

    try:
        # Generate profile
        console.print("[yellow]Generating data profile...[/yellow]")
        profile = profiler.profile_dataset(df)

        # Get SDV metadata
        console.print("[yellow]Detecting SDV metadata...[/yellow]")
        sdv_metadata = profiler.get_sdv_metadata(df)

        # Generate constraints via LLM
        console.print("[yellow]Processing rules via LLM...[/yellow]")
        enhanced_metadata, constraint_spec = llm_interface.generate_constraints(
            profile, sdv_metadata, rules, id_regex_hints
        )

        # Create output directory
        run_dir = create_output_directory(output_dir)

        # Write artifacts
        profile_path = run_dir / "profile.json"
        with open(profile_path, 'w') as f:
            json.dump(profile.dict(), f, indent=2, default=str)

        metadata_path = run_dir / "EnhancedMetadata.json"
        with open(metadata_path, 'w') as f:
            json.dump(enhanced_metadata.dict(), f, indent=2)

        constraints_path = run_dir / "constraints.json"
        with open(constraints_path, 'w') as f:
            json.dump(constraint_spec.dict(), f, indent=2)

        # Display results
        console.print(f"[green]✓ Profile: {len(profile.columns)} columns analyzed[/green]")
        console.print(f"[green]✓ Enhanced metadata: {len(enhanced_metadata.columns)} columns[/green]")
        console.print(f"[green]✓ Constraints: {len(constraint_spec.constraints)} rules parsed[/green]")

        # Show constraint summary
        if constraint_spec.constraints:
            table = Table(title="Parsed Constraints")
            table.add_column("Name")
            table.add_column("Severity")
            table.add_column("Parameters")

            for constraint in constraint_spec.constraints:
                params_str = ", ".join(f"{k}={v}" for k, v in constraint.params.items())
                if len(params_str) > 50:
                    params_str = params_str[:47] + "..."

                table.add_row(
                    constraint.name,
                    constraint.severity or "HARD",
                    params_str
                )

            console.print(table)

        console.print(f"[green]Artifacts written to: {run_dir}[/green]")
        console.print("[blue]Dry run completed successfully![/blue]")

    except Exception as e:
        console.print(f"[red]Dry run failed: {str(e)}[/red]")
        raise typer.Exit(1)


@app.command()
def run(
    input_path: str = typer.Argument(..., help="Path to input dataset"),
    rules: str = typer.Option(..., help="Plain-English constraint rules"),
    output_dir: str = typer.Option("./artifacts", help="Output directory"),
    rows: str = typer.Option("match", help="Number of rows to generate (match|N)"),
    seed: int = typer.Option(42, help="Random seed for reproducibility"),
    max_llm_samples_per_col: int = typer.Option(5, help="Max samples per column for LLM"),
    bedrock_region: str = typer.Option("us-east-1", help="AWS Bedrock region"),
    bedrock_model_id: str = typer.Option(
        "anthropic.claude-3-5-sonnet-20240620-v1:0", help="Bedrock model ID"
    ),
    model: str = typer.Option("gaussian", help="Synthesis model: gaussian|ctgan"),
    interactive: bool = typer.Option(False, help="Allow tiny clarifications if LLM confidence low"),
    csr_threshold: float = typer.Option(0.995, help="CSR threshold for HARD constraints"),
    nn_min_distance: float = typer.Option(0.1, help="Minimum k-NN distance threshold for privacy"),
    drift_threshold: float = typer.Option(0.05, help="Maximum acceptable drift percentage"),
    privacy_strict: bool = typer.Option(True, help="Strict privacy validation mode"),
    generate_markdown: bool = typer.Option(True, help="Generate human-readable markdown report"),
    id_regex_hints: str = typer.Option("", help="Optional ID regex hints"),
):
    """Full synthesis pipeline with constraint enforcement."""
    console.print(f"[blue]Running synthesis pipeline: {input_path}[/blue]")
    console.print(f"Rules: {rules}")

    # Set random seed
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)

    # Load dataset
    df = load_dataset(input_path)
    console.print(f"Loaded dataset: {len(df)} rows, {len(df.columns)} columns")

    # Determine number of synthetic rows
    if rows == "match":
        num_rows = len(df)
    else:
        try:
            num_rows = int(rows)
        except ValueError:
            console.print(f"[red]Error: Invalid rows parameter '{rows}'. Use 'match' or integer.[/red]")
            raise typer.Exit(1)

    try:
        # Record start time for performance tracking
        import time
        start_time = time.time()

        # Phase 1: Profile and parse rules
        console.print("[yellow]1. Generating data profile...[/yellow]")
        profiler = DataProfiler(max_samples_per_column=max_llm_samples_per_col)
        profile = profiler.profile_dataset(df)

        console.print("[yellow]2. Detecting SDV metadata...[/yellow]")
        sdv_metadata = profiler.get_sdv_metadata(df)

        console.print("[yellow]3. Processing rules via LLM...[/yellow]")
        llm_interface = BedrockLLMInterface(
            region=bedrock_region,
            model_id=bedrock_model_id,
            max_samples_per_col=max_llm_samples_per_col,
            interactive=interactive
        )
        enhanced_metadata, constraint_spec = llm_interface.generate_constraints(
            profile, sdv_metadata, rules, id_regex_hints
        )

        # Phase 2: Compile and synthesize
        console.print("[yellow]4. Compiling constraints...[/yellow]")
        compiler = ConstraintCompiler()
        sdv_constraints, programmable_constraints, post_processing_actions = compiler.compile_constraints(constraint_spec)

        console.print(f"   SDV constraints: {len(sdv_constraints)}")
        console.print(f"   Programmable constraints: {len(programmable_constraints)}")
        console.print(f"   Post-processing actions: {len(post_processing_actions)}")

        console.print(f"[yellow]5. Training synthesis model ({model})...[/yellow]")
        synthesizer = SDVSynthesizer(seed=seed, model_type=model)
        synthesizer.train(df, enhanced_metadata, sdv_constraints, programmable_constraints)

        console.print(f"[yellow]6. Generating {num_rows} synthetic samples...[/yellow]")
        synthetic_df = synthesizer.sample(num_rows)

        if synthetic_df is None:
            raise ValueError("Synthesis failed - no data generated")

        console.print("[yellow]7. Applying constraint enforcement...[/yellow]")
        post_processor = PostProcessor(seed=seed)
        processed_df, processing_report = post_processor.process(synthetic_df, post_processing_actions)

        console.print(f"   Total repairs: {processing_report['total_repairs']}")

        console.print("[yellow]8. Evaluating constraint satisfaction...[/yellow]")
        evaluator = ConstraintSatisfactionEvaluator()
        evaluation_report = evaluator.evaluate_all_constraints(
            processed_df, post_processing_actions, csr_threshold
        )

        # Validate model selection
        if model not in ["gaussian", "ctgan"]:
            console.print(f"[red]Error: Invalid model '{model}'. Use 'gaussian' or 'ctgan'.[/red]")
            raise typer.Exit(1)

        # Phase 3: Quality validation
        console.print("[yellow]9. Validating privacy compliance...[/yellow]")
        privacy_engine = PrivacyEngine(min_nn_distance=nn_min_distance)

        # Extract faker providers for PII scanning
        faker_providers = {
            col.name: col.faker_provider
            for col in enhanced_metadata.columns
            if col.faker_provider
        }

        privacy_report = privacy_engine.validate_privacy(df, processed_df, faker_providers)
        console.print(f"   Privacy status: {'✓ PASS' if privacy_report['privacy_passed'] else '✗ FAIL'}")

        console.print("[yellow]10. Evaluating data drift...[/yellow]")
        drift_evaluator = DriftEvaluator(js_threshold=drift_threshold)
        drift_report = drift_evaluator.evaluate_drift(df, processed_df)
        console.print(f"   Drift status: {'✓ PASS' if not drift_report['drift_detected'] else '⚠ WARNING'}")

        console.print("[yellow]11. Running quality gates...[/yellow]")
        quality_gates = QualityGates(
            csr_threshold=csr_threshold,
            privacy_strict=privacy_strict,
            drift_threshold=drift_threshold
        )
        quality_gates_report = quality_gates.evaluate_all_gates(
            df, processed_df, evaluation_report, privacy_report, drift_report, processing_report
        )

        overall_passed = quality_gates_report["overall_passed"]
        console.print(f"   Quality gates: {quality_gates_report['overall_status']}")

        # Create output directory and write artifacts
        run_dir = create_output_directory(output_dir)

        console.print("[yellow]12. Generating comprehensive reports...[/yellow]")

        # Calculate execution time
        execution_time = time.time() - start_time

        # Initialize reporter
        reporter = SyntheticDataReporter(version="1.0.0")

        # Prepare input summary
        input_summary = {
            "rows": len(df),
            "columns": len(df.columns),
            "file_path": input_path,
            "file_size_mb": Path(input_path).stat().st_size / (1024 * 1024) if Path(input_path).exists() else 0.0
        }

        # Prepare artifacts paths
        synthetic_path = run_dir / "synthetic.csv"
        profile_path = run_dir / "profile.json"
        metadata_path = run_dir / "EnhancedMetadata.json"
        constraints_path = run_dir / "constraints.json"

        artifacts_paths = {
            "synthetic_data": str(synthetic_path),
            "profile": str(profile_path),
            "metadata": str(metadata_path),
            "constraints": str(constraints_path)
        }

        # Generate comprehensive run report
        run_report = reporter.generate_run_report(
            seed=seed,
            input_summary=input_summary,
            profile=profile,
            enhanced_metadata=enhanced_metadata,
            constraint_spec=constraint_spec,
            processing_report=processing_report,
            evaluation_report=evaluation_report,
            privacy_report=privacy_report,
            drift_report=drift_report,
            quality_gates_report=quality_gates_report,
            synthetic_df=processed_df,
            artifacts_paths=artifacts_paths,
            execution_time=execution_time,
            lane="complex"
        )

        console.print("[yellow]13. Writing artifacts...[/yellow]")

        # Write synthetic data
        processed_df.to_csv(synthetic_path, index=False)

        # Write all other artifacts
        with open(profile_path, 'w') as f:
            json.dump(profile.dict(), f, indent=2, default=str)

        with open(metadata_path, 'w') as f:
            json.dump(enhanced_metadata.dict(), f, indent=2)

        with open(constraints_path, 'w') as f:
            json.dump(constraint_spec.dict(), f, indent=2)

        # Write comprehensive run report
        report_path = run_dir / "run_report.json"
        reporter.write_run_report(run_report, report_path)

        # Generate markdown report if requested
        if generate_markdown:
            markdown_path = run_dir / "run_report.md"
            reporter.write_markdown_report(run_report, markdown_path)
            console.print(f"   Markdown report: {markdown_path}")

        # Display results
        overall_assessment = run_report["overall_assessment"]
        recommendation = overall_assessment["recommendation"]
        quality_score = overall_assessment["quality_score"]

        if recommendation == "APPROVED":
            console.print(f"[green]✓ Synthesis APPROVED![/green]")
            console.print(f"[green]✓ Quality Score: {quality_score}/100[/green]")
        elif recommendation == "APPROVED_WITH_MONITORING":
            console.print(f"[yellow]⚠ Synthesis APPROVED with monitoring required[/yellow]")
            console.print(f"[yellow]⚠ Quality Score: {quality_score}/100[/yellow]")
        else:
            console.print(f"[red]✗ Synthesis REJECTED[/red]")
            console.print(f"[red]✗ Quality Score: {quality_score}/100[/red]")

        console.print(f"[green]Synthetic data: {len(processed_df)} rows, {len(processed_df.columns)} columns[/green]")
        console.print(f"[green]Processing time: {execution_time:.1f} seconds[/green]")
        console.print(f"[green]All artifacts written to: {run_dir}[/green]")

        # Show quality gates summary
        gate_table = Table(title="Quality Gates Summary")
        gate_table.add_column("Gate")
        gate_table.add_column("Status")
        gate_table.add_column("Details")

        individual_gates = quality_gates_report.get("individual_gates", {})
        for gate_name, gate_result in individual_gates.items():
            gate_status = gate_result["status"]
            gate_message = gate_result["message"]
            gate_display_name = gate_name.replace("_", " ").title()

            if gate_status == "PASS":
                status_text = "[green]✓ PASS[/green]"
            elif gate_status == "WARNING":
                status_text = "[yellow]⚠ WARNING[/yellow]"
            else:
                status_text = "[red]✗ FAIL[/red]"

            gate_table.add_row(gate_display_name, status_text, gate_message[:80] + "..." if len(gate_message) > 80 else gate_message)

        console.print(gate_table)

        # Show constraint summary if needed
        if post_processing_actions and not overall_passed:
            constraint_table = Table(title="Failed Constraint Details")
            constraint_table.add_column("Constraint")
            constraint_table.add_column("Severity")
            constraint_table.add_column("CSR")
            constraint_table.add_column("Status")

            for constraint_key, result in evaluation_report["constraint_results"].items():
                if not result["passed"]:
                    constraint_table.add_row(
                        result["constraint_name"],
                        result["severity"],
                        f"{result['csr']:.3f}",
                        "[red]✗ FAIL[/red]"
                    )

            if constraint_table.rows:
                console.print(constraint_table)

        console.print("[blue]Bank-grade synthesis pipeline completed![/blue]")

    except Exception as e:
        console.print(f"[red]Synthesis failed: {str(e)}[/red]")
        raise typer.Exit(1)


@app.command()
def check(
    input_path: Optional[str] = typer.Argument(None, help="Path to input dataset (optional)"),
    constraints_path: Optional[str] = typer.Option(None, help="Path to constraints.json file to validate"),
):
    """Check registry and installation, optionally validate constraints against data."""
    if constraints_path and input_path:
        console.print(f"[blue]Validating constraints against dataset: {input_path}[/blue]")

        try:
            # Load dataset
            df = load_dataset(input_path)
            console.print(f"Loaded dataset: {len(df)} rows, {len(df.columns)} columns")

            # Load constraints
            if not Path(constraints_path).exists():
                console.print(f"[red]Error: Constraints file not found: {constraints_path}[/red]")
                raise typer.Exit(1)

            with open(constraints_path, 'r') as f:
                constraints_data = json.load(f)

            # Parse constraint spec
            from .models.constraints import ConstraintSpec
            try:
                constraint_spec = ConstraintSpec(**constraints_data)
                console.print(f"[green]✓ Constraints file valid: {len(constraint_spec.constraints)} constraints[/green]")
            except Exception as e:
                console.print(f"[red]✗ Invalid constraints file: {str(e)}[/red]")
                raise typer.Exit(1)

            # Validate constraints against registry
            registry = ConstraintRegistry()
            validation_errors = []

            for constraint in constraint_spec.constraints:
                try:
                    registry_entry = registry.get_constraint(constraint.name)
                    if not registry_entry:
                        validation_errors.append(f"Unknown constraint: {constraint.name}")
                        continue

                    # Validate parameters against schema
                    from jsonschema import validate as json_validate, ValidationError
                    try:
                        json_validate(constraint.params, registry_entry["param_schema"])
                    except ValidationError as ve:
                        validation_errors.append(f"Invalid params for {constraint.name}: {ve.message}")

                except Exception as e:
                    validation_errors.append(f"Error validating {constraint.name}: {str(e)}")

            if validation_errors:
                console.print("[red]✗ Constraint validation failed:[/red]")
                for error in validation_errors:
                    console.print(f"  - {error}")
                raise typer.Exit(1)
            else:
                console.print("[green]✓ All constraints valid against registry[/green]")

            # Check column references
            column_errors = []
            available_columns = set(df.columns)

            for constraint in constraint_spec.constraints:
                # Extract column references from params
                params = constraint.params
                columns_to_check = []

                # Common parameter names that reference columns
                for param_name in ['column', 'columns', 'low_column', 'high_column', 'sum_column', 'target_column', 'groupby_columns']:
                    if param_name in params:
                        value = params[param_name]
                        if isinstance(value, str):
                            columns_to_check.append(value)
                        elif isinstance(value, list):
                            columns_to_check.extend(value)

                # Check if columns exist
                for col in columns_to_check:
                    if col not in available_columns:
                        column_errors.append(f"Constraint {constraint.name} references missing column: {col}")

            if column_errors:
                console.print("[red]✗ Column reference validation failed:[/red]")
                for error in column_errors:
                    console.print(f"  - {error}")
                raise typer.Exit(1)
            else:
                console.print("[green]✓ All column references valid[/green]")

            console.print("[green]Constraint validation passed![/green]")

        except typer.Exit:
            raise
        except Exception as e:
            console.print(f"[red]Validation failed: {str(e)}[/red]")
            raise typer.Exit(1)
    else:
        console.print("[blue]Checking SDV pipeline installation...[/blue]")

        try:
            # Check registry
            registry = ConstraintRegistry()
            version = registry.get_version()
            constraints = registry.get_all_constraints()

            console.print(f"[green]✓ Registry version: {version}[/green]")
            console.print(f"[green]✓ Constraints loaded: {len(constraints)}[/green]")

            # Check AWS credentials
            import boto3
            from botocore.exceptions import NoCredentialsError
            try:
                client = boto3.client("bedrock-runtime", region_name="us-east-1")
                console.print("[green]✓ AWS credentials configured[/green]")
            except NoCredentialsError:
                console.print("[yellow]⚠ AWS credentials not found[/yellow]")
                console.print("Configure with: aws configure")

            # Check dependencies
            import sdv
            console.print(f"[green]✓ SDV version: {sdv.__version__}[/green]")

            console.print("[green]Installation check passed![/green]")

        except Exception as e:
            console.print(f"[red]Installation check failed: {str(e)}[/red]")
            raise typer.Exit(1)


@app.command()
def report(
    bundle_path: str = typer.Argument(..., help="Path to run bundle directory"),
    format: str = typer.Option("console", help="Output format: console|json|markdown"),
    output_file: Optional[str] = typer.Option(None, help="Output file path (for json/markdown formats)"),
):
    """Pretty-print a synthesis run bundle."""
    bundle_dir = Path(bundle_path)

    if not bundle_dir.exists() or not bundle_dir.is_dir():
        console.print(f"[red]Error: Bundle directory not found: {bundle_path}[/red]")
        raise typer.Exit(1)

    try:
        # Load run report
        report_path = bundle_dir / "run_report.json"
        if not report_path.exists():
            console.print(f"[red]Error: run_report.json not found in bundle[/red]")
            raise typer.Exit(1)

        with open(report_path, 'r') as f:
            run_report = json.load(f)

        if format == "console":
            # Display comprehensive console report
            console.print(f"[blue]Synthesis Run Report: {bundle_dir.name}[/blue]")
            console.print("")

            # Basic info
            console.print("[yellow]Basic Information[/yellow]")
            console.print(f"Version: {run_report.get('version', 'Unknown')}")
            console.print(f"Registry Version: {run_report.get('registry_version', 'Unknown')}")
            console.print(f"Seed: {run_report.get('seed', 'Unknown')}")
            console.print(f"Timestamp: {run_report.get('timestamp', 'Unknown')}")
            console.print(f"Execution Time: {run_report.get('execution_time_seconds', 0):.1f} seconds")
            console.print("")

            # Input summary
            input_summary = run_report.get('input_summary', {})
            console.print("[yellow]Input Data[/yellow]")
            console.print(f"Rows: {input_summary.get('rows', 'Unknown')}")
            console.print(f"Columns: {input_summary.get('columns', 'Unknown')}")
            console.print(f"File: {input_summary.get('file_path', 'Unknown')}")
            console.print(f"Size: {input_summary.get('file_size_mb', 0):.1f} MB")
            console.print("")

            # Constraints applied
            constraints_applied = run_report.get('constraints_applied', [])
            if constraints_applied:
                console.print("[yellow]Constraints Applied[/yellow]")
                constraint_table = Table()
                constraint_table.add_column("Name")
                constraint_table.add_column("Implementation")
                constraint_table.add_column("Stage")
                constraint_table.add_column("Severity")

                for constraint in constraints_applied:
                    constraint_table.add_row(
                        constraint.get('name', ''),
                        constraint.get('implementation', ''),
                        str(constraint.get('stage', '')),
                        constraint.get('severity', 'HARD')
                    )

                console.print(constraint_table)
                console.print("")

            # Quality assessment
            overall_assessment = run_report.get('overall_assessment', {})
            recommendation = overall_assessment.get('recommendation', 'UNKNOWN')
            quality_score = overall_assessment.get('quality_score', 0)

            console.print("[yellow]Quality Assessment[/yellow]")
            if recommendation == "APPROVED":
                console.print(f"[green]✓ Status: {recommendation}[/green]")
            elif recommendation == "APPROVED_WITH_MONITORING":
                console.print(f"[yellow]⚠ Status: {recommendation}[/yellow]")
            else:
                console.print(f"[red]✗ Status: {recommendation}[/red]")

            console.print(f"Quality Score: {quality_score}/100")
            console.print("")

            # Quality gates
            quality_gates_report = run_report.get('quality_gates_report', {})
            individual_gates = quality_gates_report.get('individual_gates', {})

            if individual_gates:
                console.print("[yellow]Quality Gates[/yellow]")
                gates_table = Table()
                gates_table.add_column("Gate")
                gates_table.add_column("Status")
                gates_table.add_column("Message")

                for gate_name, gate_result in individual_gates.items():
                    status = gate_result.get('status', 'UNKNOWN')
                    message = gate_result.get('message', '')

                    if status == "PASS":
                        status_display = "[green]✓ PASS[/green]"
                    elif status == "WARNING":
                        status_display = "[yellow]⚠ WARNING[/yellow]"
                    else:
                        status_display = "[red]✗ FAIL[/red]"

                    gates_table.add_row(
                        gate_name.replace('_', ' ').title(),
                        status_display,
                        message[:60] + "..." if len(message) > 60 else message
                    )

                console.print(gates_table)
                console.print("")

            # Constraint satisfaction
            evaluation_report = run_report.get('evaluation_report', {})
            constraint_results = evaluation_report.get('constraint_results', {})

            if constraint_results:
                console.print("[yellow]Constraint Satisfaction[/yellow]")
                csr_table = Table()
                csr_table.add_column("Constraint")
                csr_table.add_column("CSR")
                csr_table.add_column("Status")

                for constraint_key, result in constraint_results.items():
                    csr = result.get('csr', 0)
                    passed = result.get('passed', False)
                    constraint_name = result.get('constraint_name', constraint_key)

                    status_display = "[green]✓ PASS[/green]" if passed else "[red]✗ FAIL[/red]"

                    csr_table.add_row(
                        constraint_name,
                        f"{csr:.3f}",
                        status_display
                    )

                console.print(csr_table)
                console.print("")

            # Privacy and drift summary
            privacy_report = run_report.get('privacy_report', {})
            drift_report = run_report.get('drift_report', {})

            console.print("[yellow]Privacy & Drift Summary[/yellow]")
            console.print(f"Privacy Status: {'✓ PASS' if privacy_report.get('privacy_passed', False) else '✗ FAIL'}")
            console.print(f"Exact Duplicates: {privacy_report.get('exact_duplicates_count', 0)}")
            console.print(f"Drift Detected: {'Yes' if drift_report.get('drift_detected', False) else 'No'}")

            # Synthetic data info
            synthetic_summary = run_report.get('synthetic_summary', {})
            console.print("")
            console.print("[yellow]Synthetic Data[/yellow]")
            console.print(f"Rows Generated: {synthetic_summary.get('rows', 'Unknown')}")
            console.print(f"Columns: {synthetic_summary.get('columns', 'Unknown')}")

        elif format == "json":
            # Output raw JSON
            output_content = json.dumps(run_report, indent=2, default=str)

            if output_file:
                with open(output_file, 'w') as f:
                    f.write(output_content)
                console.print(f"[green]JSON report written to: {output_file}[/green]")
            else:
                console.print(output_content)

        elif format == "markdown":
            # Generate markdown report
            from .core.reporter import SyntheticDataReporter
            reporter = SyntheticDataReporter(version=run_report.get('version', '1.0.0'))

            if output_file:
                markdown_path = Path(output_file)
                reporter.write_markdown_report(run_report, markdown_path)
                console.print(f"[green]Markdown report written to: {output_file}[/green]")
            else:
                # Generate markdown and print to console
                markdown_content = reporter._generate_markdown_content(run_report)
                console.print(markdown_content)

        else:
            console.print(f"[red]Error: Unsupported format '{format}'. Use: console|json|markdown[/red]")
            raise typer.Exit(1)

    except Exception as e:
        console.print(f"[red]Failed to generate report: {str(e)}[/red]")
        raise typer.Exit(1)


if __name__ == "__main__":
    app()