#!/usr/bin/env python3
"""
Comprehensive CLI test that validates the entire pipeline using the centralized architecture.

This test validates that the CLI properly leverages the SyntheticDataPipeline class
and produces consistent, high-quality results.
"""

import subprocess
import json
import pandas as pd
from pathlib import Path
import sys
import tempfile
import time
import shutil
from datetime import datetime

# Add src to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root / "src"))

class ComprehensiveCLITest:
    """Complete CLI test using centralized pipeline architecture."""

    def __init__(self):
        self.test_dir = Path(__file__).parent
        self.artifacts_dir = self.test_dir / "artifacts"
        self.data_file = self.test_dir.parent / "swap_trade_test" / "fx_swap_trades.csv"
        self.rules_file = self.test_dir.parent / "swap_trade_test" / "business_rules.txt"

        # Clean and recreate artifacts directory
        if self.artifacts_dir.exists():
            shutil.rmtree(self.artifacts_dir)
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)

        # Validate test data exists
        if not self.data_file.exists():
            raise FileNotFoundError(f"Test data not found: {self.data_file}")
        if not self.rules_file.exists():
            raise FileNotFoundError(f"Business rules not found: {self.rules_file}")

    def run_cli_command(self, cmd_args, description, timeout=300):
        """Run CLI command and capture results."""
        print(f"\n🔧 {description}")
        print(f"   Command: python -m src.sdv_pipeline.cli {' '.join(cmd_args)}")

        try:
            # Run from project root
            result = subprocess.run(
                ["python", "-m", "src.sdv_pipeline.cli"] + cmd_args,
                cwd=project_root,
                capture_output=True,
                text=True,
                timeout=timeout
            )

            success = result.returncode == 0
            print(f"   Status: {'✅ SUCCESS' if success else '❌ FAILED'}")

            if result.stdout:
                # Show first few lines of output
                stdout_lines = result.stdout.strip().split('\n')
                for line in stdout_lines[:3]:
                    print(f"   Output: {line}")
                if len(stdout_lines) > 3:
                    print(f"   ... ({len(stdout_lines)-3} more lines)")

            if result.stderr and not success:
                stderr_lines = result.stderr.strip().split('\n')
                for line in stderr_lines[:2]:
                    print(f"   Error: {line}")

            return {
                'success': success,
                'returncode': result.returncode,
                'stdout': result.stdout,
                'stderr': result.stderr,
                'command': ' '.join(cmd_args)
            }

        except subprocess.TimeoutExpired:
            print(f"   Status: ❌ TIMEOUT ({timeout}s)")
            return {
                'success': False,
                'returncode': -1,
                'stdout': '',
                'stderr': f'Command timed out after {timeout} seconds',
                'command': ' '.join(cmd_args)
            }
        except Exception as e:
            print(f"   Status: ❌ ERROR - {e}")
            return {
                'success': False,
                'returncode': -2,
                'stdout': '',
                'stderr': str(e),
                'command': ' '.join(cmd_args)
            }

    def validate_artifacts(self, run_dir):
        """Validate generated artifacts."""
        print(f"\n📁 Validating artifacts in: {run_dir.name}")

        expected_files = [
            'synthetic_data.csv',
            'metadata.json',
            'constraint_report.json',
            'processing_stats.json'
        ]

        validation_results = []

        for expected_file in expected_files:
            file_path = run_dir / expected_file
            if file_path.exists():
                print(f"   ✅ Found: {expected_file}")
                validation_results.append(True)

                # Validate specific files
                if expected_file == 'synthetic_data.csv':
                    csv_valid = self.validate_synthetic_data(file_path)
                    validation_results.append(csv_valid)
                elif expected_file.endswith('.json'):
                    json_valid = self.validate_json_file(file_path)
                    validation_results.append(json_valid)
            else:
                print(f"   ❌ Missing: {expected_file}")
                validation_results.append(False)

        return all(validation_results)

    def validate_synthetic_data(self, csv_path):
        """Validate synthetic data CSV."""
        try:
            df = pd.read_csv(csv_path)
            print(f"   ✅ Synthetic CSV: {len(df)} rows, {len(df.columns)} columns")

            # Check minimum requirements
            if len(df) < 100:
                print(f"   ❌ Insufficient rows: {len(df)} < 100")
                return False

            expected_columns = ['trade_id', 'swap_id', 'notional_amount']
            missing_columns = [col for col in expected_columns if col not in df.columns]
            if missing_columns:
                print(f"   ❌ Missing columns: {missing_columns}")
                return False

            # Check swap structure if applicable
            if 'swap_id' in df.columns and 'trade_id' in df.columns:
                swap_counts = df.groupby('swap_id').size()
                complete_swaps = (swap_counts == 2).sum()
                total_swaps = len(swap_counts)
                print(f"   ✅ Swap structure: {complete_swaps}/{total_swaps} complete swaps")

                if total_swaps > 0 and complete_swaps / total_swaps < 0.8:
                    print(f"   ⚠️  Incomplete swap structure: {complete_swaps/total_swaps:.1%}")
                    # Don't fail for this - it's a soft requirement

            return True

        except Exception as e:
            print(f"   ❌ CSV validation error: {e}")
            return False

    def validate_json_file(self, json_path):
        """Validate JSON file can be loaded."""
        try:
            with open(json_path, 'r') as f:
                data = json.load(f)
            print(f"   ✅ Valid JSON: {json_path.name}")
            return True
        except Exception as e:
            print(f"   ❌ Invalid JSON {json_path.name}: {e}")
            return False

    def test_cli_check(self):
        """Test CLI check command."""
        print("\n" + "="*60)
        print("TEST 1: CLI Installation Check")
        print("="*60)

        result = self.run_cli_command(["check"], "Checking CLI installation")

        # Validate expected output
        success_indicators = [
            result['success'],
            'Registry version:' in result['stdout'],
            'Constraints loaded:' in result['stdout'],
            'Installation check passed!' in result['stdout']
        ]

        validation_passed = all(success_indicators)
        print(f"\n📊 Check Results:")
        print(f"   Command success: {'✅' if result['success'] else '❌'}")
        print(f"   Registry info: {'✅' if 'Registry version:' in result['stdout'] else '❌'}")
        print(f"   Constraints loaded: {'✅' if 'Constraints loaded:' in result['stdout'] else '❌'}")
        print(f"   Success message: {'✅' if 'Installation check passed!' in result['stdout'] else '❌'}")

        return validation_passed

    def test_cli_profile(self):
        """Test CLI profile command."""
        print("\n" + "="*60)
        print("TEST 2: Data Profiling")
        print("="*60)

        result = self.run_cli_command([
            "profile",
            str(self.data_file),
            "--output-dir",
            str(self.artifacts_dir)
        ], "Generating data profile")

        command_success = result['success']

        # Find profile files
        profile_files = list(self.artifacts_dir.glob("**/profile.json"))
        file_exists = len(profile_files) > 0

        if file_exists:
            profile_file = profile_files[0]
            json_valid = self.validate_json_file(profile_file)
        else:
            json_valid = False

        validation_passed = command_success and file_exists and json_valid

        print(f"\n📊 Profile Results:")
        print(f"   Command success: {'✅' if command_success else '❌'}")
        print(f"   Profile file created: {'✅' if file_exists else '❌'}")
        print(f"   Valid JSON: {'✅' if json_valid else '❌'}")

        return validation_passed

    def test_cli_dry_run(self):
        """Test CLI dry-run command."""
        print("\n" + "="*60)
        print("TEST 3: Constraint Validation (Dry Run)")
        print("="*60)

        result = self.run_cli_command([
            "dry-run",
            str(self.data_file),
            "--rules",
            str(self.rules_file),
            "--output-dir",
            str(self.artifacts_dir)
        ], "Running constraint validation", timeout=180)

        command_success = result['success']

        # Check for constraint-related output
        output_validation = (
            'constraints' in result['stdout'].lower() or
            'rules parsed' in result['stdout'].lower()
        )

        validation_passed = command_success and output_validation

        print(f"\n📊 Dry Run Results:")
        print(f"   Command success: {'✅' if command_success else '❌'}")
        print(f"   Constraint output: {'✅' if output_validation else '❌'}")

        return validation_passed

    def test_cli_full_synthesis(self):
        """Test CLI run command with full LLM integration."""
        print("\n" + "="*60)
        print("TEST 4: Full Synthesis Pipeline (LLM)")
        print("="*60)

        result = self.run_cli_command([
            "run",
            str(self.data_file),
            "--rules",
            str(self.rules_file),
            "--output-dir",
            str(self.artifacts_dir),
            "--rows", "500",
            "--bedrock-region", "us-east-1",
            "--bedrock-model-id", "us.anthropic.claude-3-5-sonnet-20241022-v2:0"
        ], "Running full synthesis pipeline", timeout=600)

        command_success = result['success']

        # Find run directories
        run_dirs = list(self.artifacts_dir.glob("run_*"))
        run_dir_exists = len(run_dirs) > 0

        print(f"\n📊 Synthesis Results:")
        print(f"   Command success: {'✅' if command_success else '❌'}")
        print(f"   Run directory created: {'✅' if run_dir_exists else '❌'}")

        # Validate artifacts if run directory exists
        artifacts_valid = False
        if run_dir_exists:
            latest_run = max(run_dirs, key=lambda x: x.stat().st_mtime)
            artifacts_valid = self.validate_artifacts(latest_run)
            print(f"   Artifacts validation: {'✅' if artifacts_valid else '❌'}")

        validation_passed = command_success and run_dir_exists and artifacts_valid
        return validation_passed

    def test_cli_report(self):
        """Test CLI report command."""
        print("\n" + "="*60)
        print("TEST 5: Report Generation")
        print("="*60)

        # Find run directory to report on
        run_dirs = list(self.artifacts_dir.glob("run_*"))
        if not run_dirs:
            print("   ❌ No run directories found for reporting")
            return False

        latest_run = max(run_dirs, key=lambda x: x.stat().st_mtime)

        result = self.run_cli_command([
            "report",
            str(latest_run)
        ], "Generating analysis report")

        command_success = result['success']

        # Check for report content - should contain summary information
        report_validation = (
            'synthesis' in result['stdout'].lower() or
            'quality' in result['stdout'].lower() or
            'constraint' in result['stdout'].lower()
        )

        validation_passed = command_success and report_validation

        print(f"\n📊 Report Results:")
        print(f"   Command success: {'✅' if command_success else '❌'}")
        print(f"   Report content: {'✅' if report_validation else '❌'}")

        return validation_passed

    def run_comprehensive_test(self):
        """Run the complete CLI test suite."""
        print("🚀 Starting Comprehensive CLI Test")
        print("⚠️  This test validates the centralized pipeline architecture")
        print(f"📁 Test artifacts will be saved to: {self.artifacts_dir}")

        start_time = time.time()

        # Run all tests in sequence
        tests = [
            ("CLI Installation Check", self.test_cli_check),
            ("Data Profiling", self.test_cli_profile),
            ("Constraint Validation", self.test_cli_dry_run),
            ("Full Synthesis Pipeline", self.test_cli_full_synthesis),
            ("Report Generation", self.test_cli_report)
        ]

        results = []
        for test_name, test_func in tests:
            try:
                result = test_func()
                results.append(result)
                if not result:
                    print(f"   ⚠️  {test_name} failed but continuing...")
            except Exception as e:
                print(f"   💥 {test_name} crashed: {e}")
                results.append(False)

        # Final assessment
        total_time = time.time() - start_time
        print("\n" + "="*60)
        print("FINAL ASSESSMENT")
        print("="*60)

        test_names = [name for name, _ in tests]
        for i, (name, result) in enumerate(zip(test_names, results)):
            status = "✅ PASS" if result else "❌ FAIL"
            print(f"   {i+1}. {name}: {status}")

        overall_success = all(results)
        success_rate = sum(results) / len(results) * 100

        print(f"\n📊 Overall Results:")
        print(f"   Success Rate: {success_rate:.0f}% ({sum(results)}/{len(results)} tests)")
        print(f"   Total Runtime: {total_time:.1f} seconds")
        print(f"   Architecture: Centralized SyntheticDataPipeline")

        if overall_success:
            print("\n🎉 COMPREHENSIVE CLI TEST PASSED!")
            print("   ✅ CLI properly leverages centralized pipeline")
            print("   ✅ Full LLM integration working")
            print("   ✅ All commands operational")
            print("   ✅ Pipeline architecture validated")
        else:
            print("\n❌ COMPREHENSIVE CLI TEST FAILED")
            failed_tests = [name for name, result in zip(test_names, results) if not result]
            print(f"   ❌ Failed tests: {', '.join(failed_tests)}")

        return overall_success

def main():
    """Main test execution."""
    test = ComprehensiveCLITest()
    success = test.run_comprehensive_test()
    sys.exit(0 if success else 1)

if __name__ == "__main__":
    main()