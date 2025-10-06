"""Golden banking datasets for comprehensive testing."""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Any
import json


class BankingGoldenDatasets:
    """Banking-specific golden datasets for constraint testing."""

    def __init__(self, seed: int = 42):
        """Initialize golden datasets.

        Args:
            seed: Random seed for reproducible datasets
        """
        self.seed = seed
        np.random.seed(seed)

    def create_customer_transactions(self, num_customers: int = 100, num_transactions: int = 1000) -> pd.DataFrame:
        """Create customer transactions dataset with complex banking constraints.

        Args:
            num_customers: Number of unique customers
            num_transactions: Number of transactions

        Returns:
            DataFrame with customer transaction data
        """
        np.random.seed(self.seed)

        # Generate customer data
        customers = []
        for i in range(num_customers):
            customers.append({
                'customer_id': f'CUST_{i:06d}',
                'customer_type': np.random.choice(['PERSONAL', 'BUSINESS', 'CORPORATE'], p=[0.7, 0.2, 0.1]),
                'risk_category': np.random.choice(['LOW', 'MEDIUM', 'HIGH'], p=[0.6, 0.3, 0.1]),
                'account_opening_date': datetime(2020, 1, 1) + timedelta(days=np.random.randint(0, 1000)),
                'credit_limit': np.random.choice([5000, 10000, 25000, 50000, 100000])
            })

        # Generate transactions
        transactions = []
        for i in range(num_transactions):
            customer = np.random.choice(customers)

            # Transaction amounts depend on customer type and risk
            if customer['customer_type'] == 'PERSONAL':
                amount_range = (10, 5000) if customer['risk_category'] == 'LOW' else (10, 15000)
            elif customer['customer_type'] == 'BUSINESS':
                amount_range = (100, 50000) if customer['risk_category'] == 'LOW' else (100, 100000)
            else:  # CORPORATE
                amount_range = (1000, 500000)

            transaction_amount = np.random.uniform(*amount_range)

            # Transaction types with constraints
            transaction_types = ['DEBIT', 'CREDIT', 'TRANSFER', 'ATM_WITHDRAWAL', 'PAYMENT']
            transaction_type = np.random.choice(transaction_types)

            # Channel constraints
            if transaction_type == 'ATM_WITHDRAWAL':
                channel = 'ATM'
                transaction_amount = min(transaction_amount, 1000)  # ATM limit
            elif transaction_type == 'TRANSFER' and transaction_amount > 10000:
                channel = 'BRANCH'  # Large transfers must be done in branch
            else:
                channel = np.random.choice(['ONLINE', 'MOBILE', 'BRANCH', 'ATM'], p=[0.4, 0.3, 0.2, 0.1])

            # Status constraints
            if transaction_amount > customer['credit_limit'] * 0.8:
                status = np.random.choice(['PENDING', 'REJECTED'], p=[0.3, 0.7])
            else:
                status = np.random.choice(['COMPLETED', 'PENDING', 'FAILED'], p=[0.85, 0.1, 0.05])

            transaction_date = customer['account_opening_date'] + timedelta(
                days=np.random.randint(0, (datetime.now() - customer['account_opening_date']).days + 1)
            )

            transactions.append({
                'transaction_id': f'TXN_{i:08d}',
                'customer_id': customer['customer_id'],
                'customer_type': customer['customer_type'],
                'risk_category': customer['risk_category'],
                'transaction_type': transaction_type,
                'transaction_amount': round(transaction_amount, 2),
                'channel': channel,
                'status': status,
                'transaction_date': transaction_date,
                'processing_date': transaction_date + timedelta(hours=np.random.randint(0, 48)),
                'merchant_category': np.random.choice(['RETAIL', 'GROCERY', 'GAS', 'RESTAURANT', 'HEALTHCARE', 'OTHER']),
                'is_international': np.random.choice([True, False], p=[0.1, 0.9]),
                'fee_amount': max(0, np.random.normal(2.5, 1.0)) if transaction_type in ['ATM_WITHDRAWAL', 'TRANSFER'] else 0,
                'credit_limit': customer['credit_limit'],
                'account_opening_date': customer['account_opening_date']
            })

        df = pd.DataFrame(transactions)

        # Add constraint validation columns
        df['is_valid_amount'] = (df['transaction_amount'] > 0) & (df['transaction_amount'] <= df['credit_limit'])
        df['is_date_valid'] = df['transaction_date'] >= df['account_opening_date']
        df['processing_delay_hours'] = (df['processing_date'] - df['transaction_date']).dt.total_seconds() / 3600

        return df

    def create_loan_portfolio(self, num_loans: int = 500) -> pd.DataFrame:
        """Create loan portfolio with hierarchical and temporal constraints.

        Args:
            num_loans: Number of loans

        Returns:
            DataFrame with loan data
        """
        np.random.seed(self.seed)

        loans = []
        loan_officers = [f'LO_{i:03d}' for i in range(20)]
        branches = [f'BR_{i:03d}' for i in range(10)]

        for i in range(num_loans):
            loan_type = np.random.choice(['PERSONAL', 'MORTGAGE', 'AUTO', 'BUSINESS'])

            # Loan amounts based on type
            if loan_type == 'PERSONAL':
                loan_amount = np.random.uniform(5000, 100000)
                term_months = np.random.choice([12, 24, 36, 48, 60])
            elif loan_type == 'MORTGAGE':
                loan_amount = np.random.uniform(200000, 2000000)
                term_months = np.random.choice([240, 300, 360])  # 20, 25, 30 years
            elif loan_type == 'AUTO':
                loan_amount = np.random.uniform(15000, 80000)
                term_months = np.random.choice([36, 48, 60, 72])
            else:  # BUSINESS
                loan_amount = np.random.uniform(50000, 5000000)
                term_months = np.random.choice([60, 84, 120, 240])

            # Interest rates based on risk and type
            base_rate = {
                'PERSONAL': 8.5,
                'MORTGAGE': 3.5,
                'AUTO': 5.5,
                'BUSINESS': 6.5
            }[loan_type]

            risk_adjustment = np.random.uniform(-1.0, 3.0)
            interest_rate = base_rate + risk_adjustment

            origination_date = datetime(2020, 1, 1) + timedelta(days=np.random.randint(0, 1200))
            maturity_date = origination_date + timedelta(days=term_months * 30)

            # Monthly payment calculation
            monthly_rate = interest_rate / 100 / 12
            monthly_payment = loan_amount * (monthly_rate * (1 + monthly_rate)**term_months) / ((1 + monthly_rate)**term_months - 1)

            # Current balance (with some payments made)
            months_elapsed = min(term_months, (datetime.now() - origination_date).days // 30)
            current_balance = loan_amount * ((1 + monthly_rate)**(term_months) - (1 + monthly_rate)**(months_elapsed)) / ((1 + monthly_rate)**(term_months) - 1)
            current_balance = max(0, current_balance)

            # Status based on performance
            if months_elapsed >= term_months:
                status = 'CLOSED'
            elif current_balance <= loan_amount * 0.05:
                status = np.random.choice(['CURRENT', 'CLOSED'], p=[0.2, 0.8])
            else:
                status = np.random.choice(['CURRENT', 'DELINQUENT', 'DEFAULT'], p=[0.85, 0.12, 0.03])

            loans.append({
                'loan_id': f'LOAN_{i:06d}',
                'customer_id': f'CUST_{np.random.randint(0, 500):06d}',
                'loan_type': loan_type,
                'loan_amount': round(loan_amount, 2),
                'interest_rate': round(interest_rate, 3),
                'term_months': term_months,
                'monthly_payment': round(monthly_payment, 2),
                'origination_date': origination_date,
                'maturity_date': maturity_date,
                'current_balance': round(current_balance, 2) if current_balance > 0 else 0,
                'status': status,
                'loan_officer_id': np.random.choice(loan_officers),
                'branch_id': np.random.choice(branches),
                'ltv_ratio': round(np.random.uniform(0.6, 0.95), 3) if loan_type in ['MORTGAGE', 'AUTO'] else None,
                'collateral_value': round(loan_amount / np.random.uniform(0.6, 0.95), 2) if loan_type in ['MORTGAGE', 'AUTO'] else None,
                'credit_score': np.random.randint(300, 850),
                'debt_to_income': round(np.random.uniform(0.1, 0.5), 3),
                'payment_frequency': np.random.choice(['MONTHLY', 'BI_WEEKLY'], p=[0.8, 0.2])
            })

        df = pd.DataFrame(loans)

        # Add constraint validation columns
        df['is_amount_positive'] = df['loan_amount'] > 0
        df['is_rate_reasonable'] = (df['interest_rate'] > 0) & (df['interest_rate'] < 30)
        df['is_term_valid'] = df['term_months'] > 0
        df['is_balance_valid'] = (df['current_balance'] >= 0) & (df['current_balance'] <= df['loan_amount'])
        df['is_date_sequence_valid'] = df['maturity_date'] > df['origination_date']

        return df

    def create_account_hierarchy(self, num_accounts: int = 200) -> pd.DataFrame:
        """Create account hierarchy with parent-child relationships.

        Args:
            num_accounts: Number of accounts

        Returns:
            DataFrame with hierarchical account structure
        """
        np.random.seed(self.seed)

        accounts = []

        # Create root accounts (no parent)
        root_accounts = []
        for i in range(10):
            account_id = f'ACC_{i:06d}'
            root_accounts.append({
                'account_id': account_id,
                'parent_account_id': None,
                'account_type': 'MASTER',
                'account_name': f'Master Account {i+1}',
                'level': 0,
                'balance': np.random.uniform(1000000, 10000000),
                'is_active': True,
                'creation_date': datetime(2015, 1, 1) + timedelta(days=np.random.randint(0, 365))
            })
            accounts.extend(root_accounts)

        # Create child accounts
        current_id = 10
        for level in range(1, 4):  # 3 levels deep
            parents_at_level = [acc for acc in accounts if acc['level'] == level - 1 and acc['is_active']]

            for parent in parents_at_level:
                num_children = np.random.randint(0, 5)  # 0-4 children per parent

                for child_idx in range(num_children):
                    if current_id >= num_accounts:
                        break

                    account_id = f'ACC_{current_id:06d}'

                    # Child balance should be less than parent
                    max_balance = parent['balance'] * 0.3
                    balance = np.random.uniform(1000, max_balance)

                    # Account type based on level
                    if level == 1:
                        account_type = np.random.choice(['DIVISION', 'DEPARTMENT'])
                    elif level == 2:
                        account_type = np.random.choice(['PROJECT', 'COST_CENTER'])
                    else:
                        account_type = 'SUB_ACCOUNT'

                    accounts.append({
                        'account_id': account_id,
                        'parent_account_id': parent['account_id'],
                        'account_type': account_type,
                        'account_name': f'{account_type.title()} {current_id}',
                        'level': level,
                        'balance': round(balance, 2),
                        'is_active': np.random.choice([True, False], p=[0.9, 0.1]),
                        'creation_date': parent['creation_date'] + timedelta(days=np.random.randint(1, 365))
                    })

                    current_id += 1

                if current_id >= num_accounts:
                    break

            if current_id >= num_accounts:
                break

        df = pd.DataFrame(accounts)

        # Add hierarchy validation columns
        df['has_valid_parent'] = df.apply(lambda row:
            row['parent_account_id'] is None or
            row['parent_account_id'] in df['account_id'].values, axis=1)

        df['depth_valid'] = df['level'] <= 3
        df['creation_after_parent'] = df.apply(lambda row:
            row['parent_account_id'] is None or
            row['creation_date'] >= df[df['account_id'] == row['parent_account_id']]['creation_date'].iloc[0]
            if len(df[df['account_id'] == row['parent_account_id']]) > 0 else True, axis=1)

        return df

    def create_risk_monitoring(self, num_records: int = 300) -> pd.DataFrame:
        """Create risk monitoring dataset with global constraints.

        Args:
            num_records: Number of risk records

        Returns:
            DataFrame with risk monitoring data
        """
        np.random.seed(self.seed)

        records = []
        portfolios = ['RETAIL', 'CORPORATE', 'SME', 'INVESTMENT']
        risk_types = ['CREDIT', 'MARKET', 'OPERATIONAL', 'LIQUIDITY']

        for i in range(num_records):
            portfolio = np.random.choice(portfolios)
            risk_type = np.random.choice(risk_types)

            # Risk limits based on portfolio and type
            if portfolio == 'RETAIL':
                risk_limit = np.random.uniform(1000000, 10000000)
            elif portfolio == 'CORPORATE':
                risk_limit = np.random.uniform(10000000, 100000000)
            elif portfolio == 'SME':
                risk_limit = np.random.uniform(5000000, 50000000)
            else:  # INVESTMENT
                risk_limit = np.random.uniform(50000000, 500000000)

            # Current exposure as percentage of limit
            utilization = np.random.beta(2, 5)  # Skewed towards lower utilization
            current_exposure = risk_limit * utilization

            # Risk rating
            if utilization < 0.5:
                risk_rating = np.random.choice(['A', 'B'], p=[0.7, 0.3])
            elif utilization < 0.8:
                risk_rating = np.random.choice(['B', 'C'], p=[0.4, 0.6])
            else:
                risk_rating = np.random.choice(['C', 'D'], p=[0.5, 0.5])

            # Monitoring frequency based on risk
            if risk_rating in ['A', 'B']:
                monitoring_frequency = np.random.choice(['MONTHLY', 'QUARTERLY'])
            else:
                monitoring_frequency = np.random.choice(['DAILY', 'WEEKLY'])

            records.append({
                'risk_id': f'RISK_{i:06d}',
                'portfolio': portfolio,
                'risk_type': risk_type,
                'risk_limit': round(risk_limit, 2),
                'current_exposure': round(current_exposure, 2),
                'utilization_pct': round(utilization * 100, 2),
                'risk_rating': risk_rating,
                'monitoring_frequency': monitoring_frequency,
                'last_review_date': datetime(2023, 1, 1) + timedelta(days=np.random.randint(0, 365)),
                'next_review_date': datetime(2023, 1, 1) + timedelta(days=np.random.randint(366, 730)),
                'breach_count_ytd': np.random.poisson(0.5 if risk_rating in ['A', 'B'] else 2),
                'var_1_day': round(current_exposure * np.random.uniform(0.01, 0.05), 2),
                'var_10_day': round(current_exposure * np.random.uniform(0.03, 0.15), 2),
                'stress_test_result': np.random.choice(['PASS', 'FAIL'], p=[0.85, 0.15])
            })

        df = pd.DataFrame(records)

        # Add global constraint validation columns
        df['exposure_within_limit'] = df['current_exposure'] <= df['risk_limit']
        df['var_progression_valid'] = df['var_10_day'] >= df['var_1_day']
        df['review_sequence_valid'] = df['next_review_date'] > df['last_review_date']
        df['utilization_calc_valid'] = np.abs(df['utilization_pct'] - (df['current_exposure'] / df['risk_limit'] * 100)) < 0.1

        return df

    def get_constraint_test_cases(self) -> Dict[str, List[Dict[str, Any]]]:
        """Get constraint test cases for each dataset.

        Returns:
            Dictionary mapping dataset names to constraint test cases
        """
        return {
            'customer_transactions': [
                {
                    'constraint_name': 'INEQUALITY',
                    'params': {'low': 'transaction_date', 'high': 'processing_date'},
                    'expected_violations': 0,
                    'description': 'Transaction date should be before or equal to processing date'
                },
                {
                    'constraint_name': 'SIGN_CONSTRAINT',
                    'params': {'column': 'transaction_amount', 'sign': 'pos'},
                    'expected_violations': 0,
                    'description': 'Transaction amounts should be positive'
                },
                {
                    'constraint_name': 'GLOBAL_PROPORTION_HARD',
                    'params': {
                        'column': 'customer_type',
                        'proportions': {'PERSONAL': 0.7, 'BUSINESS': 0.2, 'CORPORATE': 0.1}
                    },
                    'tolerance': 0.05,
                    'description': 'Customer type distribution should match expected proportions'
                }
            ],
            'loan_portfolio': [
                {
                    'constraint_name': 'RANGE_CONST',
                    'params': {'column': 'interest_rate', 'min': 0, 'max': 30},
                    'expected_violations': 0,
                    'description': 'Interest rates should be between 0% and 30%'
                },
                {
                    'constraint_name': 'INEQUALITY',
                    'params': {'low': 'current_balance', 'high': 'loan_amount'},
                    'expected_violations': 0,
                    'description': 'Current balance should not exceed original loan amount'
                },
                {
                    'constraint_name': 'TIME_GAP_RANGE',
                    'params': {
                        'date_column': 'origination_date',
                        'groupby_columns': ['loan_officer_id'],
                        'min_gap_days': 1,
                        'max_gap_days': 90
                    },
                    'description': 'Loan origination dates for same officer should be reasonably spaced'
                }
            ],
            'account_hierarchy': [
                {
                    'constraint_name': 'SELF_REFERENTIAL_HIERARCHY',
                    'params': {
                        'child_column': 'account_id',
                        'parent_column': 'parent_account_id',
                        'max_depth': 3
                    },
                    'expected_violations': 0,
                    'description': 'Account hierarchy should not have cycles and respect depth limits'
                },
                {
                    'constraint_name': 'GROUP_CARDINALITY',
                    'params': {
                        'groupby_columns': ['parent_account_id'],
                        'cardinality': 5,
                        'id_column': 'account_id'
                    },
                    'description': 'Each parent should have at most 5 child accounts'
                }
            ],
            'risk_monitoring': [
                {
                    'constraint_name': 'COVERAGE_REQUIRED',
                    'params': {
                        'column': 'portfolio',
                        'required_values': ['RETAIL', 'CORPORATE', 'SME', 'INVESTMENT'],
                        'min_coverage': 0.8
                    },
                    'description': 'All major portfolios should be represented'
                },
                {
                    'constraint_name': 'CHAINED_INEQUALITY',
                    'params': {
                        'columns': ['var_1_day', 'var_10_day'],
                        'strict': False
                    },
                    'expected_violations': 0,
                    'description': 'VaR should increase with time horizon'
                }
            ]
        }

    def save_datasets(self, output_dir: str = '/Users/amresh/Desktop/CACIB/synthetic_data_gen/tests/fixtures/data'):
        """Save all golden datasets to files.

        Args:
            output_dir: Directory to save datasets
        """
        import os
        os.makedirs(output_dir, exist_ok=True)

        datasets = {
            'customer_transactions': self.create_customer_transactions(),
            'loan_portfolio': self.create_loan_portfolio(),
            'account_hierarchy': self.create_account_hierarchy(),
            'risk_monitoring': self.create_risk_monitoring()
        }

        for name, df in datasets.items():
            # Save as CSV
            df.to_csv(f'{output_dir}/{name}.csv', index=False)

            # Save metadata
            metadata = {
                'name': name,
                'shape': df.shape,
                'columns': df.columns.tolist(),
                'dtypes': df.dtypes.astype(str).to_dict(),
                'null_counts': df.isnull().sum().to_dict(),
                'description': f'Golden dataset for {name.replace("_", " ").title()} testing'
            }

            with open(f'{output_dir}/{name}_metadata.json', 'w') as f:
                json.dump(metadata, f, indent=2, default=str)

        # Save test cases
        test_cases = self.get_constraint_test_cases()
        with open(f'{output_dir}/constraint_test_cases.json', 'w') as f:
            json.dump(test_cases, f, indent=2, default=str)

        print(f"Saved {len(datasets)} golden datasets to {output_dir}")


if __name__ == "__main__":
    # Generate and save golden datasets
    generator = BankingGoldenDatasets(seed=42)
    generator.save_datasets()