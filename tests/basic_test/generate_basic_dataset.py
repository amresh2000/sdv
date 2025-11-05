"""Generate basic customer transaction dataset for testing."""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random

def generate_basic_dataset(num_customers=200, transactions_per_customer=3):
    """Generate a basic customer transaction dataset.

    Args:
        num_customers: Number of unique customers
        transactions_per_customer: Average transactions per customer

    Returns:
        DataFrame with customer transaction data
    """
    np.random.seed(42)
    random.seed(42)

    # Generate customers
    customers = []
    for i in range(1, num_customers + 1):
        customer_id = f"CUST{i:04d}"

        # Random customer attributes
        account_type = np.random.choice(['CHECKING', 'SAVINGS', 'CREDIT', 'INVESTMENT'])
        account_status = np.random.choice(['ACTIVE', 'INACTIVE', 'SUSPENDED'], p=[0.8, 0.15, 0.05])

        # Generate transactions for this customer
        num_txns = max(1, np.random.poisson(transactions_per_customer))

        for j in range(num_txns):
            txn_id = f"TXN{len(customers) + 1:05d}"

            # Transaction details
            txn_type = np.random.choice(['DEPOSIT', 'WITHDRAWAL', 'TRANSFER', 'PAYMENT'])

            # Amount constraints based on business rules
            if account_type == 'SAVINGS' and txn_type == 'WITHDRAWAL':
                amount = np.random.uniform(10.00, 1000.00)  # Max 1000 for savings withdrawals
            else:
                amount = np.random.uniform(10.00, 5000.00)

            # Transaction date within last year
            days_ago = np.random.randint(0, 365)
            txn_date = datetime.now() - timedelta(days=days_ago)

            customers.append({
                'customer_id': customer_id,
                'transaction_id': txn_id,
                'account_type': account_type,
                'account_status': account_status,
                'transaction_type': txn_type,
                'amount': round(amount, 2),
                'transaction_date': txn_date.strftime('%Y-%m-%d'),
                'transaction_time': txn_date.strftime('%H:%M:%S')
            })

    return pd.DataFrame(customers)

if __name__ == "__main__":
    # Generate dataset
    df = generate_basic_dataset(num_customers=200, transactions_per_customer=3)

    # Save to CSV
    output_path = "/Users/amresh/Desktop/CACIB/synthetic_data_gen/tests/basic_test/customer_transactions.csv"
    df.to_csv(output_path, index=False)

    print(f"Generated {len(df)} records with {df['customer_id'].nunique()} unique customers")
    print(f"Dataset saved to: {output_path}")
    print("\nDataset preview:")
    print(df.head(10))

    print("\nDataset summary:")
    print(f"Total records: {len(df)}")
    print(f"Unique customers: {df['customer_id'].nunique()}")
    print(f"Unique transactions: {df['transaction_id'].nunique()}")
    print(f"Date range: {df['transaction_date'].min()} to {df['transaction_date'].max()}")
    print(f"Amount range: ${df['amount'].min():.2f} to ${df['amount'].max():.2f}")