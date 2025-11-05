"""Generate comprehensive FX swap trading dataset for testing."""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random
from itertools import combinations

def generate_swap_dataset(num_swaps=500):
    """Generate a comprehensive FX swap trading dataset.

    Args:
        num_swaps: Number of swap pairs to generate

    Returns:
        DataFrame with FX swap trading data
    """
    np.random.seed(42)
    random.seed(42)

    # Reference data
    currencies = ['USD', 'EUR', 'GBP', 'JPY', 'AUD', 'CAD', 'CHF', 'NZD']
    counterparties = ['BANK_A', 'BANK_B', 'BANK_C', 'BANK_D', 'BANK_E', 'BANK_F', 'BANK_G', 'BANK_H']
    regions = ['EMEA', 'AMER', 'APAC']
    traders = ['Alice_Johnson', 'Bob_Chen', 'Charlie_Smith', 'Diana_Rodriguez',
               'Eva_Kim', 'Frank_Miller', 'Grace_Liu', 'Henry_Wong']

    trades = []
    trade_counter = 1

    for swap_num in range(1, num_swaps + 1):
        swap_id = f"S{swap_num:04d}"

        # Common swap attributes
        base_currency = np.random.choice(currencies)
        quote_currency = np.random.choice([c for c in currencies if c != base_currency])

        # Ensure reasonable currency pairs (avoid exotic combinations)
        major_pairs = [
            ('USD', 'EUR'), ('USD', 'GBP'), ('USD', 'JPY'), ('USD', 'CAD'),
            ('USD', 'AUD'), ('USD', 'CHF'), ('EUR', 'GBP'), ('EUR', 'JPY'),
            ('GBP', 'JPY'), ('AUD', 'USD'), ('NZD', 'USD'), ('CAD', 'USD')
        ]

        # Bias towards major pairs
        if np.random.random() < 0.7:  # 70% chance of major pair
            pair = np.random.choice(len(major_pairs))
            base_currency, quote_currency = major_pairs[pair]

        notional_amount = np.random.uniform(1_000_000, 10_000_000)
        notional_amount = round(notional_amount, 2)

        # Settlement date (1-90 days in future, business days only)
        days_ahead = np.random.randint(1, 91)
        settlement_date = datetime.now() + timedelta(days=days_ahead)
        # Ensure business day (Mon-Fri)
        while settlement_date.weekday() >= 5:  # Sat=5, Sun=6
            settlement_date += timedelta(days=1)

        # Trade execution time (during market hours 07:00-17:00 UTC)
        trade_hour = np.random.randint(7, 17)
        trade_minute = np.random.randint(0, 60)
        trade_second = np.random.randint(0, 60)

        # Trade date within last 30 days
        days_ago = np.random.randint(0, 31)
        trade_date = datetime.now() - timedelta(days=days_ago)
        trade_time = trade_date.replace(hour=trade_hour, minute=trade_minute, second=trade_second)

        trader = np.random.choice(traders)
        counterparty = np.random.choice(counterparties)
        region = np.random.choice(regions)

        # Create buy and sell trades for the swap
        sides = ['buy', 'sell']

        for side in sides:
            trade_id = f"T{trade_counter:04d}"
            trade_counter += 1

            # Add some variation for realism while maintaining core constraints
            trade_variation_minutes = np.random.randint(-30, 31)
            actual_trade_time = trade_time + timedelta(minutes=trade_variation_minutes)

            # Ensure trade time stays within market hours
            if actual_trade_time.hour < 7:
                actual_trade_time = actual_trade_time.replace(hour=7, minute=0)
            elif actual_trade_time.hour >= 17:
                actual_trade_time = actual_trade_time.replace(hour=16, minute=59)

            trades.append({
                'trade_id': trade_id,
                'swap_id': swap_id,
                'base_currency': base_currency,
                'quote_currency': quote_currency,
                'side': side,
                'notional_amount': notional_amount,
                'settlement_date': settlement_date.strftime('%Y-%m-%d'),
                'trader': trader,
                'counterparty': counterparty,
                'trade_time': actual_trade_time.strftime('%Y-%m-%dT%H:%M:%S'),
                'region': region
            })

    # Add some single trades (should be fixed by post-processing)
    num_singles = int(num_swaps * 0.05)  # 5% incomplete swaps
    for i in range(num_singles):
        swap_id = f"S{num_swaps + i + 1:04d}"
        trade_id = f"T{trade_counter:04d}"
        trade_counter += 1

        base_currency = np.random.choice(currencies)
        quote_currency = np.random.choice([c for c in currencies if c != base_currency])

        trades.append({
            'trade_id': trade_id,
            'swap_id': swap_id,
            'base_currency': base_currency,
            'quote_currency': quote_currency,
            'side': np.random.choice(['buy', 'sell']),
            'notional_amount': round(np.random.uniform(1_000_000, 10_000_000), 2),
            'settlement_date': (datetime.now() + timedelta(days=np.random.randint(1, 91))).strftime('%Y-%m-%d'),
            'trader': np.random.choice(traders),
            'counterparty': np.random.choice(counterparties),
            'trade_time': (datetime.now() - timedelta(days=np.random.randint(0, 31))).strftime('%Y-%m-%dT%H:%M:%S'),
            'region': np.random.choice(regions)
        })

    return pd.DataFrame(trades)

def add_data_quality_issues(df):
    """Add realistic data quality issues for testing constraint enforcement."""
    df_copy = df.copy()

    # Introduce some constraint violations for testing
    num_rows = len(df_copy)

    # 1. Duplicate some trade IDs (should be caught by UNIQUE constraint)
    duplicate_indices = np.random.choice(num_rows, size=int(num_rows * 0.02), replace=False)
    for idx in duplicate_indices[:len(duplicate_indices)//2]:
        if idx + 1 < num_rows:
            df_copy.iloc[idx + 1]['trade_id'] = df_copy.iloc[idx]['trade_id']

    # 2. Break some swap pairing (different notional amounts within same swap)
    swap_groups = df_copy.groupby('swap_id')
    swaps_to_break = np.random.choice(list(swap_groups.groups.keys()),
                                     size=int(len(swap_groups) * 0.03), replace=False)

    for swap_id in swaps_to_break:
        swap_trades = df_copy[df_copy['swap_id'] == swap_id]
        if len(swap_trades) >= 2:
            # Change notional amount of second trade
            second_idx = swap_trades.index[1]
            df_copy.loc[second_idx, 'notional_amount'] = \
                df_copy.loc[second_idx, 'notional_amount'] * 1.1

    # 3. Add some trades with amounts outside valid range
    range_violation_indices = np.random.choice(num_rows, size=int(num_rows * 0.01), replace=False)
    for idx in range_violation_indices:
        if np.random.random() < 0.5:
            df_copy.iloc[idx]['notional_amount'] = 500_000  # Too low
        else:
            df_copy.iloc[idx]['notional_amount'] = 15_000_000  # Too high

    return df_copy

if __name__ == "__main__":
    # Generate dataset
    print("Generating FX swap trading dataset...")
    df = generate_swap_dataset(num_swaps=500)

    # Add some data quality issues for testing
    df_with_issues = add_data_quality_issues(df)

    # Save to CSV
    output_path = "/Users/amresh/Desktop/CACIB/synthetic_data_gen/tests/swap_trade_test/fx_swap_trades.csv"
    df_with_issues.to_csv(output_path, index=False)

    print(f"Generated {len(df_with_issues)} trade records")
    print(f"Dataset saved to: {output_path}")

    print("\nDataset summary:")
    print(f"Total trades: {len(df_with_issues)}")
    print(f"Unique swaps: {df_with_issues['swap_id'].nunique()}")
    print(f"Unique trade IDs: {df_with_issues['trade_id'].nunique()}")
    print(f"Date range: {df_with_issues['trade_time'].min()} to {df_with_issues['trade_time'].max()}")
    print(f"Notional range: ${df_with_issues['notional_amount'].min():,.2f} to ${df_with_issues['notional_amount'].max():,.2f}")
    print(f"Total notional: ${df_with_issues['notional_amount'].sum():,.2f}")

    print("\nSwap completeness:")
    swap_counts = df_with_issues.groupby('swap_id').size()
    print(f"Complete swaps (2 trades): {(swap_counts == 2).sum()}")
    print(f"Incomplete swaps (1 trade): {(swap_counts == 1).sum()}")
    print(f"Over-complete swaps (>2 trades): {(swap_counts > 2).sum()}")

    print("\nCurrency distribution:")
    currency_counts = pd.concat([df_with_issues['base_currency'], df_with_issues['quote_currency']]).value_counts()
    print(currency_counts.head())

    print("\nRegion distribution:")
    print(df_with_issues['region'].value_counts())

    print("\nCounterparty distribution:")
    print(df_with_issues['counterparty'].value_counts())