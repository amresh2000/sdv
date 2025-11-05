1. Installation Check

cd /Users/amresh/Desktop/CACIB/synthetic_data_gen
python -m src.sdv_pipeline.cli check

2. Data Profiling

python -m src.sdv_pipeline.cli profile \
 tests/swap_trade_test/fx_swap_trades.csv \
 --output-dir ./my_test_artifacts

3. Constraint Validation (Dry Run)

python -m src.sdv_pipeline.cli dry-run \
 tests/swap_trade_test/fx_swap_trades.csv \
 --rules tests/swap_trade_test/business_rules.txt \
 --output-dir ./my_test_artifacts

4. Full Synthesis Pipeline with LLM

python -m src.sdv_pipeline.cli run \
 tests/swap_trade_test/fx_swap_trades.csv \
 --rules tests/swap_trade_test/business_rules.txt \
 --output-dir ./my_test_artifacts \
 --rows 500 \
 --bedrock-region us-east-1 \
 --bedrock-model-id us.anthropic.claude-3-5-sonnet-20241022-v2:0
