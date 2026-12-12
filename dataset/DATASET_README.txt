DATASET DOCUMENTATION

Files
1. prepaid_customer_churn_25000.csv
   - 25,000 customer snapshot records, 39 columns.
   - Each row represents a customer at a snapshot date.
2. recharge_transactions.csv
   - 164,660 recharge transaction records, 8 columns.
   - Used to construct/verify the future recharge outcome.
3. data_dictionary.csv
   - Field names and descriptions.

Target
- churn_next_60d = 1: no successful recharge during the 60 days after snapshot_date.
- churn_next_60d = 0: at least one successful recharge during that 60-day outcome window.

Important
- Operator_A to Operator_D are fictional labels.
- This is not real Jio, Airtel, or any other operator data.
- Do not interpret model metrics as actual commercial telecom performance.
