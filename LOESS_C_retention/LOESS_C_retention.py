from pathlib import Path

import pandas as pd
import statsmodels.api as sm


# Define project directories
PROJECT_DIR = Path(__file__).resolve().parent
INPUT_DIR = PROJECT_DIR / "data"
OUTPUT_DIR = PROJECT_DIR / "results"

# LOWESS smoothing parameter
LOWESS_FRAC = 0.3

# Create the output directory if it does not exist
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Process CSV files from 1.csv to 24.csv
for file_num in range(1, 25):

    input_file = INPUT_DIR / f"{file_num}.csv"
    output_file = OUTPUT_DIR / f"combined_fitted_results_{file_num}.csv"

    print(f"\n{'=' * 60}")
    print(f"Processing file: {file_num}.csv")
    print(f"{'=' * 60}")

    try:
        # Read the input data
        df = pd.read_csv(input_file)

        # Store fitted results
        all_fitted_results = []

        # Process variables 1 to 25
        for i in range(1, 26):

            x_col = str(i)
            y_col = f"shap{i}"

            # Check whether both columns exist
            if x_col not in df.columns or y_col not in df.columns:
                print(f"Skipped: Missing {x_col} or {y_col}")
                continue

            # Convert values to numeric and remove missing observations
            data = df[[x_col, y_col]].apply(
                pd.to_numeric, errors="coerce"
            ).dropna()

            if len(data) < 3:
                print(f"Skipped: Insufficient data for {x_col} and {y_col}")
                continue

            # Perform LOWESS smoothing
            lowess_result = sm.nonparametric.lowess(
                endog=data[y_col],
                exog=data[x_col],
                frac=LOWESS_FRAC
            )

            # Store the fitted values
            result_df = pd.DataFrame({
                "Variable": i,
                "X_value": lowess_result[:, 0],
                "SHAP_fitted": lowess_result[:, 1]
            })

            all_fitted_results.append(result_df)
            print(f"Processed: {x_col} and {y_col}")

        # Combine and save all fitted results
        if all_fitted_results:

            combined_results = pd.concat(
                all_fitted_results,
                ignore_index=True
            )

            combined_results.to_csv(output_file, index=False)

            print(f"\nCompleted: {file_num}.csv")
            print(f"Variable pairs processed: {len(all_fitted_results)}")
            print(f"Results saved to: {output_file}")

        else:
            print(f"Warning: No valid variable pairs in {file_num}.csv")

    except FileNotFoundError:
        print(f"Error: File not found: {input_file}")

    except Exception as e:
        print(f"Error processing {file_num}.csv: {e}")

print(f"\n{'=' * 60}")
print("All files have been processed.")
print(f"{'=' * 60}")
