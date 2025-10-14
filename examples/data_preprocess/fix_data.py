import pandas as pd
import argparse

def filter_parquet(input_path, output_path):
    df = pd.read_parquet(input_path)
    # Assumes 'extra_info' is a column of dicts
    def has_valid_thinking_response(x):
        return isinstance(x, dict) and 'thinking_response' in x and x['thinking_response'] is not None

    mask = df['extra_info'].apply(has_valid_thinking_response)
    filtered_df = df[mask]
    filtered_df.to_parquet(output_path, index=False)
    print(f"Filtered {len(df) - len(filtered_df)} rows. Saved to {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Filter parquet by thinking_response in extra_info.")
    parser.add_argument("input_path", type=str, help="Input .parquet file")
    parser.add_argument("output_path", type=str, help="Output .parquet file")
    args = parser.parse_args()
    filter_parquet(args.input_path, args.output_path)