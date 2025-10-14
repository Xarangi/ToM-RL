import pandas as pd
import argparse

def filter_by_original_type(input_path, output_path):
    df = pd.read_parquet(input_path)
    def is_hitom(x):
        return isinstance(x, dict) and x.get('original_type') == 'hitom'
    mask = df['extra_info'].apply(is_hitom)
    filtered_df = df[mask]
    filtered_df.to_parquet(output_path, index=False)
    print(f"Filtered {len(df) - len(filtered_df)} rows. Saved to {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Filter parquet by extra_info['original_type'] == 'hitom'.")
    parser.add_argument("input_path", type=str, help="Input .parquet file")
    parser.add_argument("output_path", type=str, help="Output .parquet file")
    args = parser.parse_args()
    filter_by_original_type(args.input_path, args.output_path)
