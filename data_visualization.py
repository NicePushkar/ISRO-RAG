import pandas as pd
from pathlib import Path

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)

for f in Path("isro_data/clean").glob("*.parquet"):
    df = pd.read_parquet(f)
    print(f"\n=== {f.name} === shape={df.shape}")
    print("columns:", df.columns.tolist())
    print(df.head(10).to_string())