import pandas as pd
from pathlib import Path

data_dir = Path("data/raw")

files = {
    "Resume Dataset": "cv.csv",
    "Job Dataset": "job.csv",
    "Matching Dataset": "matches.csv"
}

for name, filename in files.items():

    print("\n" + "=" * 70)
    print(name)
    print("=" * 70)

    df = pd.read_csv(data_dir / filename)

    print("\nDataset shape:", df.shape)
    print("Total rows:", df.shape[0])
    print("Total columns:", df.shape[1])

    print("\nColumn names:")
    for i, column in enumerate(df.columns, 1):
        print(f"{i}. {column}")

    print("\nData types:")
    print(df.dtypes)

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nDuplicate rows:", df.duplicated().sum())

    print("\nMemory usage (MB):")
    print(round(df.memory_usage(deep=True).sum() / 1024**2, 2))

    del df

print("\nDataset inspection completed successfully.")
