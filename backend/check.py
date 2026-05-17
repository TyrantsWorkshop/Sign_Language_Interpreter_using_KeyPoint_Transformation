import pandas as pd
import os

for root, dirs, files in os.walk('data/asl-signs/train_landmark_files'):
    for f in files:
        if f.endswith('.parquet'):
            path = os.path.join(root, f)
            df = pd.read_parquet(path)
            print('Shape:', df.shape)
            print('Columns:', list(df.columns))
            print(df.head(3).to_string())
            quit()
