"""Download the AI4I 2020 dataset and save it as ai4i2020.csv.

Run this on a machine WITH internet access (your laptop, Colab, or the HPC login node if it has internet),
then copy ai4i2020.csv to the HPC if needed. Compute nodes often have no internet access.
"""
import pandas as pd
from ucimlrepo import fetch_ucirepo

data = fetch_ucirepo(id=601)
df = pd.concat([data.data.features, data.data.targets], axis=1)
df.to_csv("ai4i2020.csv", index=False)
print("Saved ai4i2020.csv with shape", df.shape)
