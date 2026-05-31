import os
import argparse
import pandas as pd
from sklearn.preprocessing import StandardScaler

NUMERIC_COLS = ["Age", "Height", "Weight", "FCVC", "NCP", "CH2O", "FAF", "TUE"]
OUTLIER_COLS = ["Age", "Height", "Weight", "NCP"]
TARGET = "NObeyesdad"
TARGET_ORDER = [
    "Insufficient_Weight",
    "Normal_Weight",
    "Overweight_Level_I",
    "Overweight_Level_II",
    "Obesity_Type_I",
    "Obesity_Type_II",
    "Obesity_Type_III",
]


def preprocess_data(df):
    data = df.copy()

    for col in data.columns:
        if data[col].isnull().any():
            if data[col].dtype == "object":
                data[col] = data[col].fillna(data[col].mode()[0])
            else:
                data[col] = data[col].fillna(data[col].median())

    data = data.drop_duplicates().reset_index(drop=True)

    for col in OUTLIER_COLS:
        q1 = data[col].quantile(0.25)
        q3 = data[col].quantile(0.75)
        iqr = q3 - q1
        data[col] = data[col].clip(q1 - 1.5 * iqr, q3 + 1.5 * iqr)

    binary_map = {"no": 0, "yes": 1}
    ordinal_map = {"no": 0, "Sometimes": 1, "Frequently": 2, "Always": 3}

    data["Gender"] = data["Gender"].map({"Female": 0, "Male": 1})
    for col in ["family_history_with_overweight", "FAVC", "SMOKE", "SCC"]:
        data[col] = data[col].map(binary_map)
    for col in ["CAEC", "CALC"]:
        data[col] = data[col].map(ordinal_map)

    data = pd.get_dummies(data, columns=["MTRANS"], prefix="MTRANS", dtype=int)

    target_map = {label: idx for idx, label in enumerate(TARGET_ORDER)}
    data[TARGET] = data[TARGET].map(target_map)

    scaler = StandardScaler()
    data[NUMERIC_COLS] = scaler.fit_transform(data[NUMERIC_COLS])

    return data


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(description="Preprocessing otomatis dataset obesitas")
    parser.add_argument("--input", default=os.path.join(base_dir, "..", "obesity_raw.csv"))
    parser.add_argument("--output", default=os.path.join(base_dir, "obesity_preprocessing.csv"))
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    result = preprocess_data(df)
    result.to_csv(args.output, index=False)

    print(f"Preprocessing selesai: {df.shape} -> {result.shape}")
    print(f"Dataset hasil disimpan ke: {args.output}")


if __name__ == "__main__":
    main()
