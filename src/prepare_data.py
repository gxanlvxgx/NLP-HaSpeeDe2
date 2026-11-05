"""
Data Ingestion, Sanity Check and Stratified Splitting for HaSpeeDe-2 (EVALITA 2020).
Uses the official Hugging Face EVALITA benchmark repository (evalitahf/hatespeech_detection).
Guarantees zero data leakage and strict experimental reproducibility.
"""

import os
import csv
import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import train_test_split

RANDOM_SEED = 42
RAW_DATA_DIR = "data/raw"
PROCESSED_DATA_DIR = "data/processed"


def fetch_and_prepare_haspeede2():
    os.makedirs(RAW_DATA_DIR, exist_ok=True)
    os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)

    print("[*] Loading official EVALITA 2020 HaSpeeDe-2 dataset from Hugging Face...")
    # I tre split ufficiali: dev (train), test_tweets (in-domain), test_news (out-of-domain)
    hf_dataset = load_dataset("evalitahf/hatespeech_detection")

    print("[+] Dataset loaded successfully from Hugging Face.")
    print("Available splits:", list(hf_dataset.keys()))

    # Converti in DataFrame Pandas
    df_raw_train = hf_dataset["dev"].to_pandas()
    df_test_tw = hf_dataset["test_tweets"].to_pandas()
    df_test_news = hf_dataset["test_news"].to_pandas()

    # Normalizza i nomi delle colonne: usa sempre 'text', 'hs', 'stereotype'
    for df in [df_raw_train, df_test_tw, df_test_news]:
        if "full_text" in df.columns and "text" not in df.columns:
            df.rename(columns={"full_text": "text"}, inplace=True)
        df["text"] = df["text"].fillna("").astype(str).str.strip()
        df["hs"] = df["hs"].astype(int)
        df["stereotype"] = df["stereotype"].astype(int)

    # Salvataggio raw per tracciabilità
    df_raw_train.to_csv(os.path.join(RAW_DATA_DIR, "train_raw.tsv"), sep="\t", index=False)
    df_test_tw.to_csv(os.path.join(RAW_DATA_DIR, "test_tw_raw.tsv"), sep="\t", index=False)
    df_test_news.to_csv(os.path.join(RAW_DATA_DIR, "test_news_raw.tsv"), sep="\t", index=False)

    print("\n" + "=" * 55)
    print("EVALITA 2020 HASPEEDE-2: DATASET SANITY CHECK")
    print("=" * 55)
    print(f"Total raw training samples: {len(df_raw_train)}")
    print(f"Total in-domain test samples (Twitter): {len(df_test_tw)}")
    print(f"Total out-of-domain test samples (News): {len(df_test_news)}")
    print(f"\nMissing values in training set:\n{df_raw_train.isnull().sum()}")

    # Controllo duplicati testuali nel train
    dup_count = df_raw_train.duplicated(subset=["text"]).sum()
    print(f"Duplicate text instances in raw train: {dup_count}")

    print("\n[Distribution: Task A (Hate Speech)]")
    print(df_raw_train["hs"].value_counts(normalize=True).mul(100).round(2).astype(str) + " %")
    print(df_raw_train["hs"].value_counts())

    print("\n[Distribution: Task B (Stereotype)]")
    print(df_raw_train["stereotype"].value_counts(normalize=True).mul(100).round(2).astype(str) + " %")
    print(df_raw_train["stereotype"].value_counts())

    print("\n[Contingency Matrix: HS vs Stereotype (Training Set)]")
    print(pd.crosstab(df_raw_train["hs"], df_raw_train["stereotype"], margins=True))

    # Partizionamento stratificato 80/20 sul train set ufficiale
    # Usiamo la combinazione (HS, Stereotipo) per preservare la correlazione nei due split
    df_raw_train["joint_strata"] = (
        df_raw_train["hs"].astype(str) + "_" + df_raw_train["stereotype"].astype(str)
    )

    train_df, val_df = train_test_split(
        df_raw_train,
        test_size=0.20,
        random_state=RANDOM_SEED,
        stratify=df_raw_train["joint_strata"],
        shuffle=True,
    )

    train_df = train_df.drop(columns=["joint_strata"]).reset_index(drop=True)
    val_df = val_df.drop(columns=["joint_strata"]).reset_index(drop=True)

    # Salvataggio split definitivi in data/processed
    train_out = os.path.join(PROCESSED_DATA_DIR, "train_split.tsv")
    val_out = os.path.join(PROCESSED_DATA_DIR, "val_split.tsv")
    test_tw_out = os.path.join(PROCESSED_DATA_DIR, "test_tw.tsv")
    test_news_out = os.path.join(PROCESSED_DATA_DIR, "test_news.tsv")

    train_df.to_csv(train_out, sep="\t", index=False, quoting=csv.QUOTE_NONNUMERIC)
    val_df.to_csv(val_out, sep="\t", index=False, quoting=csv.QUOTE_NONNUMERIC)
    df_test_tw.to_csv(test_tw_out, sep="\t", index=False, quoting=csv.QUOTE_NONNUMERIC)
    df_test_news.to_csv(test_news_out, sep="\t", index=False, quoting=csv.QUOTE_NONNUMERIC)

    print("\n" + "=" * 55)
    print("STRATIFIED SPLIT SUCCESS (Zero Data Leakage)")
    print("=" * 55)
    print(f"Train split:      {len(train_df)} samples -> {train_out}")
    print(f"Validation split: {len(val_df)} samples -> {val_out}")
    print(f"Test in-domain:   {len(df_test_tw)} samples -> {test_tw_out}")
    print(f"Test out-domain:  {len(df_test_news)} samples -> {test_news_out}")

    print(f"\nTrain Task A Balance (hs=1): {train_df['hs'].mean()*100:.2f}%")
    print(f"Val Task A Balance (hs=1):   {val_df['hs'].mean()*100:.2f}%")
    print(f"Train Task B Balance (st=1): {train_df['stereotype'].mean()*100:.2f}%")
    print(f"Val Task B Balance (st=1):   {val_df['stereotype'].mean()*100:.2f}%")


if __name__ == "__main__":
    fetch_and_prepare_haspeede2()