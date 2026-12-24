"""Download both datasets into data/ and verify their checksums.

These are GitHub copies of two Kaggle datasets, so no Kaggle login is needed.
Originals:
  https://www.kaggle.com/datasets/laotse/credit-risk-dataset
  https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
If a copy ever disappears, download the original and put the CSV in data/.
"""
import hashlib
import urllib.request
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"
RAW = "https://raw.githubusercontent.com/"
FILES = {
    "credit_risk_dataset.csv": (
        RAW + "LeHongNgoc3820/Project_Credit_Risk/main/credit_risk_dataset.csv",
        "ce3c6d2167717bf1627d1c0c81cbccd28323cd4aa7b96d542599366d5ff6aac8"),
    "creditcard.csv": (
        RAW + "nsethi31/Kaggle-Data-Credit-Card-Fraud-Detection/master/creditcard.csv",
        "33a178be65174943a07d1736acf5898f6c8e1fa80950dbbe598c17eda968ec59"),
}


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    DATA.mkdir(exist_ok=True)
    for name, (url, expected) in FILES.items():
        path = DATA / name
        if path.exists() and sha256(path) == expected:
            print(f"{name}: already present")
            continue
        print(f"{name}: downloading...")
        part = path.with_suffix(".part")
        urllib.request.urlretrieve(url, part)
        if sha256(part) != expected:
            part.unlink()
            raise SystemExit(f"{name}: checksum mismatch, file rejected")
        part.replace(path)
        print(f"{name}: ok")


if __name__ == "__main__":
    main()
