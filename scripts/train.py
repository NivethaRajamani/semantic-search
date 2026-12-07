"""Train the models and save them to ./artifacts.

    python -m scripts.train
    python -m scripts.train --data path/to/other.csv --sample 5000   # quick test
"""
import argparse

from semantic_search.config import AppSettings
from semantic_search.pipeline import train_pipeline


def main() -> None:
    settings = AppSettings()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default=str(settings.data_path), help="CSV with document_id, category, title, content, keywords")
    parser.add_argument("--out", default=str(settings.artifact_dir), help="folder for the trained artifacts")
    parser.add_argument("--sample", type=int, default=None, help="train on a stratified sample of N documents (smoke test)")
    args = parser.parse_args()
    train_pipeline(args.data, args.out, sample=args.sample)


if __name__ == "__main__":
    main()
