"""Evaluate retrieval quality on the held-out test split.

    python -m scripts.evaluate --queries 1000
"""
import argparse
import json

from semantic_search.config import AppSettings, ModelConfig
from semantic_search.evaluation import run_evaluation
from semantic_search.registry import load_default_engine


def main() -> None:
    settings = AppSettings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queries", type=int, default=500)
    parser.add_argument("--out", default=str(settings.artifact_dir / "evaluation.json"))
    args = parser.parse_args()

    engine, collection, test_docs, _ = load_default_engine(settings.artifact_dir, ModelConfig.from_env())
    report = run_evaluation(engine, collection, test_docs, sample_size=args.queries)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)

    for cond, rows in report["conditions"].items():
        print(f"\n[{cond}]  n={report['n_queries']}")
        print(f"{'method':<20}{'P@1':>8}{'P@5':>8}{'P@10':>8}{'Hit@5':>8}{'MRR':>8}{'no result':>11}")
        for r in rows.values():
            print(f"{r['label']:<20}{r['precision']['1']:>8.3f}{r['precision']['5']:>8.3f}{r['precision']['10']:>8.3f}"
                  f"{r['hit_rate']['5']:>8.3f}{r['mrr']:>8.3f}{r['no_result_rate']:>11.3f}")
    print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()
