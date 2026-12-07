import argparse
import json
from pathlib import Path

from data.historical.pipeline import Pipeline


def main():
    parser = argparse.ArgumentParser(description="Build the fixed 2020 CSI 800 historical pilot")
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--warmup", action="store_true", help="Also collect 2019 observations")
    parser.add_argument("--audit-open", action="store_true", help="Compare open CSVs with the baseline")
    parser.add_argument("--baseline", type=Path, help="Verified 2020-01-02 CSI300/CSI500 snapshot CSV")
    parser.add_argument("--sw-events", type=Path, help="Historical SW event CSV or official StockClassifyUse_stock.xls")
    parser.add_argument("--sw-mapping", type=Path, help="Verified versioned SW industry dictionary CSV")
    parser.add_argument("--sw-2021-snapshot", type=Path, help="Official end-of-July 2021 A-share workbook")
    parser.add_argument("--sw-units", type=Path, help="Verified index volume and amount multipliers CSV")
    parser.add_argument("--financial-evidence", type=Path, help="Version IDs confirmed against dated disclosures")
    parser.add_argument("--industries", nargs="+", default=["801780", "801120", "801080"])
    parser.add_argument("--per-industry", type=int, default=8)
    args = parser.parse_args()
    if (len(set(args.industries)) != len(args.industries) or len(args.industries) not in (2, 3)
            or not 20 <= len(args.industries) * args.per_industry <= 30):
        parser.error("Select 2–3 distinct industries with a total of 20–30 stocks")

    pipeline = Pipeline(args.data_dir, args.warmup)
    try:
        pipeline.run(args)
    finally:
        pipeline.bao.close()
        pipeline.report["tasks"] = pipeline.raw.tasks
        report = pipeline.output / "quality.json"
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(json.dumps(pipeline.report, ensure_ascii=False, indent=2) + "\n")
        print(f"{pipeline.report['status']}: {report}")
    return 0 if pipeline.report["status"] == "pilot_collected" else 1


if __name__ == "__main__":
    raise SystemExit(main())
