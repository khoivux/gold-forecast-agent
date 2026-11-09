"""Fetch + align the module-3 daily dataset. Run once, then reuse the CSV."""
import sys, yaml
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from data_io.download import download_all, fetch_cboe_index
from data_io.align import add_gvz_columns, align, save
import pandas as pd

ROOT = Path(__file__).parent

def main():
    config = yaml.safe_load((ROOT / "config/online_config.yaml").read_text(encoding="utf-8"))
    print("Downloading raw series")
    series = download_all(config, ROOT / config["data"]["raw_dir"])
    print("\nAligning onto the gold trading calendar")
    frame, report = align(series, config)
    print(report)
    # Round 27: GVZ is optional input for the volatility task. It starts in
    # 2009, after the gold calendar does, so it is added as derived columns
    # (0 before it exists) instead of a source that align() would dropna on.
    gvz_cfg = config["data"].get("gvz")
    if gvz_cfg:
        path = ROOT / config["data"]["raw_dir"] / "gvz.csv"
        if not path.exists():
            fetch_cboe_index("GVZ", "gvz").to_csv(path, index_label="date")
        gvz = pd.read_csv(path, index_col=0, parse_dates=True).iloc[:, 0]
        frame = add_gvz_columns(frame, gvz, int(gvz_cfg.get("publication_lag_days", 1)))
        print(f"  gvz          added gvzr/gvzd from {gvz.index[0].date()}, lagged "
              f"{gvz_cfg.get('publication_lag_days', 1)}d")
    out = ROOT / config["data"]["processed_file"]
    save(frame, out)
    print(f"\nSaved -> {out.relative_to(ROOT)}  ({len(frame)} rows x {len(frame.columns)} cols)")
    print(frame.head(3).to_string())
    print("...")
    print(frame.tail(3).to_string())

if __name__ == "__main__":
    main()
