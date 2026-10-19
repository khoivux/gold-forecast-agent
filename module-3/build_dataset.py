"""Fetch + align the module-3 daily dataset. Run once, then reuse the CSV."""
import sys, yaml
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from data_io.download import download_all
from data_io.align import align, save

ROOT = Path(__file__).parent

def main():
    config = yaml.safe_load((ROOT / "config/online_config.yaml").read_text(encoding="utf-8"))
    print("Downloading raw series")
    series = download_all(config, ROOT / config["data"]["raw_dir"])
    print("\nAligning onto the gold trading calendar")
    frame, report = align(series, config)
    print(report)
    out = ROOT / config["data"]["processed_file"]
    save(frame, out)
    print(f"\nSaved -> {out.relative_to(ROOT)}  ({len(frame)} rows x {len(frame.columns)} cols)")
    print(frame.head(3).to_string())
    print("...")
    print(frame.tail(3).to_string())

if __name__ == "__main__":
    main()
