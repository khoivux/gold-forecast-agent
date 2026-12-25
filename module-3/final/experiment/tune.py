"""D3: tune siêu tham số trên 2003–2008 — học 2003–2006, thi thử 2007–2008 (chạy đúng như thật).

Không đọc dữ liệu sau 31/12/2008 (thiết kế ``tune`` cắt dữ liệu ở ``data_end``; có kiểm tra). Mọi đánh giá dùng
nguyên ``runner.run`` (cùng một đường code với lần chạy thật). Ba bước, mỗi bước chấm theo một pipeline:

1. ``shape``     — tham số hình dạng model, theo MAE của P1 (tham số tốc độ để ở giá trị đầu lưới);
2. ``speed``     — tham số tốc độ cập nhật, theo MAE của P2 (hình dạng đã chốt);
3. ``continual`` — k, m, N của lớp continual, theo MAE của P3.

**Tham số dùng chung** (khối ``shared`` của ``experiment.yaml``): tham số nhiều model cùng có thì các model đó phải
cùng một giá trị. Với mỗi giá trị chung, mỗi model chọn tham số riêng tốt nhất của mình; điểm của giá trị chung =
trung bình qua các model của MAE / MAE nhỏ nhất của chính model đó (so được giữa các model khác thang). Tham số
riêng của một model chỉ tune trên model đó.

Quy tắc chọn: nhỏ nhất; chênh dưới ``tie_tolerance`` (0,1%) coi như bằng nhau và lấy bộ **đứng trước** trong lưới
(lưới viết từ đơn giản đến phức tạp). Kết quả: ``config/tuned.yaml`` + bảng ở ``results/tuning/``.

Chạy từ ``module-3/``::

    python -m final.experiment.tune
    python -m final.experiment.tune --data f5     # dataset thử nghiệm phụ → config/tuned_f5.yaml, results/data_f5/tuning/
"""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd

from final.experiment.config import FINAL, SEED, load_detectors, load_experiment, results_dir, tuned_file, write_yaml
from final.experiment.continual import ContinualConfig, DetectorConfig
from final.experiment.data import Dataset, Design, Prepared, prepare
from final.experiment.models import model_params
from final.experiment.runner import run

COLUMN = {"shape": "MAE_p1", "speed": "MAE_p2", "continual": "MAE_p3"}


def grid(space: dict) -> list[dict]:
    """Mọi tổ hợp của lưới, theo thứ tự viết trong YAML (bộ đầu tiên = đơn giản nhất). Lưới rỗng → [{}]."""
    keys = list(space)
    return [dict(zip(keys, values)) for values in itertools.product(*(space[k] for k in keys))]


def pick(values: list[float], tolerance: float) -> int:
    """Vị trí được chọn: phần tử đầu tiên ≤ giá trị nhỏ nhất × (1 + tolerance)."""
    values = np.asarray(values, dtype=float)
    return int(np.flatnonzero(values <= values.min() * (1 + tolerance))[0])


class Tuner:
    """Giữ các lựa chọn đã chốt qua từng bước và bộ nhớ đệm kết quả chạy."""

    def __init__(self, config: dict, prepared: Prepared, detectors: DetectorConfig, out_dir: Path):
        self.config = config
        self.prepared = prepared
        self.detectors = detectors
        self.out_dir = out_dir
        self.tolerance = config["tie_tolerance"]
        self.models = list(config["models"])
        self.chosen: dict[str, dict] = {m: {} for m in self.models}
        self.continual: dict = {}
        self.neutral = ContinualConfig.build(config["continual"], k=0, boost_m=1, boost_n=0, respond_to_drift=False)
        self._cache: dict = {}

    def defaults(self, model: str) -> dict:
        """Giá trị đầu lưới của mọi tham số tune của ``model`` (dùng khi tham số đó chưa được chốt)."""
        spec = self.config["models"][model]
        spaces = [spec["shape"], spec["speed"]] + [g["grid"] for g in self.config["shared"]
                                                   if model in g["models"] and g["step"] != "continual"]
        return {k: v[0] for space in spaces for k, v in space.items()}

    def evaluate(self, model: str, step: str, candidate: dict) -> dict:
        """MAE thi thử 2007–2008 của ba pipeline cho một ứng viên ở bước ``step`` (có bộ nhớ đệm)."""
        params = {**self.defaults(model), **self.chosen[model]}
        if step == "continual":
            continual = ContinualConfig.build(self.config["continual"], **candidate)
        else:
            params, continual = {**params, **candidate}, self.neutral
        key = (model, tuple(sorted(params.items())), tuple(sorted(continual.__dict__.items())))
        if key not in self._cache:
            result = run(self.prepared, model, model_params(self.config["models"][model], params), continual,
                         self.detectors, SEED, with_k0=False)
            p = result.predictions
            self._cache[key] = {f"MAE_{k}": float(np.mean(np.abs(p["y"] - p[k]))) for k in ("p1", "p2", "p3")}
        return self._cache[key]

    def groups(self, step: str) -> list[tuple[list[str], dict]]:
        """Các nhóm của bước ``step``: khối ``shared`` + mỗi model không thuộc khối nào là một nhóm riêng."""
        groups = [(g["models"], g["grid"]) for g in self.config["shared"] if g["step"] == step]
        if step != "continual":
            covered = {m for models, _ in groups for m in models}
            groups += [([m], {}) for m in self.models if m not in covered]
        return groups

    def tune_group(self, step: str, models: list[str], shared_space: dict) -> pd.DataFrame:
        """Chọn giá trị chung của nhóm, rồi tham số riêng của từng model ứng với giá trị đó."""
        column = COLUMN[step]
        shared_candidates = grid(shared_space)
        rows, best = [], {}          # best[(model, i)] = (tham số riêng được chọn, MAE)
        for model in models:
            own = grid(self.config["models"][model][step]) if step != "continual" else [{}]
            for i, shared in enumerate(shared_candidates):
                scores = [self.evaluate(model, step, {**shared, **c}) for c in own]
                j = pick([s[column] for s in scores], self.tolerance)
                best[(model, i)] = (own[j], scores[j][column])
                for jj, (c, s) in enumerate(zip(own, scores)):
                    rows.append({**shared, "model": model, **c, **s, "best_for_model": jj == j, "_shared": i})
                    print("   ", rows[-1], flush=True)

        group_scores = [np.mean([best[(m, i)][1] / min(best[(m, ii)][1] for ii in range(len(shared_candidates)))
                                 for m in models]) for i in range(len(shared_candidates))]
        winner = pick(group_scores, self.tolerance)
        for model in models:
            if step == "continual":
                self.continual = shared_candidates[winner]
            else:
                self.chosen[model].update({**shared_candidates[winner], **best[(model, winner)][0]})

        table = pd.DataFrame(rows)
        table["group_score"] = [group_scores[i] for i in table["_shared"]]
        table["chosen"] = (table["_shared"] == winner) & table["best_for_model"]
        return table.drop(columns="_shared")

    def tune(self) -> None:
        """Ba bước theo thứ tự; ghi bảng của từng nhóm."""
        for step in ("shape", "speed", "continual"):
            for models, shared_space in self.groups(step):
                print(f"[{step}] {'+'.join(models)} — theo {COLUMN[step]}", flush=True)
                table = self.tune_group(step, models, shared_space)
                table.to_csv(self.out_dir / f"{step}_{'+'.join(models)}.csv", index=False)


def main(argv: list[str] | None = None) -> None:
    """Tune mọi model và ghi ``config/tuned.yaml`` (dataset phụ: ``tuned_<tên>.yaml``)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", help="dataset thử nghiệm phụ (datasets.py); bỏ trống = dataset chính")
    args = parser.parse_args(argv)
    config = load_experiment()
    design = Design.from_config("tune", config)
    prepared = prepare(Dataset.load(config, args.data), design, config)
    if prepared.dates.max() > design.data_end:
        raise RuntimeError("tune đọc phải dữ liệu sau 2008")
    out_dir, target = results_dir(args.data) / "tuning", tuned_file(args.data)
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.csv"):
        old.unlink()

    tuner = Tuner(config, prepared, DetectorConfig.from_dict(load_detectors()), out_dir)
    tuner.tune()
    source = "" if args.data is None else f" --data {args.data}"
    write_yaml(target, {"models": tuner.chosen, "continual": tuner.continual}, header=f"""
Sinh bởi python -m final.experiment.tune{source} — KHÔNG sửa tay. D3: học 2003–2006, thi thử 2007–2008; hình dạng theo MAE
của P1, tốc độ cập nhật theo MAE của P2, k/m/N theo MAE của P3; tham số dùng chung (khối shared) cùng một giá trị cho
mọi model có nó; chênh < 0,1% lấy bộ đứng trước trong lưới. Bảng đầy đủ: final/{out_dir.relative_to(FINAL).as_posix()}/<bước>_<nhóm>.csv.""")
    print(f"→ {target}")


if __name__ == "__main__":
    main()
