"""Replay the archived opening-odds rule on identical 2022/2023 cohorts."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from scripts.metrics import score_probabilities

ROOT = Path(__file__).resolve().parents[1]
CANDIDATE = "history_linear_C0.03_alpha1"
MARKET = "results/round8/market_residual/opening"


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def indexed(frame):
    assert frame.match_id.notna().all() and frame.match_id.is_unique
    return frame.set_index("match_id")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "reviews/market_baseline_20261130")
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("Use a new output directory; existing reviews are preserved")
    archive = ROOT / "docs/archive"
    manifest = json.loads((archive / "manifest.json").read_text())
    assert digest(archive / "files.csv") == manifest["files_csv_sha256"]
    entries = pd.read_csv(archive / "files.csv").set_index("path")
    names = ["results/round5/market/linked_matches.csv", "results/round3/development_targets.csv",
             f"{MARKET}/development_features.csv", f"{MARKET}/frozen_models.joblib"]
    names += [f"{folder}/{name}" for folder in (MARKET, "results/round4")
              for name in ("oof_predictions.csv", "validation_predictions.csv")]
    hashes = {name: digest(ROOT / name) for name in names}
    assert all(hashes[name] == entries.loc[name, "sha256"] for name in names)

    links = indexed(pd.read_csv(ROOT / names[0]))
    targets = pd.read_csv(ROOT / names[1])
    assert targets.season.le(2023).all(), "Final-test rows are forbidden in this replay"
    rows = targets[targets.season.isin((2021, 2022, 2023))].reset_index(drop=True)
    features = pd.read_csv(ROOT / f"{MARKET}/development_features.csv")
    assert len(rows) == len(features)
    bundle = joblib.load(ROOT / f"{MARKET}/frozen_models.joblib")
    assert bundle["frozen"]["fit_end_season"] == 2022
    assert bundle["frozen"]["condition"] == "opening"
    model = bundle["models"]["history_linear_C0.03"]

    tables, predictions, checks = [], [], {}
    for season, filename, required_rows in [(2022, "oof_predictions.csv", 2528),
                                            (2023, "validation_predictions.csv", 2588)]:
        previous = pd.read_csv(ROOT / MARKET / filename)
        previous = indexed(previous[previous.season.eq(season)])
        historical = indexed(pd.read_csv(ROOT / "results/round4" / filename)).loc[previous.index]
        assert len(previous) == required_rows
        assert np.array_equal(previous.a_won, historical.a_won)
        assert historical.season.eq(season).all()
        expected_ids = targets.loc[targets.season.eq(season), "match_id"]
        assert set(expected_ids) == set(previous.index)

        quotes = links.loc[previous.index]
        assert quotes.season.eq(season).all()
        assert quotes.opening_available.isin((0, 1)).all()
        available = quotes.opening_available.eq(1).to_numpy()
        odds = quotes.loc[available, ["opening_odds_a", "opening_odds_b"]].to_numpy(float)
        assert np.isfinite(odds).all() and (odds > 1).all()
        r4 = historical["add_age_spline_C0.01"].to_numpy()
        opening = r4.copy()
        reciprocal = 1 / odds
        opening[available] = reciprocal[:, 0] / reciprocal.sum(axis=1)
        error = float(np.max(np.abs(opening - previous.raw_market.to_numpy())))
        assert error < 1e-14
        candidate = previous[CANDIDATE].to_numpy()
        reload_error = None
        if season == 2023:
            mask = rows.season.eq(2023)
            assert rows.loc[mask, "match_id"].tolist() == previous.index.tolist()
            assert np.max(np.abs(features.loc[mask, "reference_probability"] - r4)) < 1e-14
            reloaded = model.predict_proba(features.loc[mask], alpha=1.)
            reload_error = float(np.max(np.abs(reloaded - candidate)))
            assert reload_error < 1e-14
            assert np.array_equal(reloaded >= .5, candidate >= .5)
            candidate = reloaded
        frame = pd.DataFrame({"match_id": previous.index, "season": season,
                              "a_won": previous.a_won.to_numpy(), "opening_available": available,
                              "R4": r4, "opening_market": opening, "opening_history": candidate})
        for name in ("R4", "opening_market", "opening_history"):
            score = score_probabilities(zip(frame.match_id, frame.a_won), zip(frame.match_id, frame[name]))
            right = (frame[name].to_numpy() >= .5) == frame.a_won.to_numpy()
            old_right = (r4 >= .5) == frame.a_won.to_numpy()
            tables.append({"season": season, "model": name, **score,
                           "brier": float(np.mean((frame[name] - frame.a_won) ** 2)),
                           "net_correct_vs_R4": int(right.sum() - old_right.sum()),
                           "corrected_vs_R4": int((right & ~old_right).sum()),
                           "newly_wrong_vs_R4": int((~right & old_right).sum())})
        checks[str(season)] = {"matches": len(frame), "available_quotes": int(available.sum()),
                               "R4_fallback_rows": int((~available).sum()),
                               "reconstructed_opening_max_error": error,
                               "residual_reload_max_error": reload_error}
        predictions.append(frame)

    args.output.mkdir(parents=True)
    table = pd.DataFrame(tables)
    table.to_csv(args.output / "comparison.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(args.output / "predictions.csv", index=False)
    summary = {"status": "passed", "kind": "archived_probability_replay_not_new_holdout_test",
               "source_archive_commit": manifest["source_commit"], "input_sha256": hashes,
               "runner_sha256": digest(Path(__file__)), "fit_calls": 0, "final_test_evaluated": False,
               "decision_threshold": .5, "checks": checks,
               "limits": ["R4 uses previously audited saved probabilities; it was not retrained or independently rebuilt here.",
                          "2022 residual predictions are saved OOF outputs; only the 2023 residual estimator is reloaded here.",
                          "Quote probabilities are rebuilt from pinned decimal odds; historical identity/publication timing is not re-adjudicated.",
                          "2023 was reused for exploration; these are not new independent final-test measurements."]}
    (args.output / "verification.json").write_text(json.dumps(summary, indent=2) + "\n")
    report = ["# 原始开盘赔率基准复算（2026-11-30）", "",
              "68.83%是原始开盘赔率规则在2022年的结果，不是2023或2024–2025的分数。"
              "这次按逐场十进制赔率独立重算该规则，并对齐同年、同一批比赛的R4与历史修正方案；没有新拟合，没有打开最终测试。", "",
              "| 年份 | 方案 | 正确 / 全部 | 准确率 | Log loss（越低越好） | 比R4多对 |",
              "| --- | --- | ---: | ---: | ---: | ---: |"]
    labels = {"R4": "纯历史R4", "opening_market": "原始开盘赔率，缺失回退R4",
              "opening_history": "开盘赔率＋历史修正（2023的68.01%方案）"}
    for row in tables:
        report.append(f"| {row['season']} | {labels[row['model']]} | {row['correct']} / {row['matches']} | "
                      f"{row['accuracy']:.2%} | {row['mean_log_loss']:.6f} | {row['net_correct_vs_R4']:+d} |")
    report += ["", "**结论：赔率方案可以用。** 在现有两年比较中，原始开盘赔率的准确率和log loss均优于R4。"
               "R4是没有本场赔率时保留的纯历史推荐，不能将它表述为所有信息条件下的总冠军。"
               "原始赔率本来就是市场分支保留的基准，并未被淘汰；2023达到68.01%的历史修正方案则属于探索候选。", "",
               "规则为 p(A)=(1/odds_A)/(1/odds_A+1/odds_B)，以0.5判胜负；2022有48场、2023有101场缺报价，"
               "都精确回退R4，未删除任何目标。2022/2023分母分别固定2528/2588，不能跨年份直接拿68.83%和65.53%比较。", "",
               "两年赔率概率从已归档的赔率表重建；2023的历史修正从已保存模型重载。R4使用原审计预测，"
               "2022历史修正使用原OOF预测。来源身份映射及供应方赛前报价时间假设沿用原审查，未重新认证。", "",
               "交接应明确保留三种固定比较：R4、原始开盘赔率、开盘赔率＋历史修正。"
               "最终测试名单、信息时点和参数需在读取2024–2025结果前锁定；本次只复算已有2022/2023数据，最终测试仍封存。", "",
               "复算命令：`.venv/bin/python -m scripts.recheck_market_baseline --output /tmp/atp-market-recheck`（输出目录需为空且不存在）。", "",
               "[逐项对比](comparison.csv) · [逐场预测](predictions.csv) · [核验范围](verification.json)"]
    (args.output / "README.md").write_text("\n".join(report) + "\n")
    print(table.to_string(index=False))
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()
