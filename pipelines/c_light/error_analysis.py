"""Pipeline C error analysis on SAVED logits (no inference, nothing scored or logged).

    python -m pipelines.c_light.error_analysis \
        [--split val|test] [--runs RUN ...] [--out PATH]

- Reads C logits from TSL_DATA_ROOT/logits/<run>/C_<owner>_seed<n>_<split>_logits.npy
  (one run per seed, written by pipelines.c_light.train), aligned to the shared manifest
  with tsl.logits.load_logits. Default runs: the retrained c_diag_seed{0,1,2} for val, the
  official final runs c_light_v2, c_light_v2_s1, c_light_v2_s2 for test.
- Compares with Pipeline A (TSL_DATA_ROOT/logits/A_NoHaxJustTuL_seed<n>_<split>_*) and CKD
  (TSL_DATA_ROOT/logits/ckd_a70_t2_s<n>/) logits of the same split when they exist.
- Hand detection per clip comes from the raw MediaPipe cache (TSL_DATA_ROOT/keypoints/mediapipe).
- Writes the full results as JSON (default TSL_DATA_ROOT/evaluation/c_error_analysis.json,
  c_error_analysis_test.json for test) and prints a summary. The write-ups are
  ERROR_ANALYSIS.md (val) and ERROR_ANALYSIS_TEST.md (test).

--split test only re-reads the final runs' saved test logits: it is not new test inference
(README Section 3.4). Use it to describe the final models, never to choose or tune one.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from itertools import pairwise
from pathlib import Path

import numpy as np

# Topic code = middle part of the video ID (e.g. 25 in 01_25_0918). Names are ours.
# The official final C runs (results/runs.csv), seeds 0, 1, 2.
FINAL_TEST_RUNS = ["c_light_v2", "c_light_v2_s1", "c_light_v2_s2"]

TOPICS = {"01": "countries", "04": "places", "06": "numbers", "07": "alphabet",
          "08": "family", "13": "gender", "25": "sports", "28": "food"}


def softmax(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def _acc(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    return p.argmax(1) == y


def _buckets(values: np.ndarray, edges, acc: np.ndarray) -> list[dict]:
    out = []
    for lo, hi in pairwise(edges):
        m = (values >= lo) & (values < hi)
        if m.any():
            out.append({"from": float(lo), "to": float(hi), "n": int(m.sum()), "acc": float(acc[m].mean() * 100)})
    return out


def analyse(probs: list[np.ndarray], y: np.ndarray, classes: list[str], topic: np.ndarray,
            signer: np.ndarray, video_ids: list[str], *, compare: dict[str, list[np.ndarray]] | None = None,
            hand_seen: np.ndarray | None = None, frames: np.ndarray | None = None) -> dict:
    """Error statistics for S seeds of one model.

    probs: S arrays (N, K) of class probabilities in manifest order; y: (N,) labels;
    topic, signer: (N,) strings; compare: other models' per-seed probabilities;
    hand_seen: (N,) fraction of frames with at least one hand detected; frames: (N,) clip lengths.
    """
    compare = compare or {}
    S, N = len(probs), len(y)
    pred = np.stack([p.argmax(1) for p in probs])  # (S, N)
    correct = pred == y
    n_ok = correct.sum(0)
    acc_clip = correct.mean(0)
    always_wrong, always_right = n_ok == 0, n_ok == S
    unstable = ~always_wrong & ~always_right
    cls_topic = {int(k): topic[y == k][0] for k in np.unique(y)}
    R: dict = {"seeds": S, "clips": N}

    R["top1_per_seed"] = [float(c.mean() * 100) for c in correct]
    R["top5_per_seed"] = [float((np.argsort(-p, 1)[:, :5] == y[:, None]).any(1).mean() * 100) for p in probs]
    R["seedavg_top1"] = float(_acc(np.mean(probs, 0), y).mean() * 100)
    for name, ps in compare.items():
        R[f"{name}_top1_per_seed"] = [float(_acc(p, y).mean() * 100) for p in ps]
    R["clips_by_seeds_correct"] = {str(k): int((n_ok == k).sum()) for k in range(S + 1)}

    # per topic
    R["topic"] = {}
    for t in sorted(set(topic)):
        m = topic == t
        row = {"clips": int(m.sum()), "classes": len(set(y[m])), "C": float(acc_clip[m].mean() * 100)}
        for name, ps in compare.items():
            row[name] = float(np.mean([_acc(p, y)[m].mean() for p in ps]) * 100)
        R["topic"][TOPICS.get(t, t)] = row

    # per class
    cls = np.unique(y)
    cls_acc = {int(k): float(correct[:, y == k].mean() * 100) for k in cls}
    R["classes_perfect"] = sum(a == 100 for a in cls_acc.values())
    R["classes_below_50"] = sum(a < 50 for a in cls_acc.values())
    R["worst_classes"] = [{"gloss": classes[k], "topic": TOPICS.get(cls_topic[k], cls_topic[k]),
                           "clips": int((y == k).sum()), "acc": round(a, 1)}
                          for k, a in sorted(cls_acc.items(), key=lambda kv: kv[1])[:20]]

    # confusions, counted over all seeds
    directed = Counter((int(y[i]), int(pred[s, i])) for s in range(S) for i in np.where(~correct[s])[0])
    pairs = Counter()
    for (a, b), n in directed.items():
        pairs[tuple(sorted((a, b)))] += n
    errors = sum(directed.values())
    R["errors"] = errors
    if errors:
        R["errors_within_topic_pct"] = sum(n for (a, b), n in directed.items()
                                           if cls_topic[a] == cls_topic.get(b)) / errors * 100
        R["errors_within_topic_by_topic"] = {}
        for t in sorted(set(topic)):
            tot = sum(n for (a, _), n in directed.items() if cls_topic[a] == t)
            inn = sum(n for (a, b), n in directed.items() if cls_topic[a] == t and cls_topic.get(b) == t)
            R["errors_within_topic_by_topic"][TOPICS.get(t, t)] = {
                "errors": tot, "within_pct": round(inn / tot * 100, 1) if tot else None}
        R["distinct_pairs"] = len(pairs)
        R["top20_pairs_share_pct"] = sum(n for _, n in pairs.most_common(20)) / errors * 100
    R["top_pairs"] = [{"a": classes[a], "b": classes[b], "errors": n} for (a, b), n in pairs.most_common(20)]
    attract = Counter()
    for (_, b), n in directed.items():
        attract[b] += n
    R["most_predicted_wrongly"] = [{"gloss": classes[b], "times": n} for b, n in attract.most_common(10)]

    # confidence and calibration
    conf = np.concatenate([p.max(1) for p in probs])
    ok = correct.reshape(-1)
    R["mean_confidence"] = float(conf.mean())
    R["mean_confidence_correct"] = float(conf[ok].mean()) if ok.any() else None
    R["mean_confidence_wrong"] = float(conf[~ok].mean()) if (~ok).any() else None
    ece, edges = 0.0, np.linspace(0, 1, 11)  # expected calibration error, 10 equal-width bins
    for lo, hi in pairwise(edges):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(ok[m].mean() - conf[m].mean())
    R["ece_pct"] = float(ece * 100)
    rank = np.concatenate([(np.argsort(-p, 1) == y[:, None]).argmax(1) for p in probs])[~ok]
    if rank.size:
        R["true_rank_of_errors_pct"] = {"2": float((rank == 1).mean() * 100),
                                        "3-5": float(((rank >= 2) & (rank <= 4)).mean() * 100),
                                        ">5": float((rank > 4).mean() * 100)}
    R["confidence_threshold"] = [{"threshold": th, "coverage": float((conf >= th).mean() * 100),
                                  "acc": float(ok[conf >= th].mean() * 100) if (conf >= th).any() else None}
                                 for th in (0.3, 0.5, 0.7)]

    # keypoint quality and clip length
    if hand_seen is not None:
        R["by_hand_seen"] = _buckets(hand_seen, [0, 0.5, 0.8, 0.95, 1.01], acc_clip)
        R["corr_acc_hand_seen"] = float(np.corrcoef(acc_clip, hand_seen)[0, 1])
        R["hand_seen_always_wrong_vs_right"] = [float(hand_seen[always_wrong].mean()),
                                                float(hand_seen[always_right].mean())]
    if frames is not None:
        R["by_frames"] = _buckets(frames, np.append(np.quantile(frames, [0, .25, .5, .75]).round(),
                                                    frames.max() + 1), acc_clip)
        R["median_frames_by_topic"] = {TOPICS.get(t, t): float(np.median(frames[topic == t]))
                                       for t in sorted(set(topic))}

    R["signer"] = {s: {"clips": int((signer == s).sum()), "acc": float(acc_clip[signer == s].mean() * 100)}
                   for s in sorted(set(signer))}

    # what the other models do on C's always-wrong and seed-unstable clips
    for name, ps in compare.items():
        ok_o = np.stack([_acc(p, y) for p in ps])
        R[f"{name}_on_C"] = {
            "always_wrong_acc": float(ok_o.mean(0)[always_wrong].mean() * 100) if always_wrong.any() else None,
            "unstable_acc": float(ok_o.mean(0)[unstable].mean() * 100) if unstable.any() else None,
            "always_right_acc": float(ok_o.mean(0)[always_right].mean() * 100) if always_right.any() else None,
            f"{name}_always_wrong": int((ok_o.sum(0) == 0).sum()),
            "both_always_wrong": int(((ok_o.sum(0) == 0) & always_wrong).sum()),
            "oracle_seedavg_top1": float((_acc(np.mean(probs, 0), y) | _acc(np.mean(ps, 0), y)).mean() * 100),
        }
    R["C_unstable_acc"] = float(acc_clip[unstable].mean() * 100) if unstable.any() else None

    R["always_wrong_clips"] = [
        {"video_id": video_ids[i], "gloss": classes[y[i]],
         "predicted": classes[Counter(pred[:, i].tolist()).most_common(1)[0][0]],
         **({"hand_seen": round(float(hand_seen[i]), 2)} if hand_seen is not None else {}),
         **({"frames": int(frames[i])} if frames is not None else {})}
        for i in np.where(always_wrong)[0]]
    return R


def _load(directory: Path, stem: str, manifest: dict, split: str) -> np.ndarray:
    from tsl.logits import load_logits

    z, _ = load_logits(directory / f"{stem}_logits.npy", directory / f"{stem}_video_ids.json",
                       directory / f"{stem}_classes.json", manifest=manifest, split=split)
    return softmax(z)


def _hand_quality(video_ids: list[str]) -> tuple[np.ndarray, np.ndarray] | None:
    from tsl import config
    from tsl import mediapipe_holistic as mph

    kp = Path(config.keypoints_dir())
    if not kp.exists():
        return None
    seen, frames = [], []
    for vid in video_ids:
        raw = np.load(kp / f"{vid}.npy", mmap_mode="r")
        hands = (raw[:, mph.LEFT_HAND, 3] > 0).any(1) | (raw[:, mph.RIGHT_HAND, 3] > 0).any(1)
        seen.append(hands.mean())
        frames.append(raw.shape[0])
    return np.array(seen), np.array(frames)


def main() -> None:
    from tsl import config, data
    from tsl.data import load_manifest

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", choices=("val", "test"), default="val")
    p.add_argument("--runs", nargs="+",
                   help="C run names under TSL_DATA_ROOT/logits/, one per seed (default: "
                        "c_diag_seed0-2 for val, the final c_light_v2 runs for test)")
    p.add_argument("--owner", default="Denchanon")
    p.add_argument("--out", type=Path, help="default: TSL_DATA_ROOT/evaluation/c_error_analysis"
                                            "[_test].json")
    args = p.parse_args()
    split = args.split
    runs = args.runs or (FINAL_TEST_RUNS if split == "test" else [f"c_diag_seed{s}" for s in range(3)])

    manifest = load_manifest(config.manifest_path())
    logits = config.logits_dir()
    clips = data.load_split(split)
    y = np.array([c.label for c in clips])
    vids = [c.video_id for c in clips]

    probs = []
    for run in runs:
        (f,) = (logits / run).glob(f"C_{args.owner}_seed*_{split}_logits.npy")
        probs.append(_load(logits / run, f.name.removesuffix("_logits.npy"), manifest, split))
    compare = {}
    a = [s for s in range(3) if (logits / f"A_NoHaxJustTuL_seed{s}_{split}_logits.npy").exists()]
    if a:
        compare["A"] = [_load(logits, f"A_NoHaxJustTuL_seed{s}_{split}", manifest, split) for s in a]
    k = [s for s in range(3)
         if (logits / f"ckd_a70_t2_s{s}" / f"CKD_NoHaxJustTuL_seed{s}_{split}_logits.npy").exists()]
    if k:
        compare["CKD"] = [_load(logits / f"ckd_a70_t2_s{s}", f"CKD_NoHaxJustTuL_seed{s}_{split}", manifest, split)
                          for s in k]
    quality = _hand_quality(vids)

    R = analyse(probs, y, list(manifest["classes"]), np.array([v.split("_")[1] for v in vids]),
                np.array([c.signer for c in clips]), vids, compare=compare,
                hand_seen=quality[0] if quality else None, frames=quality[1] if quality else None)
    R["runs"] = runs
    R["split"] = split
    R["compared_with"] = sorted(compare)
    suffix = "_test" if split == "test" else ""
    out = args.out or config.evaluation_dir() / f"c_error_analysis{suffix}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(R, indent=1))
    for key in ("top1_per_seed", "seedavg_top1", "clips_by_seeds_correct", "errors_within_topic_pct",
                "mean_confidence", "ece_pct", "true_rank_of_errors_pct", "corr_acc_hand_seen"):
        print(f"{key}: {R.get(key)}")
    print("top pairs:", *(f"  {r['a']} <-> {r['b']}: {r['errors']}" for r in R["top_pairs"][:10]), sep="\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
