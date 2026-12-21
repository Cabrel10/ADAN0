#!/usr/bin/env python
"""C2 (§8) — rejeu déterministe : même seed → même trajectoire, process NEUF.

`capture` : rejoue une séquence FIXE d'intentions sur l'env réel (VAL par
défaut) et exporte par pas : hash SHA-256 de TOUTES les observations, reward,
équité, terminaison et résultat de la chaîne d'action. Aucune politique
apprise n'intervient : ce qui est testé est le DÉTERMINISME de l'env.

`compare` : compare deux captures de deux PROCESSUS distincts. Toute
différence (hash, reward, équité, terminaison, chaîne) est une violation.

Preuve exigée par dev.md §33 : la MÊME séquence, dans un process neuf, doit
reproduire exactement la trajectoire. Un env non déterministe rendrait toute
comparaison de runs (et toute conclusion économique) ininterprétable.

Usage :
    python scripts/validation/replay_check.py capture --out /tmp/opencode/c2_a.json
    python scripts/validation/replay_check.py capture --out /tmp/opencode/c2_b.json
    python scripts/validation/replay_check.py compare /tmp/opencode/c2_a.json \
        /tmp/opencode/c2_b.json --out /tmp/opencode/c2_verdict.json
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import sys
from pathlib import Path
import subprocess

import numpy as np

REPO = Path(__file__).resolve().parents[2]
DEFAULT_WORKTREE = "/home/ubuntu/.local/share/opencode/worktree/32975a/trader-policy-core"
TOL = 1e-12


def _setup_env():
    # Mêmes flags que le run cible : le déterminisme doit être prouvé sur la
    # configuration EXACTE du prochain 500k.
    for key in ("ADAN_MTM_REWARD", "ADAN_REWARD_PURE", "ADAN_TRAINING_SILENT",
                "ADAN_THESIS_48H", "ADAN_CAPITAL_TIERS_SIZING",
                "ADAN_S1_ENRICHED"):
        os.environ[key] = "1"
    os.environ.pop("ADAN_EVAL_SKIP_OBS", None)
    sys.path.insert(0, str(Path(os.environ.get("ADAN_WORKTREE",
                                               DEFAULT_WORKTREE)) / "src"))
    sys.path.insert(0, str(REPO / "scripts" / "training"))


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, sort_keys=True, indent=1))
    tmp.replace(path)


def _obs_hash(obs) -> str:
    h = hashlib.sha256()
    for key in sorted(obs.keys()):
        arr = np.ascontiguousarray(np.asarray(obs[key], dtype=np.float32))
        h.update(key.encode())
        h.update(arr.tobytes())
    return h.hexdigest()


def capture(args) -> int:
    _setup_env()
    import logging
    import run_ppo_train as rpt

    logging.disable(logging.CRITICAL)
    s1_path = args.s1_scores or str(
        REPO / "data" / "s1_scores" /
        ("s1_val_s2718.npz" if args.split == "val" else "s1_train_s2718.npz"))
    if not Path(s1_path).is_absolute():
        raise SystemExit("--s1-scores doit être un chemin ABSOLU")
    env = rpt.build_env(s1_path, split=args.split)
    venv = env
    inner = env.env if hasattr(env, "env") else env
    inner.max_chunks_per_episode = 1
    inner.config["environment"]["max_chunks_per_episode"] = 1
    inner.config["environment"]["start_chunk_index"] = args.chunk
    obs, _ = venv.reset(seed=args.seed)

    # Séquence FIXE qui exerce les quatre intentions, indépendante du masque
    # (le déterminisme ne dépend pas de la politique).
    seq = args.sequence or "0,0,0,1,2,2,2,2,3,2,2,3,0,0,0,1,2,2,3,0"
    base_actions = [int(x) for x in str(seq).split(",") if x.strip() != ""]
    actions = (base_actions * ((args.steps + len(base_actions) - 1)
                               // len(base_actions)))[:args.steps]

    rows = []
    receipt_cursor = len(getattr(inner, "_closed_trades_global", []) or [])
    for t, a in enumerate(actions, 1):
        mask = np.asarray(venv.action_masks(), dtype=np.int8).reshape(-1)
        obs, r, term, trunc, info = venv.step(
            np.asarray([a], dtype=np.int64))
        try:
            pv = float(inner.portfolio_manager.get_portfolio_value())
        except Exception:
            pv = float("nan")
        chain = (info or {}).get("action_chain") or {}
        receipts = list(getattr(inner, "_closed_trades_global", []) or [])
        new_receipts = receipts[receipt_cursor:]
        receipt_cursor = len(receipts)
        rows.append({
            "t": t,
            "action": a,
            "action_mask": [int(x) for x in mask],
            "obs_sha256": _obs_hash(obs) if isinstance(obs, dict) else None,
            "reward": float(r),
            "pv": pv,
            "terminated": bool(term),
            "truncated": bool(trunc),
            "chain_result": chain.get("result"),
            "chain_validated": chain.get("validated"),
            "closed_trades": new_receipts,
        })
        if term or trunc:
            break

    wt = Path(os.environ.get("ADAN_WORKTREE", DEFAULT_WORKTREE))
    try:
        code_revision = subprocess.check_output(
            ["git", "-C", str(wt), "rev-parse", "HEAD"], text=True).strip()
    except subprocess.CalledProcessError:
        code_revision = "unknown"
    package_versions = {}
    for package in ("stable-baselines3", "sb3-contrib", "numpy", "torch",
                    "gymnasium"):
        try:
            package_versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            package_versions[package] = None
    config_path = wt / "config" / "config.yaml"
    manifest = {
        "code_revision": code_revision,
        "runner_revision": subprocess.check_output(
            ["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip(),
        "runner_sha256": _sha256_file(Path(__file__)),
        "python": platform.python_version(),
        "packages": package_versions,
        "config_sha256": _sha256_file(config_path),
        "s1_scores_sha256": _sha256_file(Path(s1_path)),
        "flags": {k: os.environ.get(k) for k in (
            "ADAN_MTM_REWARD", "ADAN_REWARD_PURE", "ADAN_S1_ENRICHED",
            "ADAN_TRAINING_SILENT", "ADAN_THESIS_48H",
            "ADAN_CAPITAL_TIERS_SIZING")},
        "ADAN_EVAL_SKIP_OBS": os.environ.get("ADAN_EVAL_SKIP_OBS", "0"),
    }
    trace_hash = hashlib.sha256(json.dumps(
        rows, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()).hexdigest()
    out = Path(args.out)
    _write_json_atomic(out, {
        "split": args.split, "seed": args.seed, "chunk": args.chunk,
        "s1_scores": s1_path, "sequence": actions, "manifest": manifest,
        "trace_sha256": trace_hash, "rows": rows,
    })
    print(f"CAPTURED {len(rows)} pas sha256={trace_hash} -> {out}")
    return 0


def valid_capture(data):
    """Reject two equally corrupt, incomplete, or stale captures."""
    try:
        rows = data["rows"]
        actions = data["sequence"]
        meta = data["manifest"]
        if (not rows or not isinstance(rows, list) or not isinstance(actions, list)
                or len(rows) > len(actions)
                or any(data.get(k) is None for k in ("split", "seed", "chunk", "s1_scores"))
                or any(meta.get(k) in (None, "", "unknown") for k in
                       ("code_revision", "runner_revision", "runner_sha256",
                        "config_sha256", "s1_scores_sha256"))):
            return False
        for i, row in enumerate(rows):
            if (row["t"] != i + 1 or row["action"] != actions[i]
                    or len(row["action_mask"]) != 4
                    or not isinstance(row["obs_sha256"], str)
                    or len(row["obs_sha256"]) != 64
                    or not all(k in row for k in ("chain_result", "chain_validated", "closed_trades"))
                    or not all(type(row[k]) in (int, float) and np.isfinite(row[k])
                               for k in ("reward", "pv"))
                    or type(row["terminated"]) is not bool or type(row["truncated"]) is not bool):
                return False
            if row["terminated"] or row["truncated"]:
                if i != len(rows) - 1:
                    return False
            elif i == len(rows) - 1 and len(rows) < len(actions):
                return False
        raw = json.dumps(rows, sort_keys=True, separators=(",", ":"), allow_nan=False)
        return hashlib.sha256(raw.encode()).hexdigest() == data["trace_sha256"]
    except (ValueError, TypeError, KeyError, AttributeError, OverflowError):
        return False


def compare(args) -> int:
    a = json.loads(Path(args.capture_a).read_text())
    b = json.loads(Path(args.capture_b).read_text())
    diffs = []
    for label, capture_data in (("a", a), ("b", b)):
        if not valid_capture(capture_data):
            diffs.append({"field": "invalid_capture_" + label})
    if diffs:
        verdict = {"gate": "C2_replay_determinism", "PASS": False,
                   "n_diffs": len(diffs), "diffs": diffs}
        if args.out:
            Path(args.out).write_text(json.dumps(verdict, indent=1))
        print(json.dumps(verdict))
        return 1
    if a.get("manifest") != b.get("manifest"):
        diffs.append({"field": "manifest",
                      "a": a.get("manifest"), "b": b.get("manifest")})
    if a.get("trace_sha256") != b.get("trace_sha256"):
        diffs.append({"field": "trace_sha256",
                      "a": a.get("trace_sha256"),
                      "b": b.get("trace_sha256")})
    if a.get("sequence") != b.get("sequence"):
        diffs.append({"field": "sequence"})
    if (a.get("split") != b.get("split")
            or a.get("chunk") != b.get("chunk")
            or a.get("seed") != b.get("seed")
            or a.get("s1_scores") != b.get("s1_scores")):
        diffs.append({"field": "configuration"})
    ra, rb = a.get("rows") or [], b.get("rows") or []
    if len(ra) != len(rb):
        diffs.append({"field": "n_steps", "a": len(ra), "b": len(rb)})
    for x, y in zip(ra, rb):
        for key in ("action", "action_mask", "obs_sha256",
                    "chain_result", "chain_validated", "closed_trades",
                    "terminated", "truncated"):
            if x.get(key) != y.get(key):
                diffs.append({"t": x.get("t"), "field": key,
                              "a": x.get(key), "b": y.get(key)})
        for key in ("reward", "pv"):
            xa, xb = x.get(key), y.get(key)
            if xa is None or xb is None or abs(float(xa) - float(xb)) > TOL:
                diffs.append({"t": x.get("t"), "field": key,
                              "a": xa, "b": xb})
    verdict = {
        "gate": "C2_replay_determinism",
        "n_steps_a": len(ra), "n_steps_b": len(rb),
        "trace_sha256_a": a.get("trace_sha256"),
        "trace_sha256_b": b.get("trace_sha256"),
        "n_diffs": len(diffs), "diffs": diffs[:20],
        "PASS": bool(ra and len(ra) == len(rb) and not diffs),
    }
    if args.out:
        Path(args.out).write_text(json.dumps(verdict, indent=1))
    print(json.dumps({k: v for k, v in verdict.items() if k != "diffs"},
                     ensure_ascii=False))
    if diffs:
        print(json.dumps(diffs[:5], ensure_ascii=False))
    return 0 if verdict["PASS"] else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("capture")
    c.add_argument("--out", required=True)
    c.add_argument("--split", default="val")
    c.add_argument("--chunk", type=int, default=4)
    c.add_argument("--seed", type=int, default=1729)
    c.add_argument("--s1-scores", default="")
    c.add_argument("--sequence", default="")
    c.add_argument("--steps", type=int, default=400)
    c.set_defaults(func=capture)

    m = sub.add_parser("compare")
    m.add_argument("capture_a")
    m.add_argument("capture_b")
    m.add_argument("--out", default="")
    m.set_defaults(func=compare)

    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
