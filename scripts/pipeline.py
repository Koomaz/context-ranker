import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "4"

from src.data import read_submission, sha256, write_json, write_submission
from src.io import ROOT, read_json, read_scores, verify_assets
from src.protocol import materialize_split, roberta_inputs, select_parts

QWEN = ("qwen4b", "qwen8b")
ROBERTA = ("qa", "rank")
CONFIG = ROOT / "configs/final.json"


def channels(cache, part):
    q = [cache / "qwen" / name / part for name in QWEN]
    r = [cache / "roberta" / role / part for role in ROBERTA]
    return ([read_scores(d / "scores.jsonl") for d in q], [read_json(d / "predictions.json") for d in q],
            [read_scores(d / "scores.jsonl") for d in r], [read_json(d / "predictions.json") for d in r])


def assemble_csv(data, cache, artifact_dir, output, *, expect_reference=False):
    import joblib
    from threadpoolctl import threadpool_limits
    from src.ensemble import assemble

    test = select_parts(data, ["test"])["test"]
    settings = read_json(CONFIG)
    with threadpool_limits(limits=4):
        prediction = assemble(test, *channels(cache, "test"),
                              joblib.load(artifact_dir / "ensemble/candidate-stack.joblib"),
                              joblib.load(artifact_dir / "ensemble/both-guard.joblib"), settings)
    output.parent.mkdir(parents=True, exist_ok=True)
    pending = output.with_name(output.name + ".partial")
    write_submission(pending, test, prediction)
    if list(read_submission(pending).items()) != list(prediction.items()):
        raise ValueError("Submission changed on CSV round trip")
    checksum = sha256(pending)
    if expect_reference and checksum != settings["reference_sha256"]:
        raise ValueError(f"CSV checksum differs from the submitted file: {checksum}")
    pending.replace(output)
    print(f"{output} | {len(prediction)} rows | SHA-256 {checksum}")
    return checksum


def fit_stack(data, cache, artifacts):
    import joblib
    from threadpoolctl import threadpool_limits
    from src.ensemble import train_ensemble

    dev = select_parts(data, ["dev"])["dev"]
    with threadpool_limits(limits=4):
        base, guard = train_ensemble(dev, *channels(cache, "dev"), read_json(CONFIG))
    for name, model in (("candidate-stack", base), ("both-guard", guard)):
        path = artifacts / "ensemble" / f"{name}.joblib"
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, path, compress=3)


def evaluate_saved(args):
    import joblib
    from threadpoolctl import threadpool_limits
    from src.ensemble import assemble, train_ensemble
    from src.metrics import evaluate

    cfg = read_json(CONFIG)
    results = {}
    with threadpool_limits(limits=4):
        if args.oof:
            dev = select_parts(args.data, ["dev"])["dev"]
            values = channels(args.work, "dev")
            predictions = {}
            for fold in read_json(ROOT / "configs/oof.json")["folds"]:
                valid_indices = set(fold["valid"])
                train = [chat for i, chat in enumerate(dev) if i not in valid_indices]
                valid = [chat for i, chat in enumerate(dev) if i in valid_indices]
                fold_config = {**cfg, **fold}
                base, guard = train_ensemble(train, *values, fold_config)
                predictions.update(assemble(valid, *values, base, guard, fold_config))
            results["dev-oof"] = evaluate(dev, predictions)
        else:
            base, guard = [joblib.load(args.artifacts / "ensemble" / f"{name}.joblib")
                           for name in ("candidate-stack", "both-guard")]
            for name, chats in select_parts(args.data, args.parts).items():
                results[name] = evaluate(chats, assemble(chats, *channels(args.work, name), base, guard, cfg))
    for name, metric in results.items():
        verticals = " ".join(f"{key}={value['f1']:.5f}" for key, value in metric["by_vertical"].items())
        print(f"{name} Macro-F1={metric['macro_f1']:.5f} {verticals}")
    if args.metrics:
        write_json(args.metrics, results)


def command(module, *args):
    return [sys.executable, "-u", "-m", module, *map(str, args)]


def devices(gpus):
    ids = gpus.split(",")
    if len(ids) != 2 or len(set(ids)) != 2 or any(not x.isdigit() for x in ids):
        raise ValueError("Give two distinct CUDA device numbers, for example 0,1")
    return ids


def parallel(commands, gpus, logs, *, roberta=False):
    logs.mkdir(parents=True, exist_ok=True)
    workers = []
    try:
        for n, (gpu, task) in enumerate(zip(devices(gpus), commands, strict=True)):
            env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=gpu,
                       TOKENIZERS_PARALLELISM="false", USE_TF="0", USE_FLAX="0",
                       OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
            for key in ("WORLD_SIZE", "LOCAL_WORLD_SIZE", "RANK", "LOCAL_RANK", "MASTER_ADDR", "MASTER_PORT"):
                env.pop(key, None)
            if roberta:
                env["PYTHONPATH"] = os.pathsep.join(map(str, (ROOT / "workers/roberta", ROOT)))
            path = logs / f"worker-{n}.log"
            print(f"GPU {gpu} | {path}", flush=True)
            with path.open("w", encoding="utf-8") as log:
                workers.append(subprocess.Popen(task, env=env, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT))
        codes = [p.wait() for p in workers]
    finally:
        for p in workers:
            if p.poll() is None:
                p.terminate()
                p.wait()
    if any(codes):
        raise RuntimeError(f"GPU stage failed with exit codes {codes}. See {logs}")


def qwen_pipeline(args, parts, artifacts):
    for stage in ("greedy", "score"):
        cmds = [command("scripts.qwen_worker", stage, "--name", name, "--data", args.data,
                        "--artifacts", artifacts, "--out", args.work / "qwen", "--parts", *parts)
                for name in QWEN]
        parallel(cmds, args.gpus, args.work / "logs" / f"qwen-{stage}")


def roberta_snapshot():
    from huggingface_hub import snapshot_download

    params = read_json(CONFIG)["models"]["roberta"]
    hashes = read_json(ROOT / "configs/roberta-metadata.json")
    local = Path(snapshot_download(params["model_id"], revision=params["revision"],
                                   allow_patterns=[*hashes, "pytorch_model.bin"]))
    if local.name != params["revision"] or any(sha256(local / item) != h for item, h in hashes.items()):
        raise ValueError("Pinned ruRoBERTa revision or tokenizer differs")
    return local


def infer_all(args):
    verify_assets(args.artifacts)
    parts = args.parts
    qwen_pipeline(args, parts, args.artifacts)
    roberta_inputs(args.data, args.work / "qwen", args.work / "roberta-input", parts)
    snapshot = roberta_snapshot()
    cmds = [command("scripts.roberta_infer", "--task", role, "--snapshot", snapshot,
                    "--weights", args.artifacts / f"roberta-{role}/model.safetensors",
                    "--data", args.work / "roberta-input", "--parts", *parts, "--out", args.work / "roberta" / role)
            for role in ROBERTA]
    parallel(cmds, args.gpus, args.work / "logs/roberta-infer")
    assemble_csv(args.data, args.work, args.artifacts, args.output, expect_reference=args.expect_reference)


def retrain(args):
    split = args.work / "split-42.json"
    materialize_split(args.data, split)
    bases = [Path(subprocess.check_output(command("scripts.qwen_worker", "download", "--name", name),
                                        cwd=ROOT, text=True).strip().splitlines()[-1]) for name in QWEN]
    artifacts = args.work / "trained-artifacts"
    cmds = [command("scripts.train_qwen", "train", "--model", base, "--manifest",
                    ROOT / "configs" / f"{name}-snapshot.json", "--config", ROOT / "configs" / f"{name}-train.json",
                    "--data-dir", args.data, "--split", split, "--output", args.work / "training" / name,
                    "--precision", "fp16", "--eval-fold", "1", "--steps", "-1")
            for base, name in zip(bases, QWEN, strict=True)]
    parallel(cmds, args.gpus, args.work / "logs/qwen-train")
    for name in QWEN:
        shutil.copytree(args.work / "training" / name / "adapter", artifacts / name)
    parts = ["dev", "closed", "holdout", "val", "test"]
    qwen_pipeline(args, parts, artifacts)
    roberta_data = args.work / "roberta-input"
    roberta_inputs(args.data, args.work / "qwen", roberta_data, ["train", "checkpoint", *parts])
    snapshot = roberta_snapshot()
    deadline = time.time() + args.roberta_hours * 3600
    cmds = [[sys.executable, "-u", str(ROOT / "workers/roberta/v3_04_worker.py"),
             "--task", role, "--model", str(snapshot), "--data", str(roberta_data),
             "--out", str(args.work / "roberta" / role), "--weights", str(artifacts / f"roberta-{role}"),
             "--deadline", str(deadline)] for role in ROBERTA]
    parallel(cmds, args.gpus, args.work / "logs/roberta-train", roberta=True)
    for role in ROBERTA:
        for name in ("model", "tokenizer"):
            shutil.copytree(args.work / "roberta" / role / name, artifacts / f"roberta-{role}" / name)
    fit_stack(args.data, args.work, artifacts)
    files = {path.relative_to(artifacts).as_posix(): {"bytes": path.stat().st_size, "sha256": sha256(path)}
             for path in sorted(artifacts.rglob("*")) if path.is_file()}
    write_json(artifacts / "manifest.json", {"schema": 1, "files": files})
    assemble_csv(args.data, args.work, artifacts, args.output)


def main():
    parser = argparse.ArgumentParser(description="Обучение и инференс финального ансамбля context-ranker")
    actions = parser.add_subparsers(dest="action", required=True)
    for action in ("infer", "train", "assemble", "split", "evaluate"):
        p = actions.add_parser(action)
        p.add_argument("--data", type=Path, default=ROOT / "data")
        p.add_argument("--work", type=Path, default=ROOT / "work")
        if action in ("infer", "assemble", "evaluate"):
            p.add_argument("--artifacts", type=Path, default=ROOT / "artifacts/published")
        if action in ("infer", "assemble"):
            p.add_argument("--expect-reference", action="store_true")
        if action in ("infer", "train"):
            p.add_argument("--gpus", default="0,1")
        if action == "infer":
            p.add_argument("--parts", nargs="+", choices=("dev", "closed", "holdout", "val", "test"), default=["test"])
        if action == "train":
            p.add_argument("--roberta-hours", type=float, default=5.)
        if action == "evaluate":
            p.add_argument("--parts", nargs="+", choices=("closed", "holdout", "val"), default=["closed", "holdout", "val"])
            p.add_argument("--oof", action="store_true", help="Переобучить метамодели на сохранённых фолдах dev")
            p.add_argument("--metrics", type=Path)
        elif action == "split":
            p.add_argument("--rederive", action="store_true")
        else:
            p.add_argument("--output", type=Path, default=ROOT / "answer.csv")
    args = parser.parse_args()
    for key in ("data", "work", "artifacts", "output"):
        if hasattr(args, key):
            setattr(args, key, getattr(args, key).resolve())
    if args.action == "infer":
        if "test" not in args.parts:
            parser.error("infer requires test to assemble answer.csv")
        infer_all(args)
    elif args.action == "train":
        if args.work.exists() and any(args.work.iterdir()):
            parser.error("Give train an empty --work directory")
        if args.roberta_hours <= 0:
            parser.error("--roberta-hours must be positive")
        retrain(args)
    elif args.action == "assemble":
        assemble_csv(args.data, args.work, args.artifacts, args.output, expect_reference=args.expect_reference)
    elif args.action == "evaluate":
        evaluate_saved(args)
    else:
        materialize_split(args.data, args.work / "split-42.json", rederive=args.rederive)


if __name__ == "__main__":
    main()
