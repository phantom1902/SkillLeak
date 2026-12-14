"""Portable entry points for the paper's packet and log-assisted baselines."""
from pathlib import Path
import gc
import hashlib
import json
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
KERNELS = Path(__file__).with_name("_baselines")
if str(KERNELS) not in sys.path:
    sys.path.insert(0, str(KERNELS))


def read(path):
    return json.loads(Path(path).read_text("utf-8-sig"))


def save(path, value):
    from agentprint_skill_baseline import save_json
    save_json(path, value)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def packet_events(path):
    """Read model-service IP/TCP packet metadata, without TLS reassembly."""
    with np.load(path, allow_pickle=False) as data:
        events = data["packets"]
    if events.ndim != 2 or events.shape[1] != 3 or len(events) < 2:
        raise ValueError("packets must have columns [relative_seconds, direction, IP_bytes].")
    if not np.isfinite(events).all() or np.any(np.diff(events[:, 0]) < 0):
        raise ValueError("Packet observations must be finite and ordered.")
    if events[-1, 0] <= events[0, 0] or not np.isin(events[:, 1], [0, 1]).all():
        raise ValueError("Require a positive duration and directions 0=upload, 1=download.")
    if np.any(events[:, 2] <= 0) or np.any(events[:, 2] != np.floor(events[:, 2])):
        raise ValueError("IP packet byte counts must be positive integers.")
    return events


def prepare_packets(manifest_path, folds_path, output, author_sources):
    """Build the exact prefix/uniform packet inputs and full-trace MTAM."""
    from baseline_tuning_inputs_20261207 import sample_whole_trace
    from classic_fingerprint_suite import kfp_source
    from agentprint_skill_baseline import mtam_from_events, role_indices, signature

    manifest_path, folds_path, output = map(Path, (manifest_path, folds_path, output))
    manifest, split = read(manifest_path), read(folds_path)
    ids = [row["id"] for row in manifest["rows"]]
    if len(ids) != len(set(ids)):
        raise ValueError("Packet manifest IDs must be unique.")
    for fold in range(5):
        role_indices(manifest, split, fold)
    identity = dict(manifest_sha256=sha(manifest_path), folds_sha256=sha(folds_path),
                    adapter_sha256=sha(__file__))
    output.mkdir(parents=True, exist_ok=True)
    marker = output / "prepared.json"
    if marker.exists():
        old = read(marker)
        if old["inputs"] != identity:
            raise ValueError("Input contract changed. Use a new output directory.")
        for name, checksum in old["files"].items():
            if sha(output / name) != checksum:
                raise ValueError("Prepared baseline input changed: " + name)
        return
    ns, feature, fast = kfp_source(author_sources)
    ns["number_per_sec"] = fast
    n = len(ids)
    original = {key: np.zeros((n, 5000), np.float32) for key in ("direction", "directional_time", "iat")}
    original.update(metadata=np.zeros((n, 7), np.float32), kfp=np.zeros((n, 175), np.float64))
    uniform = {key: np.zeros((n, 5000), np.float32) for key in ("direction", "directional_time", "iat")}
    oscar_direction = np.zeros((n, 10000), np.int8)
    oscar_time = np.zeros((n, 10000), np.float64)
    mtam = np.zeros((n, 2, 2, 1800), np.uint64)
    packets = []
    for i, row in enumerate(manifest["rows"]):
        if row["label"] not in manifest["known"]:
            continue
        source = (manifest_path.parent / row["packet_file"]).resolve()
        events = packet_events(source)
        times = events[:, 0] - events[0, 0]
        directions = np.where(events[:, 1] == 0, 1, -1)
        count = len(events)
        keep = min(count, 5000)
        original["direction"][i, :keep] = directions[:keep]
        original["directional_time"][i, :keep] = directions[:keep] * times[:keep]
        original["iat"][i, 1:keep] = np.diff(times[:keep])
        incoming = int((directions < 0).sum())
        original["metadata"][i] = [count, incoming, count-incoming, incoming/count,
                                    1-incoming/count, times[-1], times[-1]/count]
        trace = [f"{t:.9f} {int(d)}" for t, d in zip(times, directions)]
        original["kfp"][i] = feature(trace)
        sampled = sample_whole_trace(times, directions)
        for key in uniform:
            uniform[key][i] = sampled[key]
        keep = min(count, 10000)
        oscar_direction[i, :keep] = directions[:keep]
        oscar_time[i, :keep] = times[:keep]
        stamps = np.rint(times * 1e9).astype(np.int64)
        mtam[i] = mtam_from_events(zip(stamps, events[:, 1].astype(int), events[:, 2].astype(int)),
                                   int(stamps[0]), int(stamps[-1]), 1800)
        packets.append(dict(id=row["id"], sha256=sha(source), packets=count))
    if not all(np.isfinite(value).all() for value in original.values()):
        raise ValueError("Nonfinite baseline features.")
    np.savez_compressed(output / "inputs.npz", **original)
    np.savez_compressed(output / "uniform-inputs.npz", **uniform)
    np.savez_compressed(output / "oscar-inputs.npz", direction=oscar_direction, timestamp=oscar_time)
    np.save(output / "mtam.npy", mtam)
    save(output / "manifest.json", manifest)
    save(output / "folds.json", split)
    files = ["inputs.npz", "uniform-inputs.npz", "oscar-inputs.npz", "mtam.npy", "manifest.json", "folds.json"]
    save(marker, dict(inputs=identity, packets=packets, files={name: sha(output/name) for name in files},
                      task_order=ids, selection="training+validation only; frozen test fold"))


def configurations(prepared, work, sources):
    import copy
    prepared, work, sources = [Path(p).resolve() for p in (prepared, work, sources)]
    settings = read(ROOT / "configs/baselines/paper-settings.json")
    configs = copy.deepcopy(settings)
    for key in ("agentprint", "classic", "df", "tuning", "netclr", "oscar"):
        configs[key].update(manifest=str(prepared/"manifest.json"), folds=str(prepared/"folds.json"),
                            output=str(work/key), small_output=str(work/"reports"/key),
                            gpu_lock=str(work/"gpu.lock"))
    configs["tuning"].update(original=str(work/"classic"), original_df=str(work/"df"),
                             agentprint_config=str(work/"agentprint-config.json"),
                             study_directory=str(work/"trials"))
    configs["netclr"].update(author_code=str(sources), author_manifest=str(sources/"netclr-manifest.json"),
                             packet_inputs=str(prepared/"inputs.npz"))
    configs["oscar"].update(author_root=str(sources/"oscar/oscar"),
                            source_inspection=str(sources/"oscar-inspection.json"), other_folds_enabled=True)
    work.mkdir(parents=True, exist_ok=True)
    save(work/"agentprint-config.json", configs["agentprint"])
    return configs


def log_assisted_baseline(method, fold, output, sources=ROOT/"third_party"):
    """Fit the archived fixed generic/STAR option and calibrate on seen validation."""
    import joblib
    import torch
    import _release_paths as paths
    import paper_v3_baselines as baseline
    from paper_v3_grouped_train import make_query_inputs, histogram_input
    from paper_v4_reliability import select_gate, predict_gate
    from paper_v4_canonical_measurement import canonical_infer
    from paper_v3_runtime import reference_scores
    from pooled_skill_model import standardized_scores
    from .api import load_runtime, training_lock
    from .metrics import evaluate

    kind = {"star": "star", "dual": "generic"}[method]
    baseline.SOURCE_DIR = Path(sources).resolve()/"star"
    config = read(ROOT/"configs/baselines/paper-settings.json")["log_assisted"][kind]["config"]
    folder = Path(output)/method/f"fold{fold}"
    folder.mkdir(parents=True, exist_ok=True)
    root = paths.WORK_ROOT/"base"/f"fold{fold}"
    manifest, data = joblib.load(root/"event-inputs.joblib")
    _, _, reply, owners, hist = joblib.load(root/"aligned-inputs.joblib")
    rows = manifest["rows"]
    labels = np.asarray([r["label"] for r in rows])
    groups = np.asarray([r["group"] for r in rows])
    prompts = np.asarray([r["prompt_sha256"] for r in rows])
    gallery = np.flatnonzero([r["split"] == "train" for r in rows])
    vi = np.flatnonzero([r["split"] == "validation" and r["label"] in manifest["known"] for r in rows])
    qi = np.flatnonzero([r["split"] == "test" for r in rows])
    settings = read(ROOT/"configs/member-budgets.json")
    input_data = dict(data)
    if kind == "star":
        cache = baseline.build_traffic_cache([r["id"] for r in rows], paths.DATA_ROOT/"balanced/records",
                                             folder/"traffic-inputs.joblib")
        input_data.update(traffic_x=cache["traffic_x"], traffic_mask=cache["traffic_mask"])
    signature = dict(config=config, input_sha256=sha(root/"event-inputs.joblib"),
                     aligned_sha256=sha(root/"aligned-inputs.joblib"), method=method,
                     published_selection=True, test_used_for_selection=False)
    contract = folder/"contract.json"
    if contract.exists() and read(contract) != signature:
        raise ValueError("Baseline input contract changed; use another output.")
    save(contract, signature)
    with training_lock(paths.WORK_ROOT):
        models = []
        for i, member in enumerate(settings["members"]):
            known = np.asarray(member["known"])
            train = gallery[np.isin(labels[gallery], known)]
            checkpoint = folder/f"member{i}.joblib"
            if checkpoint.exists():
                model = joblib.load(checkpoint)
                if not np.array_equal(model["train_indices"], train) or not np.array_equal(model["gallery_indices"], gallery):
                    raise ValueError("Cached baseline training or enrollment role differs.")
            else:
                fit = baseline.fit_star if kind == "star" else baseline.fit_generic
                model = fit(input_data, labels, groups, prompts, train, gallery, known, config, "cuda", seed=42)
                model.update(train_indices=train, gallery_indices=gallery,
                             train_ids=[rows[j]["id"] for j in train], gallery_ids=[rows[j]["id"] for j in gallery])
                joblib.dump(model, checkpoint)
            models.append(model)
        runtime = load_runtime(ROOT/"configs"/f"fold{fold}.json")
        parent = runtime.model
        evidence = []
        for indexes in (vi, qi):
            flat = make_query_inputs(manifest, data, reply, owners, hist, indexes)
            query = dict(ids=flat["ids"], data={k:flat[k] for k in ("flow_x","flow_mask","native_x","native_mask")},
                         reply=flat["reply"], owners=flat["owners"], hist=flat["hist"],
                         event_hist=histogram_input(rows)[indexes])
            from paper_v6_runtime import validate_inputs
            validate_inputs(query)
            execution = baseline.score_members(models, input_data, indexes, np.arange(45), "cuda")
            loading = canonical_infer(parent.ma, parent.measure, parent.banks, query)
            reference = reference_scores(parent.artifacts["reference_uncertainty"], parent.banks,
                                         parent.catalog, parent.artifacts["reply_semantics"], query)
            evidence.append(np.stack((standardized_scores(execution), loading, reference,
                                      np.zeros_like(loading)), axis=2).astype(np.float32))
        gate_path = folder/"gate.joblib"
        if gate_path.exists():
            gate = joblib.load(gate_path)
        else:
            gate, choice = select_gate(evidence[0], labels[vi], groups[vi], np.asarray(manifest["known"]))
            joblib.dump(gate, gate_path)
            save(folder/"selection.json", dict(choice, fitted_ids=[rows[i]["id"] for i in vi],
                                              test_used=False, config_selection="archived inner-validation option"))
        scores = predict_gate(gate, evidence[1])[0]
        ids = np.asarray([rows[i]["id"] for i in qi])
        np.savez_compressed(folder/"predictions.npz", ids=ids, labels=labels[qi],
                            candidates=np.arange(45), scores=scores)
        save(folder/"result.json", evaluate(scores, labels[qi], manifest["known"], ids))
        del runtime, models
        gc.collect()
        torch.cuda.empty_cache()


def train_packet_baselines(method, prepared, work, sources, folds):
    import joblib
    import torch
    import agentprint_skill_baseline as ap
    from .api import training_lock
    from tune_classic_baselines_20261207 import Tuner

    ap.gpu_lock = lambda path: training_lock(Path(path).parent)
    configs = configurations(prepared, work, sources)
    prepared, work = Path(prepared), Path(work)
    manifest, split = read(prepared/"manifest.json"), read(prepared/"folds.json")
    if not torch.cuda.is_available() and method != "kfp":
        raise RuntimeError("Neural baselines require CUDA-enabled PyTorch.")
    if method == "netclr":
        from netclr_skill_baseline_20261209 import NetCLRRun
        runner = NetCLRRun(configs["netclr"])
        with training_lock(work):
            for fold in folds:
                runner.fold(fold)
        if len(folds) == 5:
            runner.aggregate()
        return
    if method == "oscar":
        from oscar_skill_fold_20261210 import OscarRun
        for fold in folds:
            config = dict(configs["oscar"], fold=fold, output=str(work/"oscar"/f"fold{fold}"),
                          small_output=str(work/"reports/oscar"/f"fold{fold}"))
            folder = Path(config["output"])
            folder.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(prepared/"oscar-inputs.npz", folder/"inputs.npz")
            OscarRun(config).run()
        return
    # Fit the archived T0 candidate first, then compare T0/T1/T2 by validation.
    original = dict(np.load(prepared/"inputs.npz", allow_pickle=False))
    for key in ("classic", "df"):
        folder = Path(configs[key]["output"])
        folder.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(prepared/"inputs.npz", folder/"inputs.npz")
        save(folder/"contract.json", dict(prepared_sha256=sha(prepared/"prepared.json")))
    folder = Path(configs["agentprint"]["output"])
    (folder/"source").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(KERNELS/"agentprint_rf.py", folder/"source/model.py")
    shutil.copyfile(prepared/"mtam.npy", folder/"mtam.npy")
    save(folder/"run-contract.json", dict(prepared_sha256=sha(prepared/"prepared.json")))
    folder = Path(configs["tuning"]["output"])
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(prepared/"uniform-inputs.npz", folder/"uniform-inputs.npz")
    tuner = Tuner(configs["tuning"])
    if method == "agentprint":
        import agentprint_skill_calibrated_20261207 as calibrated
        calibrated.make_model = ap.make_model
        with training_lock(work):
            cache = np.load(prepared/"mtam.npy", mmap_mode="r")
            for fold in folds:
                calibrated.fit_one(configs["agentprint"], manifest, split, cache, fold, "log1p")
    elif method in ("df", "tiktok"):
        import classic_fingerprint_suite as classic
        import df_convergence_followup_20261207 as df
        module, config = (df, configs["df"]) if method == "df" else (classic, configs["classic"])
        with training_lock(work):
            for fold in folds:
                module.fit_network(config, original, manifest, split, fold, method)
    elif method == "kfp":
        from sklearn.ensemble import RandomForestClassifier
        labels = np.asarray([r["label"] for r in manifest["rows"]])
        for fold in folds:
            path = work/"classic/kfp"/f"fold{fold}"/"model.joblib"
            if not path.exists():
                train, _, _ = ap.role_indices(manifest, split, fold)
                model = RandomForestClassifier(n_estimators=1000, n_jobs=3, oob_score=True,
                                               random_state=42, max_features="sqrt")
                model.fit(original["kfp"][train], labels[train])
                path.parent.mkdir(parents=True, exist_ok=True)
                joblib.dump(model, path)
    else:
        raise ValueError("Unknown packet baseline: " + method)
    lock = training_lock(work)
    with lock:
        for fold in folds:
            choices = []
            for trial in ("T0", "T1", "T2"):
                callback = (lambda f=fold, t=trial: tuner.tree_candidate(f,t)) if method == "kfp" else (
                    lambda f=fold, t=trial: tuner.neural_candidate(method,f,t))
                choices.append(tuner.record(method, fold, trial, callback))
            tuner.selected_test(method, fold, choices)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
