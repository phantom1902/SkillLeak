"""Paper table export, grouped comparisons, and frozen inference-path controls."""
from pathlib import Path
from contextlib import redirect_stdout
from types import SimpleNamespace
from unittest.mock import patch
import copy
import csv
import gc
import io
import json

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf8")


def export_paper_tables(output):
    """Render tables from the archived verified results; performs no training."""
    data = json.loads((ROOT/"results/paper-tables.json").read_bytes())
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for name, content in data.items():
        if isinstance(content, dict):
            save(output/(name+".json"), content)
    with (output/"closed30.csv").open("w", newline="", encoding="utf8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["method", "correct", "tasks", "accuracy", "macro_f1"])
        for name, result in data["closed30"].items():
            writer.writerow([name, result["correct"], result["n"], result["accuracy"], result["macro_f1"]])
    save(output/"provenance.json", dict(source="results/paper-tables.json", mode="archived_results",
                                       training_performed=False, definition="unique out-of-fold queries"))


def summarize_baselines(root, output):
    """Pool the actual saved five-fold predictions for each available baseline."""
    from .metrics import evaluate
    root=Path(root)
    classes=json.loads((ROOT/"configs/classes.json").read_bytes())
    known=np.asarray(sorted(classes["known"]))
    methods=[
        ("agentprint","tuning/agentprint","scores",False),
        ("kfp","tuning/kfp","scores",False),
        ("df","tuning/df","scores",False),
        ("tiktok","tuning/tiktok","scores",False),
        ("netclr-classifier","netclr/netclr","classifier_scores",False),
        ("netclr-bank","netclr/netclr","bank_scores",False),
        ("oscar","oscar","scores",False),
        ("star","star","scores",True),
        ("dual","dual","scores",True),
    ]
    results={}
    for name,path,key,full in methods:
        files=[root/path/f"fold{k}"/"predictions.npz" for k in range(5)]
        if not any(p.exists() for p in files):
            continue
        if not all(p.exists() for p in files):
            raise ValueError("Incomplete five-fold predictions for "+name)
        ids,labels,scores=[],[],[]
        for p in files:
            with np.load(p,allow_pickle=False) as saved:
                ids.append(saved["ids"].astype(str))
                labels.append(saved["labels"])
                scores.append(saved[key])
                if "candidates" in saved:
                    np.testing.assert_array_equal(saved["candidates"],np.arange(45) if full else known)
        ids,labels,scores=map(np.concatenate,(ids,labels,scores))
        if len(ids)!=len(set(ids)) or len(ids)!=(2130 if full else 1470):
            raise ValueError("Incomplete or repeated out-of-fold queries for "+name)
        if full:
            result=evaluate(scores,labels,known,ids)
        else:
            mapped=np.searchsorted(known,labels)
            if not np.array_equal(known[mapped],labels):
                raise ValueError("Packet baseline contains a class without training traffic.")
            metric=evaluate(scores,mapped,np.arange(len(known)),ids)
            result=dict(accuracy=metric["seen"]["accuracy"],correct=metric["seen"]["correct"],
                        n=len(ids),macro_f1=metric["macro_f1"],candidate_count=len(known))
        results[name]=result
    if not results:
        raise ValueError("No five-fold baseline predictions found.")
    save(output,dict(mode="new_run_predictions",results=results))


def fixed_score_controls(evidence, gate):
    """Suppress channels and use the frozen gain network, without refitting."""
    from paper_v4_reliability import predict_gate, COEFFICIENTS
    evidence = np.asarray(evidence)
    full, _ = predict_gate(gate, evidence)
    variants = {"full": full}
    for name, kept in [
        ("E_only", [0]), ("L_only", [1]), ("E_plus_L", [0,1]),
        ("remove_R", [0,1,3]), ("remove_V", [0,1,2]),
        ("remove_L_terminal", [0,2,3]), ("remove_E_terminal", [1,2,3]),
    ]:
        changed = evidence.copy()
        changed[:, :, [i for i in range(4) if i not in kept]] = 0
        # This mirrors the archived path control, including its gain recomputation.
        variants[name] = predict_gate(gate, changed)[0]
    return variants


def paired_groups(first, second, labels, classes, groups, repeats=10000, seed=42):
    """Paired bootstrap within classes, resampling entire input groups."""
    first, second, labels, groups = map(np.asarray, (first, second, labels, groups))
    if len(first) != len(second) or len(labels) != len(groups) or len(labels) != len(first):
        raise ValueError("Paired predictions and group labels must have equal lengths.")
    if first.shape != second.shape or first.shape[1] != len(classes):
        raise ValueError("Both methods must use the same ordered candidate set.")
    difference = (np.asarray(classes)[first.argmax(1)] == labels).astype(float)
    difference -= (np.asarray(classes)[second.argmax(1)] == labels)
    rng = np.random.default_rng(seed)
    total = np.zeros(repeats)
    count = np.zeros(repeats)
    for label in np.unique(labels):
        indexes = np.flatnonzero(labels == label)
        unique = np.unique(groups[indexes])
        n = np.asarray([np.sum(groups[indexes] == g) for g in unique])
        delta = np.asarray([difference[indexes][groups[indexes] == g].sum() for g in unique])
        weights = rng.multinomial(len(unique), np.full(len(unique), 1/len(unique)), size=repeats)
        total += weights@delta
        count += weights@n
    draws = total/count
    return dict(difference_pp=float(difference.mean()*100),
                ci95_pp=(np.quantile(draws, [.025,.975])*100).tolist(),
                simultaneous_four_comparisons_ci_pp=(np.quantile(draws, [.00625,.99375])*100).tolist(),
                recovered=int((difference > 0).sum()), damaged=int((difference < 0).sum()),
                resampling_unit="whole input group within skill", repeats=repeats, seed=seed)


def diagnose_fold(fold, output, views=True):
    """Re-evaluate the frozen method and all published score/view removals."""
    import joblib
    import torch
    import _release_paths as paths
    import paper_v31_final_runtime as implementation
    from paper_validation_main import encode_queries, score_encoded
    from paper_v3_grouped_train import make_query_inputs, histogram_input
    from paper_v4_reliability import predict_gate
    from balanced_skill_model import gallery_groups, retrieval
    from pooled_skill_model import standardized_scores as Z
    from run_interaction_joint_classifier import NAMES, predict as head_predict
    from improve_skill_sequence_verifier import score_arrays
    from .api import load_runtime, training_lock
    from .metrics import evaluate
    from .ablation_helpers import MaskedParent, omitted_gallery

    root = paths.WORK_ROOT/"base"/f"fold{fold}"
    manifest, data = joblib.load(root/"event-inputs.joblib")
    _, _, reply, owners, hist = joblib.load(root/"aligned-inputs.joblib")
    rows = manifest["rows"]
    qi = np.flatnonzero([r["split"] == "test" for r in rows])
    flat = make_query_inputs(manifest, data, reply, owners, hist, qi)
    histogram = histogram_input(rows)
    query = dict(ids=flat["ids"], data={k:flat[k] for k in ("flow_x","flow_mask","native_x","native_mask")},
                 reply=flat["reply"], owners=flat["owners"], hist=flat["hist"], event_hist=histogram[qi])
    with training_lock(paths.WORK_ROOT):
        runtime = load_runtime(ROOT/"configs"/f"fold{fold}.json")
        captured = {}
        original_encode, original_verify, branch_encode = implementation.encode_queries, implementation.score_arrays, implementation.encode
        vectors = []

        def encode(bank, features, histograms):
            value = original_encode(bank, features, histograms, omit_groups=NAMES if views else ())
            captured["legacy"] = value
            return value

        def verify(*args, **kwargs):
            captured["current"] = args[6]
            return original_verify(*args, **kwargs)

        def branch(*args, **kwargs):
            value = branch_encode(*args, **kwargs)
            vectors.append(value)
            return value

        with patch.object(implementation, "encode_queries", encode), patch.object(implementation, "score_arrays", verify), patch.object(implementation, "encode", branch):
            result = runtime.score_features(query)
        scores = fixed_score_controls(result["evidence_features"], runtime.gate)
        legacy, current = captured["legacy"], captured["current"]
        parent, bank = runtime.model, dict(runtime.model.bank)

        def verify_path(net, active_bank, encoding, shortlist):
            with redirect_stdout(io.StringIO()):
                return score_arrays(SimpleNamespace(shortlist=5, exemplars=3), net, active_bank,
                                    parent.arrays, parent.labels, parent.groups, encoding, shortlist)

        for name, omitted in (("remove_L_rescore",1), ("remove_E_rescore",0)):
            changed = result["evidence_features"].copy()
            changed[:, :, omitted] = 0
            changed[:, :, 3] = verify_path(parent.verifier, bank, current, .6*changed[:,:,0]+.4*changed[:,:,1])
            scores[name] = predict_gate(runtime.gate, changed)[0]
        if views:
            bank["omitted_relation_views"] = omitted_gallery(bank, data, histogram)
            per_member = []
            for j, member in enumerate(bank["members"]):
                per_member.append(np.stack([
                    Z(retrieval(vectors[4*j+k], *gallery_groups(runtime.native_vectors[j][name], bank["rows"], bank["gallery_indices"])))
                    for k,name in enumerate(NAMES)],axis=2))
            for k, name in enumerate(NAMES):
                parts = score_encoded(bank, legacy, use_flow_support=False, omit_group=name)
                hv = np.stack([np.stack([q["vectors"][n] if n != name else np.zeros_like(q["vectors"][n])
                                        for n in NAMES],1) for q in current["members"]],1)
                execution = parts["execution"] + .20*(Z(head_predict(runtime.native_head,hv))-parts["head"])
                four = []
                for member, member_scores in zip(bank["members"], per_member):
                    v = member_scores.copy()
                    v[:,:,k] = 0
                    value = (v*np.asarray([.24,.24,.12,.40])).sum(-1)
                    value[:,np.asarray(member["known"])] -= .5
                    four.append(value)
                changed = result["evidence_features"].copy()
                changed[:,:,0] = Z(execution+.32*(np.mean(four,0)-parts["four"]))
                net = MaskedParent(k).cuda()
                net.load_state_dict(parent.verifier.state_dict())
                net.eval()
                masked_bank, masked_encoded = dict(bank,members=[]), dict(current,members=[])
                for member, encoding in zip(bank["members"], current["members"]):
                    reference = dict(member["vectors"])
                    reference[name] = {key:np.zeros_like(value) for key,value in reference[name].items()}
                    masked_bank["members"].append(dict(member,vectors=reference))
                    qvectors = dict(encoding["vectors"])
                    qvectors[name] = np.zeros_like(qvectors[name])
                    masked_encoded["members"].append(dict(encoding,vectors=qvectors))
                changed[:,:,3] = verify_path(net, masked_bank, masked_encoded, .6*changed[:,:,0]+.4*changed[:,:,1])
                scores["omit_"+name] = predict_gate(runtime.gate,changed)[0]
                del net
        labels = np.asarray([rows[i]["label"] for i in qi])
        output = Path(output)/f"fold{fold}"
        output.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(output/"predictions.npz",ids=query["ids"],labels=labels,**scores)
        save(output/"result.json",dict(fold=fold,metrics={k:evaluate(v,labels,manifest["known"],query["ids"]) for k,v in scores.items()},
                                      inference_path_usage=True, networks_retrained=False))
        del runtime
        gc.collect()
        torch.cuda.empty_cache()
