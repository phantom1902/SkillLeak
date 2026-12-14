from pathlib import Path
import importlib
import json

import numpy as np
import pytest

from skillleak.baselines import KERNELS, configurations, packet_events, prepare_packets
from skillleak.experiments import export_paper_tables, fixed_score_controls, paired_groups, summarize_baselines
from skillleak.trial_ledger import create_study


def test_baseline_modules_import_without_dataset_or_gpu():
    for path in KERNELS.glob("*.py"):
        if not path.stem.startswith("_"):
            importlib.import_module(path.stem)


def test_packet_adapter_preserves_window_counts_bytes_and_input_roles(tmp_path, monkeypatch):
    import classic_fingerprint_suite
    monkeypatch.setattr(classic_fingerprint_suite, "kfp_source",
                        lambda _: ({}, lambda trace: np.zeros(175), lambda trace: None))
    rows, buckets, components = [], {}, {}
    for label in range(3):
        for bucket in range(5):
            ident = f"sample_{label}_{bucket}"
            packets = np.array([[0,0,50],[.2,1,250],[.5,0,100],[1,1,500]],float)
            np.savez(tmp_path/(ident+".npz"), packets=packets)
            rows.append(dict(id=ident,label=label,packet_file=ident+".npz",
                             prompt_sha256=ident,fixture_sha256=ident))
            buckets[ident]=bucket
            components[ident]=ident
    manifest=dict(rows=rows, known=[0,1],unseen=[2],names=["a","b","c"])
    split=dict(bucket_by_id=buckets, component_by_id=components,known=[0,1],unseen=[2])
    for name,data in [("manifest",manifest),("folds",split)]:
        (tmp_path/(name+".json")).write_text(json.dumps(data),encoding="utf8")
    dest=tmp_path/"prepared"
    prepare_packets(tmp_path/"manifest.json",tmp_path/"folds.json",dest,tmp_path/"sources")
    counts=np.load(dest/"mtam.npy")
    assert np.array_equal(counts[0,0].sum(1),[2,2])
    assert np.array_equal(counts[0,1].sum(1),[150,750])
    assert not counts[10:].any()
    with np.load(dest/"inputs.npz") as data:
        np.testing.assert_array_equal(data["direction"][0,:5],[1,-1,1,-1,0])
        assert not data["direction"][10:].any()
    # A successful prepare can be resumed without reading packet bodies again.
    prepare_packets(tmp_path/"manifest.json",tmp_path/"folds.json",dest,tmp_path/"sources")
    (dest/"mtam.npy").write_bytes(b"corrupt")
    with pytest.raises(ValueError,match="changed"):
        prepare_packets(tmp_path/"manifest.json",tmp_path/"folds.json",dest,tmp_path/"sources")


def test_invalid_packet_contract_is_rejected(tmp_path):
    path=tmp_path/"query.npz"
    for values in ([[0,0,4],[0,1,5]], [[0,0,4],[1,2,5]], [[0,0,4],[1,1,5.2]]):
        np.savez(path,packets=values)
        with pytest.raises(ValueError):
            packet_events(path)


def test_finite_trial_ledger_resumes_completed_candidates(tmp_path):
    path=tmp_path/"trials.json"
    study=create_study("maximize",path,42)
    handle=study.ask({"candidate":"T0"})
    study.tell(handle,.6)
    resumed=create_study("maximize",path,42)
    assert resumed.trials[0].params=={"candidate":"T0"}
    assert resumed.trials[0].value==.6


def test_score_controls_and_group_bootstrap_keep_candidate_mapping():
    evidence=np.arange(24,dtype=float).reshape(2,3,4)/10
    variants=fixed_score_controls(evidence,dict(kind="identity"))
    np.testing.assert_allclose(variants["E_only"],evidence[:,:,0]*.6)
    np.testing.assert_allclose(variants["remove_V"],(evidence.astype(np.float32)*np.array([.6,.4,.15,0],np.float32)).sum(-1))
    first=np.array([[1,0],[0,1],[1,0],[0,1]])
    second=first[:,::-1]
    result=paired_groups(first,second,np.array([3,7,3,7]),[3,7],["a","b","a","b"],100)
    assert result["difference_pp"]==100 and result["recovered"]==4
    assert result["ci95_pp"]==[100,100]


def test_archive_export_matches_final_paper(tmp_path):
    export_paper_tables(tmp_path)
    results=json.loads((tmp_path/"closed30.json").read_bytes())
    assert results["SkillLeak"]["correct"]==1409
    generalized=json.loads((tmp_path/"generalized45.json").read_bytes())
    assert generalized["SkillLeak"]["seen"]["correct"]==1365
    assert generalized["SkillLeak"]["unseen"]["correct"]==574
    assert generalized["STAR"]["seen"]["correct"]==1115


def test_baseline_summary_pools_unique_queries_and_rejects_duplicates(tmp_path):
    root=Path(__file__).resolve().parents[1]
    known=np.array(sorted(json.loads((root/"configs/classes.json").read_bytes())["known"]))
    for fold in range(5):
        folder=tmp_path/"tuning/kfp"/f"fold{fold}"
        folder.mkdir(parents=True)
        positions=np.arange(fold*294,(fold+1)*294)
        labels=known[positions%30]
        scores=np.eye(30)[positions%30]
        np.savez(folder/"predictions.npz",ids=positions.astype(str),labels=labels,candidates=known,scores=scores)
    target=tmp_path/"summary.json"
    summarize_baselines(tmp_path,target)
    result=json.loads(target.read_bytes())["results"]["kfp"]
    assert result["n"]==1470 and result["correct"]==1470
    folder=tmp_path/"tuning/kfp/fold4/predictions.npz"
    with np.load(folder) as saved:
        data={k:saved[k] for k in saved.files}
    data["ids"][0]="0"
    np.savez(folder,**data)
    with pytest.raises(ValueError,match="repeated"):
        summarize_baselines(tmp_path,target)
