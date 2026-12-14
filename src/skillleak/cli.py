"""Feature extraction, final-method inference and five-fold main evaluation."""
from pathlib import Path
import argparse, csv, json, os
import numpy as np

def dump(path, value):
    text = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n'
    if path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding='utf-8')
    else:
        print(text, end='')

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('extract', help='Extract query-only features from TLS records or PCAP.')
    p.add_argument('--records', type=Path)
    p.add_argument('--pcap', type=Path)
    p.add_argument('--cache', type=Path, default=Path('outputs/pcap-cache'))
    p.add_argument('--model-host', action='append')
    p.add_argument('--output', type=Path, required=True)
    p = sub.add_parser('infer', help='Run the final frozen method on one query.')
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--features', type=Path)
    p.add_argument('--records', type=Path)
    p.add_argument('--pcap', type=Path)
    p.add_argument('--cache', type=Path, default=Path('outputs/pcap-cache'))
    p.add_argument('--model-host', action='append')
    p.add_argument('--output', type=Path, required=True)
    p = sub.add_parser('evaluate', help='Evaluate actual saved predictions against labels.')
    p.add_argument('--predictions', type=Path, required=True)
    p.add_argument('--score-key', default='scores')
    p.add_argument('--labels', type=Path, help='Optional CSV with id,label; otherwise use labels in NPZ.')
    p.add_argument('--classes', type=Path, default=Path('configs/classes.json'))
    p.add_argument('--output', type=Path)
    p = sub.add_parser('train', help='Train one fold using the fixed recipe.')
    p.add_argument('--fold', type=int, choices=range(5), required=True)
    p.add_argument('--data', type=Path, default=Path('data'))
    p.add_argument('--work', type=Path, default=Path('work'))
    p.add_argument('--stage', choices=['prepare', 'base', 'calibration', 'enrollment', 'decoder', 'matched-logs', 'verifier', 'all'], default='all')
    p = sub.add_parser('main', help='Evaluate the final method over all five saved query folds.')
    p.add_argument('--work', type=Path, default=Path('work'))
    p.add_argument('--data', type=Path, default=Path('data'))
    p.add_argument('--output', type=Path, default=Path('outputs/main'))
    p = sub.add_parser('baseline-sources', help='Fetch and verify pinned upstream baseline definitions.')
    p.add_argument('--output', type=Path, default=Path('third_party'))
    p.add_argument('--methods', nargs='+', choices=['kfp','netclr','oscar','star'],
                   default=['kfp','netclr','oscar','star'])
    p = sub.add_parser('baseline-prepare', help='Build packet-level baseline inputs.')
    p.add_argument('--manifest', type=Path, required=True)
    p.add_argument('--folds', type=Path, required=True)
    p.add_argument('--sources', type=Path, default=Path('third_party'))
    p.add_argument('--output', type=Path, required=True)
    p = sub.add_parser('baseline', help='Fit a paper baseline and evaluate held-out queries.')
    p.add_argument('--method', required=True, choices=['agentprint','kfp','df','tiktok','netclr','oscar','star','dual'])
    p.add_argument('--folds', type=int, nargs='+', choices=range(5), default=list(range(5)))
    p.add_argument('--prepared', type=Path, default=Path('outputs/baseline-inputs'))
    p.add_argument('--sources', type=Path, default=Path('third_party'))
    p.add_argument('--data', type=Path, default=Path('data'))
    p.add_argument('--work', type=Path, default=Path('work'))
    p.add_argument('--output', type=Path, default=Path('outputs/baselines'))
    p = sub.add_parser('paper-tables', help='Export verified archived paper tables without retraining.')
    p.add_argument('--output', type=Path, default=Path('outputs/paper-tables'))
    p = sub.add_parser('baseline-summary', help='Pool actual saved five-fold baseline predictions.')
    p.add_argument('--root', type=Path, default=Path('outputs/baselines'))
    p.add_argument('--output', type=Path, default=Path('outputs/baselines/summary.json'))
    p = sub.add_parser('ablation', help='Recompute frozen score and view removals.')
    p.add_argument('--folds', type=int, nargs='+', choices=range(5), default=list(range(5)))
    p.add_argument('--data', type=Path, default=Path('data'))
    p.add_argument('--work', type=Path, default=Path('work'))
    p.add_argument('--scores-only', action='store_true')
    p.add_argument('--output', type=Path, default=Path('outputs/ablation'))
    args = parser.parse_args(argv)
    if args.command in ('extract', 'infer'):
        from .api import query_from_records, query_from_pcap, load_runtime, write_predictions
        source = [getattr(args, n, None) is not None for n in ('features', 'records', 'pcap')]
        if sum(source) != 1:
            parser.error('Select exactly one of --features, --records or --pcap.')
        if getattr(args, 'features', None):
            import joblib
            query = joblib.load(args.features)
        elif args.records:
            with np.load(args.records, allow_pickle=False) as archive:
                query = query_from_records(archive['records'], args.records.stem)
        else:
            if not args.model_host:
                parser.error('--model-host is required for PCAP extraction.')
            query = query_from_pcap(args.pcap, args.cache, args.model_host)
        if args.command == 'extract':
            import joblib
            args.output.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(query, args.output)
        else:
            result = load_runtime(args.config).score_features(query)
            write_predictions(args.output, query['ids'], result)
            dump(None, dict(predicted_skill=result['candidate_names'][int(result['scores'][0].argmax())], embedding_width=result['embedding'].shape[1]))
    elif args.command == 'evaluate':
        from .metrics import evaluate
        classes = json.loads(args.classes.read_text(encoding='utf-8'))
        with np.load(args.predictions, allow_pickle=False) as archive:
            scores = archive[args.score_key]
            ids = archive['ids'].astype(str)
            if args.labels:
                with args.labels.open(encoding='utf-8-sig', newline='') as stream:
                    rows = list(csv.DictReader(stream))
                lookup = {r['id']: int(r['label']) for r in rows}
                if len(lookup) != len(rows) or set(lookup) != set(ids):
                    raise ValueError('Label CSV must match unique prediction IDs exactly.')
                labels = np.array([lookup[i] for i in ids])
            else:
                labels = archive['labels']
        dump(args.output, evaluate(scores, labels, classes['known'], ids))
    elif args.command in ('baseline', 'ablation', 'train', 'main'):
        os.environ['SKILLLEAK_DATA'] = str(args.data.resolve())
        os.environ['SKILLLEAK_WORK'] = str(args.work.resolve())
        if args.command == 'baseline':
            from .baselines import train_packet_baselines, log_assisted_baseline
            if args.method in ('star','dual'):
                for fold in args.folds:
                    log_assisted_baseline(args.method, fold, args.output, args.sources)
            else:
                train_packet_baselines(args.method, args.prepared, args.output, args.sources, args.folds)
        elif args.command == 'ablation':
            from .experiments import diagnose_fold
            for fold in args.folds:
                diagnose_fold(fold, args.output, views=not args.scores_only)
        elif args.command == 'train':
            from .training import train_fold
            train_fold(args.fold, args.stage)
        else:
            from .training import main_experiment
            main_experiment(args.output)
    elif args.command == 'baseline-sources':
        from .upstream import fetch_sources
        fetch_sources(args.output, args.methods)
    elif args.command == 'baseline-prepare':
        from .baselines import prepare_packets
        prepare_packets(args.manifest, args.folds, args.output, args.sources)
    elif args.command == 'paper-tables':
        from .experiments import export_paper_tables
        export_paper_tables(args.output)
    elif args.command == 'baseline-summary':
        from .experiments import summarize_baselines
        summarize_baselines(args.root, args.output)
if __name__ == '__main__':
    main()
