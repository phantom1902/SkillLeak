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
    elif args.command in ('train', 'main'):
        os.environ['SKILLLEAK_DATA'] = str(args.data.resolve())
        os.environ['SKILLLEAK_WORK'] = str(args.work.resolve())
        from .training import train_fold, main_experiment
        if args.command == 'train':
            train_fold(args.fold, args.stage)
        else:
            main_experiment(args.output)
if __name__ == '__main__':
    main()
