"""Record that a person inspected a finished dev run. Test runs refuse to start without this file."""
import argparse

from common import ROOT, now, read_json, sha, write_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-id', required=True)
    ap.add_argument('--reviewer', required=True, help='Who inspected the dev outputs')
    ap.add_argument('--notes', required=True, help='What was checked (loops, parse failures, cap hits)')
    args = ap.parse_args()
    run = ROOT/'runs'/args.run_id
    if read_json(run/'status.json')['status'] != 'finished_with_records':
        raise ValueError('Dev run has not finished')
    path = run/'dev_signoff.json'
    if path.exists():
        raise ValueError('Already signed off: ' + str(path))
    write_json(path, {'reviewer': args.reviewer, 'notes': args.notes, 'time': now(),
                      'freeze_sha256': sha(run/'freeze.json'), 'predictions_sha256': sha(run/'predictions.jsonl')})


if __name__ == '__main__':
    main()
