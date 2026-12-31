"""Exercise fixed models in an isolated video service, including failed alarm sequences."""
import argparse
import os
import shutil
import tempfile
import time
from pathlib import Path

from check_round17_replay import (DIGEST, STOVE, WORK, probe_video, register_video, sha256, site)
from compare_round14 import load, write
from compare_round18 import REF, OUT, read_trial
from cookware_round18 import ROOT, POT, RUN, TRIAL
from stove_guard.profiles import FLAME, model_key


def exercise(test, video, flame, pot):
    client, store, service = test['client'], test['storage'], test['service']
    # Reproduce the original single-model trials independently of the deployed R18S profile.
    if model_key(flame, FLAME) == 'r18s':
        flame = Path(shutil.copyfile(flame, test['root'] / 'standalone.pt'))
    service.update_settings(dict(device='0', inference_fps=10, preview_fps=10, stove_zoom=True,
                                 weights_path=str(flame),
                                 cookware_weights_path=str(pot.relative_to(ROOT))))
    local = test['root'] / 'videos/copy.mp4'
    local.parent.mkdir(exist_ok=True)
    shutil.copyfile(video, local)
    cid = register_video(store, local, 'Local review', probe_video(local))
    store.update_camera(cid, zone_stove=STOVE, zone_work=WORK, inference_fps=10)
    store.set_settings({'defense_featured_id': cid})
    client.login('admin', 'Admin12345')
    response = client.post('/defense/start', form=dict(csrf=client.csrf, camera=cid,
                                                       profile='demo', notice=2, warning=5, emergency=8))
    if response.headers.get('location') != '/defense':
        raise RuntimeError('Replay did not start')
    deadline = time.monotonic() + 130
    while time.monotonic() < deadline:
        camera = next(c for c in service.status()['cameras'] if c['camera_id'] == str(cid))
        if camera.get('error'):
            raise RuntimeError(camera['error'])
        if camera.get('playback_ended'):
            break
        time.sleep(.1)
    else:
        raise TimeoutError('Replay unfinished')
    summary = camera['replay_summary']
    events = store.list_events(limit=20)
    version = f'flame-{model_key(flame, FLAME)}+pot-{model_key(pot, POT)}+yolo11n'
    if (summary['simulated'] or summary['valid_frames'] != summary['processed_frames']
            or not summary['valid_frames'] or not service.live_jpeg(str(cid))
            or store.summarize_events(source_kind='live')['totals']['events']
            or any(e['model_version'] != version or e['source_kind'] != 'video' for e in events)):
        raise ValueError('Invalid replay')
    passed = (len(events) == len(summary['event_ids']) == 1
              and set(summary['milestones']) == {'notice', 'warning', 'emergency'}
              and events[0]['peak_level'] == 'emergency' and events[0]['end_reason'] == 'video_ended'
              and bool(events[0]['snapshot_path'])
              and (service.snapshot_root / events[0]['snapshot_path']).is_file())
    return dict(flame_sha=sha256(flame), pot_sha=sha256(pot), summary=summary,
                events=len(events), passed=passed, version=version)


def main(video, keys, cookware):
    if sha256(video) != DIGEST:
        raise ValueError('Unexpected video')
    pot = RUN / TRIAL / 'weights/best.pt' if cookware else ROOT / POT['r15']
    expected = (load(OUT / (TRIAL+'.json')) if cookware else
                load(ROOT / 'docs/evidence/round15/comparison.json')['cookware'])
    if sha256(pot) != expected['best']:
        raise ValueError('Unexpected cookware weights')
    for key in keys:
        flame, _ = read_trial(key)
        with tempfile.TemporaryDirectory(dir=OUT) as tmp:
            fixture = site.__wrapped__(Path(tmp))
            try:
                report = exercise(next(fixture), video, flame, pot)
            finally:
                next(fixture, None)
        label = key + ('_newpot' if cookware else '_r15')
        report.update(video_sha256=DIGEST, seconds=[2, 5, 8], stove=STOVE, work=WORK)
        write(OUT / ('replay_'+label+'.json'), report)
        print(label, report['passed'], report['summary'], flush=True)


if __name__ == '__main__':
    os.environ.update(YOLO_OFFLINE='true', YOLO_AUTOINSTALL='false')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('video', type=Path)
    parser.add_argument('keys', nargs='+', help=f'Use {REF} for the current flame model')
    parser.add_argument('--cookware', action='store_true', help='Run with the R18 cookware candidate')
    args = parser.parse_args()
    main(args.video, args.keys, args.cookware)
