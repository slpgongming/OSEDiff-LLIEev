"""校验已准备的 SDSD-EvLight 数据并输出可复查索引；源图像和事件保持原样。"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from PIL import Image
from dataloaders.sdsd_preprocessing import FRAME_POLICIES, scan_sdsd, validate_raw_events


def prepare(root, output, policy='evlight_code', content='sample', hashes=False):
    root, output = Path(root).resolve(), Path(output).resolve()
    if output == root or root in output.parents:
        raise ValueError('输出目录必须位于源数据目录之外。')
    output.mkdir(parents=True, exist_ok=True)
    summary = dict(source=str(root), frame_policy=policy, content_check=content,
                   check_hashes=hashes, test_crop='center image_size (default 256), no resize', splits={})
    for subset in ('indoor', 'outdoor'):
        for split in ('train', 'test'):
            rows = scan_sdsd(root / subset / split, policy)
            checked = empty = 0
            seen = set()
            for row in rows:
                check = content == 'all' or (content == 'sample' and row['scene'] not in seen)
                seen.add(row['scene'])
                if check:
                    for key in ('low_path', 'normal_path'):
                        with Image.open(row[key]) as image:
                            image.load()
                            if image.size != (346, 260) or image.mode != 'RGB':
                                raise ValueError(f'Unexpected SDSD image: {row[key]}')
                    with np.load(row['event_path'], allow_pickle=False) as data:
                        events = data['arr_0']
                    validate_raw_events(events)
                    if len(events) != row['event_count']:
                        raise ValueError(f'Event count mismatch: {row["event_path"]}')
                    empty += int(len(events) == 0)
                    checked += 1
                if hashes:
                    for key in ('low', 'normal', 'event'):
                        digest = hashlib.sha256(Path(row[key+'_path']).read_bytes()).hexdigest()
                        if digest != row[key+'_sha256']:
                            raise ValueError(f'Hash mismatch: {row[key+"_path"]}')
            # 索引保留源 manifest 的相对路径，迁移服务器只需替换数据根目录。
            target = output / f'{subset}_{split}.jsonl'
            temp = target.with_suffix('.tmp')
            with temp.open('w', encoding='utf-8', newline='\n') as handle:
                for row in rows:
                    record = dict(row)
                    for key in ('low_path','normal_path','event_path'):
                        record[key] = Path(record[key]).relative_to(root).as_posix()
                    handle.write(json.dumps(record, ensure_ascii=False)+'\n')
            temp.replace(target)
            summary['splits'][f'{subset}/{split}'] = dict(frames=len(rows), scenes=len(seen),
                content_checked=checked, empty_events_in_checked=empty)
            print(subset, split, summary['splits'][f'{subset}/{split}'], flush=True)
    temp = output / 'summary.tmp'
    temp.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    temp.replace(output / 'summary.json')
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--frame-policy', choices=FRAME_POLICIES, default='evlight_code')
    parser.add_argument('--check-content', choices=('none','sample','all'), default='sample',
                        help='sample validates the first selected frame in every scene; all decodes all selected files.')
    parser.add_argument('--check-hashes', action='store_true')
    args = parser.parse_args()
    prepare(args.root, args.output, args.frame_policy, args.check_content, args.check_hashes)
