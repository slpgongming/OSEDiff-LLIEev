"""覆盖真实几何关系、事件时间精度和帧筛选边界。"""
import unittest
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch
from dataloaders.sde_event_film_dataset import SDEEventFilmDataset
from dataloaders.sdsd_preprocessing import keep_frame, scan_sdsd, validate_raw_events


class SDSDPreprocessingTest(unittest.TestCase):
    def test_manifest_pairing_and_missing_event_rejected(self):
        with TemporaryDirectory() as folder:
            root=Path(folder);split=root/'indoor'/'train';scene=split/'pair1'
            (scene/'low').mkdir(parents=True);(scene/'normal').mkdir()
            (root/'preparation_summary.json').write_text('{}',encoding='utf-8')
            rows=[]
            for index in range(10):
                stem=f'{index:04d}'
                row=dict(subset='indoor',split='train',scene='pair1',index=index,stem=stem,scene_frames=10)
                for key,sub,suffix in [('low_path','low','.png'),('normal_path','normal','.png'),('event_path','low','.npz')]:
                    path=scene/sub/(stem+suffix);path.touch()
                    row[key]=path.relative_to(root).as_posix()
                rows.append(row)
            (root/'manifest.jsonl').write_text('\n'.join(json.dumps(r) for r in rows),encoding='utf-8')
            self.assertEqual([r['index'] for r in scan_sdsd(split,'evlight_code')],list(range(3,8)))
            (scene/'low'/'0004.npz').unlink()
            with self.assertRaisesRegex(ValueError,'Missing or mismatched'):scan_sdsd(split)

    def test_frame_policies(self):
        for policy, expected in [('all',list(range(10))),('evlight_code',list(range(3,8))),
                                 ('evlight_readme',list(range(3,7)))]:
            self.assertEqual([i for i in range(10) if keep_frame(i,10,policy)],expected)

    def test_event_validation(self):
        valid = np.array([[10**16,45,2,0],[10**16+1,46,3,1]], dtype=np.int64)
        validate_raw_events(valid)
        validate_raw_events(np.empty((0,4),dtype=np.int64))
        for invalid in (valid[::-1], valid.astype(np.float32), np.array([[0,346,0,1]],dtype=np.int64)):
            with self.assertRaises(ValueError):validate_raw_events(invalid)

    @staticmethod
    def dataset(split):
        dataset = object.__new__(SDEEventFilmDataset)
        dataset.is_sdsd=True;dataset.split=split;dataset.image_size=256
        dataset.event_channels=dataset.event_bins=5
        return dataset

    def test_center_crop_alignment_and_time_bins(self):
        dataset=self.dataset('test')
        rgb=torch.zeros(3,260,346)
        rgb[:,2,45]=1
        events=torch.tensor([[10**16,45,2,1],[10**16+4,45,2,1]],dtype=torch.int64)
        low,gt,voxel,geometry=dataset._aligned_preprocess(rgb,rgb,events,346,260,True)
        self.assertEqual((geometry['top'],geometry['left']), (2,45))
        self.assertTrue(torch.equal(low,gt))
        self.assertEqual(low[:,0,0].tolist(),[1,1,1])
        self.assertEqual(voxel[:,0,0].tolist(),[1,0,0,0,1])
        self.assertEqual(float(voxel.sum()),2)

    def test_train_shared_crop_and_flip(self):
        dataset=self.dataset('train')
        rgb=torch.zeros(3,260,346);rgb[:,1,5]=1
        event=torch.tensor([[1,5,1,1]],dtype=torch.int64)
        with patch('random.randint', side_effect=[1,5]),patch('random.random',return_value=1), \
                patch('random.randrange', return_value=4):
            low,gt,voxel=dataset._aligned_preprocess(rgb,rgb,event,346,260)
        self.assertEqual(low[:,0,255].tolist(),[1,1,1])
        self.assertTrue(torch.equal(low,gt))
        self.assertEqual(float(voxel[0,0,255]),1)

    def test_shuffle_integer_events_preserve_timestamp(self):
        dataset=self.dataset('test')
        event=torch.tensor([[10**16+1,3,5,1]],dtype=torch.int64)
        self.assertTrue(torch.equal(dataset._remap_event_extent(event,346,260,346,260),event))


if __name__=='__main__':unittest.main()
