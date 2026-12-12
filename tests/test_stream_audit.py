import importlib.util
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'bench'))
import stream_audit as stream


class StreamAuditTests(unittest.TestCase):
    def test_lifetimes_and_hints(self):
        fixed=stream.schedule('fixed',7,3,[.1,.2])
        self.assertEqual([e['remaining_index_queries'] for e in fixed],list(range(7,0,-1)))
        changing=stream.schedule('changing',7,3,[.1])
        self.assertEqual([e['epoch'] for e in changing],list(range(7)))
        self.assertTrue(all(e['remaining_index_queries']==1 for e in changing))
        periodic=stream.schedule('invalidating',7,3,[.1,.2])
        self.assertEqual([e['epoch'] for e in periodic],[0,0,0,1,1,1,2])
        self.assertEqual([e['remaining_index_queries'] for e in periodic],[3,2,1,3,2,1,1])
        reset=stream.schedule('profile-reset',7,3,[.1])
        self.assertEqual([e['query'] for e in reset if e['reset_profile']],[3,6])
        self.assertTrue(all(e['epoch']==0 for e in reset))
        self.assertEqual([e['remaining_index_queries'] for e in reset],[3,2,1,3,2,1,1])

    def test_geometry_replay_and_changes(self):
        for layout in ('uniform','clustered','corridor'):
            x,v=stream.geometry(40,layout,0,137,1)
            xx,vv=stream.geometry(40,layout,0,137,1)
            np.testing.assert_array_equal(x,xx); np.testing.assert_array_equal(v,vv)
            changed,_=stream.geometry(40,layout,1,137,1)
            self.assertFalse(np.array_equal(x,changed))
        _,integers=stream.geometry(40,'uniform',0,137,2)
        self.assertTrue(np.all(integers==integers.astype(int)))

    def test_validation_rejects_counts_scores_and_nan_mismatch(self):
        row=dict(count_sha256=['a']); counts=np.array([[1,2]]); scores=np.array([[.25,np.nan]])
        stream.validate_observations(row,counts,scores,counts,scores,['a'],1)
        self.assertEqual(row['status'],'passed')
        with self.assertRaises(AssertionError):
            stream.validate_observations(row,counts,scores,counts,scores,['b'],1)
        with self.assertRaises(AssertionError):
            stream.validate_observations(row,counts+1,scores,counts,scores,['a'],1)
        with self.assertRaises(AssertionError):
            stream.validate_observations(row,counts,np.array([[.25,0]]),counts,scores,['a'],1)
        with self.assertRaises(AssertionError):
            stream.validate_observations(row,counts,np.array([[.35,np.nan]]),counts,scores,['a'],1)

    def test_sustained_break_even(self):
        self.assertEqual(stream.sustained_break_even([1,3,2,2],[2,2,2,2]),3)
        self.assertEqual(stream.sustained_break_even([1,2],[1,2]),1)
        self.assertIsNone(stream.sustained_break_even([1,3],[2,2]))
        for a,b in (([],[]),([1],[1,2]),([float('nan')],[1])):
            with self.assertRaises(ValueError): stream.sustained_break_even(a,b)

    def test_invalid_schedules(self):
        for arguments in [('bad',7,3,[.1]),('fixed',0,3,[.1]),('fixed',7,0,[.1]),
                          ('fixed',7,3,[]),('fixed',7,3,[float('nan')]),('fixed',7,3,[-1])]:
            with self.assertRaises(ValueError): stream.schedule(*arguments)


if __name__=='__main__': unittest.main()
