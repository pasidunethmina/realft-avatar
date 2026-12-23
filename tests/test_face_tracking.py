"""CPU-only regression checks for the v2.2 offline tracker."""
import unittest
import numpy as np
from lite.face_tracking import FaceInput, refine


class TrackingTest(unittest.TestCase):
    def test_enhancement_preserves_source_and_resets_on_cut(self):
        processor = FaceInput()
        dark = np.full((192,192,3), 32, np.uint8)
        processor.prepare(dark, True)
        processor.box = (0,0,160,160)
        edited, cut, _, flags = processor.prepare(dark, True)
        self.assertFalse(cut)
        self.assertTrue(flags & 2)
        self.assertGreater(edited.mean(), dark.mean())
        self.assertTrue((dark == 32).all())
        self.assertTrue(processor.prepare(255-dark, True)[1])
        self.assertIsNone(processor.box)

    def test_confidence_hold_and_cut(self):
        names = [name+side for name in ('eyeBlink','browOuterUp','mouthSmile')
                 for side in ('Left','Right')] + ['mouthPucker']
        b = np.zeros((16,len(names)), np.float32)
        p = np.zeros((16,6), np.float32)
        g = np.tile([.01,.32,.32,.4,.4,.55,0.], (16,1))
        g[6:,0] = .4
        g[6,1] = .03
        face = np.ones(16,bool)
        face[7] = False
        p[8:,1] = 10
        p[9:,0] = 60
        result, pose, jaw = refine(b,p,face,g,np.ones(16),np.arange(16)==9,names,30)
        self.assertAlmostEqual(jaw[6],.09)
        self.assertGreater(result[6,0],0)
        self.assertEqual(result[6,1],0)
        self.assertAlmostEqual(pose[8,1],4.5)
        self.assertEqual(pose[9,0],60)
        self.assertFalse(jaw[9:].any())
        self.assertFalse(b.any())


if __name__ == '__main__':
    unittest.main()
