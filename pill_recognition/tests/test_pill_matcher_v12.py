import unittest

import cv2
import numpy as np
import torch

from pill_recognition.models.keypoints_v12 import consistency
from pill_recognition.models.pill_matcher_v10 import rerank
from pill_recognition.models.pill_matcher_v12 import PrintMatcher, extend, loss
from pill_recognition.models.registration_v12 import PATCH, PLANES, STATS, compare, detail, SCALES
from pill_recognition.training.train_pill_v12 import mix, predict


class PrintTests(unittest.TestCase):
    def test_consensus_and_empty_features(self):
        coords = np.array([-55+3j, 12+11j, -20-13j, 38-14j])
        axes = np.ones(4, complex)
        desc = np.eye(4, dtype=np.float32)
        ref = coords, axes, desc
        q = coords*.8j+4, axes*.8j, desc
        self.assertEqual(consistency(q, ref)[1], 4)
        self.assertEqual(consistency(q, (coords, axes, desc[:1])).sum(), 0)
        # Multiple orientations at a single location count only once.
        same = np.zeros(4, complex), axes, desc
        self.assertEqual(consistency(same, same)[1], 1)

    def test_registration_shift_and_rotation(self):
        image = np.full((72, 72), 155, np.uint8)
        cv2.putText(image, "42", (17, 46), cv2.FONT_HERSHEY_SIMPLEX, 1., 30, 2)
        image = image.astype(np.float32)
        color = np.array([[0., .1, -.1], [.3, -.1, -.2]])
        ref = np.stack(detail(image, 72))[:, 6:66, 6:66], np.ones((60, 60), np.float32), 1., color
        views = np.stack([detail(np.rot90(np.roll(image, 3, axis=1)), 72)] * len(SCALES))
        f = compare((views, 1., color[::-1]), ref)
        self.assertEqual(f.shape, (STATS+PLANES*PATCH**2,))
        self.assertTrue(np.isfinite(f).all())
        self.assertGreater(f[0], .99)
        self.assertEqual(f[14], 0.)

    def test_gradients_and_side_invariance(self):
        torch.manual_seed(21)
        model = PrintMatcher()
        x = torch.rand(2, 4, 2, 2, STATS+PLANES*PATCH**2)
        model.calibrate(x)
        loss(*model(x)).backward()
        for layer in (model.conv, model.color_head, model.print_head):
            grad = layer[0].weight.grad
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(float(grad.abs().sum()), 0)
        prior = np.array([[.8, .3], [.7, .5]])
        geo = torch.rand(2, 4, 2, 2, 4)*2
        result = mix(prior, *predict(model, x), geo, .01, 1., .2)
        for side in (2, 3):
            swapped = mix(prior, *predict(model, x.flip(side)), geo.flip(side), .01, 1., .2)
            np.testing.assert_allclose(swapped, result, atol=1e-6)

    def test_tail_can_win_without_forcing_the_target(self):
        head = np.arange(15)[None]
        prior = np.array([[1., .9, .8, .7, .6, .5]])
        np.testing.assert_array_equal(rerank(head, extend(prior, 15)), head)
        print_scores = torch.zeros(1, 15, 2, 2)
        points = torch.zeros(1, 15, 2, 2, 4)
        points[0, 7, 0, 0, 0] = 25
        result = mix(prior, print_scores, print_scores, points, .01, 1., .4)
        ranked = rerank(head, result)[0]
        self.assertEqual(ranked[0], 7)
        np.testing.assert_array_equal(np.sort(ranked), head[0])
