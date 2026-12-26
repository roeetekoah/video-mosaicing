import numpy as np
import pytest
from video_mosaicing.cut import difference_curve, strongest_pair


def test_hard_cut_after_a_change_in_exposure():
    a = np.arange(24).reshape(4, 6, 1).repeat(3, axis=2) / 40
    scores = difference_curve(iter([a, a + .25, a[::-1], a[::-1]]))
    assert scores[0] == scores[2] == 0
    assert strongest_pair(scores) == (1, 2)


def test_first_tie_and_short_video():
    assert strongest_pair([0.5, 0.5]) == (0, 1)
    with pytest.raises(ValueError):
        strongest_pair(difference_curve([]))
