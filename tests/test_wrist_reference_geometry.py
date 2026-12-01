import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"label_export/pipeline"))
from recordings.wrist_geometry import projection_check, select_reference
from recordings.wrist_stability import GEOMETRY_GUARD, resolve


def test_fisheye_guard_uses_angle_and_rejects_boundary_or_missing_root():
    def project_x(point):
        return point[0] / point[2]
    for scale in (.2, 2.):
        position = np.array([4., 0., 1.]) * scale
        assert projection_check(position, position, project_x)["reasons"] == ["off_axis"]
    front = np.array([0., 0., .5])
    assert projection_check(front, front, project_x)["reasons"] == []
    assert projection_check(front, front + [.045, 0., 0.], project_x)["reasons"] == ["near_root_bound"]
    assert projection_check(front, front + [.06, 0., 0.], project_x)["reasons"] == ["no_bracket"]


@pytest.mark.parametrize(("healthy","expected","action"), [
    ([1427, 229],1427,None), ([229],229,"reselected"), ([],1427,"zero_shift"),
])
def test_decisions_are_sparse_and_retain_the_measured_anchor(healthy, expected, action):
    original, alt = {"sync":1427}, {"sync":229}
    calls=[]
    def check(sync):
        calls.append(sync)
        return dict(sync=sync, reasons=[] if sync in healthy else ["off_axis"])
    chosen, event = select_reference(original,[alt,original],check)
    assert chosen["sync"] == expected
    if action is None:
        assert calls == [1427] and event is None
    else:
        assert event["action"] == action and event["original_sync"] == 1427
        assert event["selected_sync"] == expected
        assert [trial["sync"] for trial in event["trials"]] == [1427,229]


def test_explicit_guard_validates_old_and_conflicting_settings():
    assert GEOMETRY_GUARD not in resolve({})
    assert resolve({GEOMETRY_GUARD:False})[GEOMETRY_GUARD] is False
    with pytest.raises(ValueError,match=GEOMETRY_GUARD):
        resolve({GEOMETRY_GUARD:True,"parameters":{GEOMETRY_GUARD:False}})
