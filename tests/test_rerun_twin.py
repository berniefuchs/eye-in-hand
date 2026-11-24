import numpy as np
import pytest

rr = pytest.importorskip("rerun")
from eih.rerun_arm import log_estimates, log_tag_observation, log_tag_truth  # noqa: E402


def test_twin_entities_log_to_file(tmp_path):
    rr.init("eih_test", recording_id="test")
    rr.save(str(tmp_path / "t.rrd"))
    log_tag_truth(rr, np.array([0.9, 0.0, 0.05]), size_m=0.08)
    P = np.diag([0.01, 0.004, 0.0025])
    for k in range(5):
        ts = 1_000_000_000 + k * 20_000_000
        log_tag_observation(rr, ts, np.array([0.5, 0, 0.2]), np.eye(3), np.array([0.0, 0.0, 0.45]))
        log_estimates(rr, ts, {"ekf": (np.array([0.9 + 0.01 * k, 0, 0.05]), P), "observer": (np.array([0.95, 0, 0.05]), None)}, np.array([0.9, 0, 0.05]))
    log_tag_observation(rr, 2_000_000_000, np.array([0.5, 0, 0.2]), np.eye(3), None)   # lost tag -> clears
    rr.disconnect()
    assert (tmp_path / "t.rrd").stat().st_size > 1000
