import sys
sys.path.insert(0, "scripts")
import arm_replay as rp


def test_stats_per_mode():
    ns = 20_000_000  # 50 Hz
    states = []
    for i in range(10):
        states.append({"host_ts_ns": i * ns, "mode": "hold", "q": [0.0] * 7, "q_cmd": [0.01] + [0.0] * 6, "safety": []})
    for i in range(10, 20):
        states.append({"host_ts_ns": i * ns, "mode": "scripted", "q": [0.0, 0.001 * (i - 10)] + [0.0] * 5, "q_cmd": None, "safety": ["max_step"] if i == 15 else []})
    st = rp.stats(states)
    assert st["hold"]["ticks"] == 10 and st["hold"]["max_err_deg"] > 0.57 and st["hold"]["peak_vel_rad_s"] == 0.0
    assert st["scripted"]["ticks"] == 10 and st["scripted"]["max_err_deg"] is None
    assert abs(st["scripted"]["peak_vel_rad_s"] - 0.05) < 1e-6 and st["scripted"]["safety"] == {"max_step": 1}
