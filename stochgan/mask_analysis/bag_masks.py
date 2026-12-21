"""All GateNet masks (/adr/perception/mask) and the FC attitude from the 2026-11-24 bag -> bag_masks.npz"""
import pathlib; ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "direct_motor_control").is_dir())
import sqlite3
import numpy as np
from rosbags.typesys import Stores, get_typestore

DB = f"{ROOT}/local_only/teammate_adr_ros/flight_logs/20261124_060153_506930_real/bag/bag_0.db3"
ts = get_typestore(Stores.ROS2_HUMBLE)
con = sqlite3.connect("file:" + DB + "?mode=ro", uri=True)
topics = {n: (i, t) for i, n, t in con.execute("SELECT id, name, type FROM topics")}
t0 = con.execute("SELECT MIN(timestamp) FROM messages").fetchone()[0]


def read(name):
    tid, ty = topics[name]
    for t, data in con.execute("SELECT timestamp, data FROM messages WHERE topic_id=? ORDER BY timestamp", (tid,)):
        yield (t - t0) / 1e9, ts.deserialize_cdr(bytes(data), ty)


T, M = [], []
for t, m in read("/adr/perception/mask"):
    T.append(t)
    M.append(np.frombuffer(m.data, np.uint8).reshape(m.height, m.step)[:, :m.width].copy())
TI, Q = [], []
for t, m in read("/adr/telemetry/imu"):
    q = m.orientation
    TI.append(t); Q.append([q.w, q.x, q.y, q.z])
M = np.stack(M)
print("masks", M.shape, M.dtype, np.unique(M)[:5], "t", round(T[0], 1), "->", round(T[-1], 1))
np.savez_compressed(f"{ROOT}/stochgan/mask_analysis/bag_masks.npz", t=np.array(T), masks=M,
                    t_imu=np.array(TI), q_fc=np.array(Q))
