"""Camera frames (/adr/monitor/image/compressed) at the static take-off pose -> monitor_*.jpg"""
import pathlib; ROOT = next(p for p in pathlib.Path(__file__).resolve().parents if (p / "direct_motor_control").is_dir())
import sqlite3
from rosbags.typesys import Stores, get_typestore
DB = f"{ROOT}/local_only/teammate_adr_ros/flight_logs/20261124_060153_506930_real/bag/bag_0.db3"
ts = get_typestore(Stores.ROS2_HUMBLE)
con = sqlite3.connect("file:" + DB + "?mode=ro", uri=True)
topics = {n: (i, t) for i, n, t in con.execute("SELECT id, name, type FROM topics")}
t0 = con.execute("SELECT MIN(timestamp) FROM messages").fetchone()[0]
tid, ty = topics["/adr/monitor/image/compressed"]
want = [250.0, 270.0]
for t, data in con.execute("SELECT timestamp, data FROM messages WHERE topic_id=? ORDER BY timestamp", (tid,)):
    s = (t - t0) / 1e9
    if want and s >= want[0]:
        m = ts.deserialize_cdr(bytes(data), ty)
        open(f"{ROOT}/stochgan/mask_analysis/monitor_{int(want[0])}.jpg", "wb").write(bytes(m.data))
        print(s, m.format, len(m.data))
        want.pop(0)
    if not want:
        break
