#!/usr/bin/env python3
"""Extract HKU event-camera ROS1 bags into plain files.

    python scripts/extract_bags.py <bag> [<bag> ...] -o <out_root>

Needs ROS1's `rosbag`, so run it outside the main environment, with a Python that has
rosbag, numpy, cv2 and h5py. Then run `python scripts/preprocess.py --dataset hku_mono`
(or `hku_stereo`); see the HKU section of DATASETS.md.

Writes, per bag, under <out_root>/<bagname>/:

    <sensor>/images/%06d.png           frames
    <sensor>/images.txt                "<timestamp_sec> images/%06d.png" per line
    <sensor>/timestamps.txt            one timestamp (s) per frame
    <sensor>/events.h5                 x, y, t (ns), p, plus a per-packet index
    <sensor>/imu.csv
    <topic_with_underscores>.csv       timestamp,px,py,pz,qw,qx,qy,qz
    <topic_with_underscores>_tum.txt   t px py pz qx qy qz qw (TUM)
    info.txt                           rosbag info and an extraction summary

<sensor> is the first topic component (/davis346/events -> davis346/).
"""

import argparse
import os
import struct
import sys
import time

import cv2
import h5py
import numpy as np
import rosbag

# dvs_msgs/Event: uint16 x, uint16 y, uint32 sec, uint32 nsec, uint8 p (13 bytes).
# Messages are parsed from their raw bytes to avoid one genpy object per event.
EVENT_DTYPE = np.dtype([("x", "<u2"), ("y", "<u2"), ("sec", "<u4"), ("nsec", "<u4"), ("p", "u1")])
assert EVENT_DTYPE.itemsize == 13

_HEADER_PRE = struct.Struct("<IIII")  # seq, stamp.sec, stamp.nsec, len(frame_id)
_U32 = struct.Struct("<I")
_U32X2 = struct.Struct("<II")


def _skip_header(data, off=0):
    """Return (offset past std_msgs/Header, stamp_ns)."""
    _seq, secs, nsecs, fid_len = _HEADER_PRE.unpack_from(data, off)
    return off + _HEADER_PRE.size + fid_len, secs * 1_000_000_000 + nsecs


def parse_event_array(data):
    """dvs_msgs/EventArray -> (stamp_ns, height, width, structured event array)."""
    off, stamp_ns = _skip_header(data)
    height, width = _U32X2.unpack_from(data, off)
    off += 8
    (n,) = _U32.unpack_from(data, off)
    off += 4
    events = np.frombuffer(data, dtype=EVENT_DTYPE, count=n, offset=off)
    return stamp_ns, height, width, events


def parse_imu(data):
    """sensor_msgs/Imu -> (stamp_ns, (qx,qy,qz,qw), (wx,wy,wz), (ax,ay,az))."""
    off, stamp_ns = _skip_header(data)
    # orientation quat (4d) + 9d cov, angular_velocity (3d) + 9d cov,
    # linear_acceleration (3d) + 9d cov
    vals = np.frombuffer(data, dtype="<f8", count=4 + 9 + 3 + 9 + 3 + 9, offset=off)
    quat = vals[0:4]  # x, y, z, w
    gyro = vals[13:16]
    accel = vals[25:28]
    return stamp_ns, quat, gyro, accel


def parse_pose_stamped(data):
    """geometry_msgs/PoseStamped -> (stamp_ns, (px,py,pz), (qx,qy,qz,qw))."""
    off, stamp_ns = _skip_header(data)
    vals = np.frombuffer(data, dtype="<f8", count=7, offset=off)
    return stamp_ns, vals[0:3], vals[3:7]


def parse_odometry(data):
    """nav_msgs/Odometry -> (stamp_ns, (px,py,pz), (qx,qy,qz,qw)).

    Header, then child_frame_id (string), then PoseWithCovariance whose first
    7 float64 are position + orientation.
    """
    off, stamp_ns = _skip_header(data)
    (cfid_len,) = _U32.unpack_from(data, off)
    off += 4 + cfid_len
    vals = np.frombuffer(data, dtype="<f8", count=7, offset=off)
    return stamp_ns, vals[0:3], vals[3:7]


POSE_PARSERS = {
    "geometry_msgs/PoseStamped": parse_pose_stamped,
    "nav_msgs/Odometry": parse_odometry,
}


def parse_image(data):
    """sensor_msgs/Image -> (stamp_ns, ndarray) for mono8/bgr8/rgb8/bayer."""
    off, stamp_ns = _skip_header(data)
    height, width = _U32X2.unpack_from(data, off)
    off += 8
    (enc_len,) = _U32.unpack_from(data, off)
    off += 4
    encoding = data[off : off + enc_len].decode()
    off += enc_len
    off += 1  # is_bigendian
    (step,) = _U32.unpack_from(data, off)
    off += 4
    (nbytes,) = _U32.unpack_from(data, off)
    off += 4
    buf = np.frombuffer(data, dtype=np.uint8, count=nbytes, offset=off)

    if encoding == "mono8":
        img = buf.reshape(height, step)[:, :width]
    elif encoding in ("bgr8", "rgb8"):
        img = buf.reshape(height, step)[:, : width * 3].reshape(height, width, 3)
        if encoding == "rgb8":
            img = img[:, :, ::-1]
    elif encoding == "mono16":
        img = buf.view("<u2").reshape(height, step // 2)[:, :width]
    elif encoding.startswith("bayer_"):
        raw = buf.reshape(height, step)[:, :width]
        code = {
            "bayer_rggb8": cv2.COLOR_BayerBG2BGR,
            "bayer_bggr8": cv2.COLOR_BayerRG2BGR,
            "bayer_gbrg8": cv2.COLOR_BayerGR2BGR,
            "bayer_grbg8": cv2.COLOR_BayerGB2BGR,
        }[encoding]
        img = cv2.cvtColor(raw, code)
    else:
        raise ValueError("unsupported image encoding: %s" % encoding)
    return stamp_ns, np.ascontiguousarray(img)


class EventWriter:
    """Append-only HDF5 writer for an event stream."""

    CHUNK = 1 << 20  # 1 Mi events per chunk

    def __init__(self, path, compression):
        self.f = h5py.File(path, "w")
        kw = {}
        if compression == "lzf":
            kw = dict(compression="lzf")
        elif compression == "gzip":
            kw = dict(compression="gzip", compression_opts=1, shuffle=True)
        mk = lambda name, dt: self.f.create_dataset(  # noqa: E731
            name, shape=(0,), maxshape=(None,), dtype=dt, chunks=(self.CHUNK,), **kw
        )
        self.x = mk("x", "<u2")
        self.y = mk("y", "<u2")
        self.t = mk("t", "<i8")  # nanoseconds since epoch
        self.p = mk("p", "u1")
        # per-packet index: header stamp and index of that packet's first event
        self.ms_t = self.f.create_dataset(
            "ms_t", shape=(0,), maxshape=(None,), dtype="<i8", chunks=(4096,)
        )
        self.ms_i = self.f.create_dataset(
            "ms_i", shape=(0,), maxshape=(None,), dtype="<i8", chunks=(4096,)
        )
        self.n = 0
        self.n_ms = 0
        self.height = self.width = 0
        self._buf = []
        self._buf_n = 0
        self._ms_buf_t = []
        self._ms_buf_i = []

    def add(self, stamp_ns, height, width, events):
        """Buffer one EventArray packet; flush once enough events accumulate."""
        self.height, self.width = height, width
        self._ms_buf_t.append(stamp_ns)
        self._ms_buf_i.append(self.n + self._buf_n)
        self._buf.append(events)
        self._buf_n += len(events)
        if self._buf_n >= 4 * self.CHUNK:
            self._flush()

    def _flush(self):
        """Append the buffered events and packet index to the datasets."""
        if self._ms_buf_t:
            k = len(self._ms_buf_t)
            self.ms_t.resize((self.n_ms + k,))
            self.ms_i.resize((self.n_ms + k,))
            self.ms_t[self.n_ms :] = np.asarray(self._ms_buf_t, dtype="<i8")
            self.ms_i[self.n_ms :] = np.asarray(self._ms_buf_i, dtype="<i8")
            self.n_ms += k
            self._ms_buf_t = []
            self._ms_buf_i = []
        if not self._buf_n:
            return
        ev = np.concatenate(self._buf) if len(self._buf) > 1 else self._buf[0]
        m = len(ev)
        new = self.n + m
        for ds, col in ((self.x, "x"), (self.y, "y"), (self.p, "p")):
            ds.resize((new,))
            ds[self.n :] = ev[col]
        self.t.resize((new,))
        self.t[self.n :] = ev["sec"].astype("<i8") * 1_000_000_000 + ev["nsec"]
        self.n = new
        self._buf = []
        self._buf_n = 0

    def close(self, topic, bag_name):
        """Flush, record the stream attributes and close the file."""
        self._flush()
        self.f.attrs["topic"] = topic
        self.f.attrs["bag"] = bag_name
        self.f.attrs["height"] = self.height
        self.f.attrs["width"] = self.width
        self.f.attrs["num_events"] = self.n
        self.f.attrs["num_packets"] = self.n_ms
        self.f.attrs["t_unit"] = "nanoseconds since unix epoch"
        if self.n:
            self.f.attrs["t_start"] = int(self.t[0])
            self.f.attrs["t_end"] = int(self.t[self.n - 1])
        self.f.close()


class CsvWriter:
    """Buffered CSV writer that counts the rows it writes."""

    def __init__(self, path, header):
        self.f = open(path, "w", buffering=1 << 20)
        self.f.write(header + "\n")
        self.n = 0

    def write(self, line):
        self.f.write(line)
        self.n += 1

    def close(self):
        self.f.close()


def extract_bag(
    bag_path,
    out_root,
    compression="lzf",
    png_level=3,
    limit_sec=None,
    skip_events=False,
    skip_images=False,
    image_match=None,
    quiet=False,
):
    """Extract the event, image, IMU and pose topics of one bag; return its output dir."""
    name = os.path.splitext(os.path.basename(bag_path))[0]
    out = os.path.join(out_root, name)
    t_wall = time.time()

    bag = rosbag.Bag(bag_path, "r")
    type_by_topic = {c.topic: c.datatype for c in bag._get_connections()}

    event_topics = sorted(t for t, d in type_by_topic.items() if d == "dvs_msgs/EventArray")
    image_topics = sorted(t for t, d in type_by_topic.items() if d == "sensor_msgs/Image")
    imu_topics = sorted(t for t, d in type_by_topic.items() if d == "sensor_msgs/Imu")
    pose_topics = sorted(t for t, d in type_by_topic.items() if d in POSE_PARSERS)

    if skip_events:
        event_topics = []
    if skip_images:
        image_topics = []
    elif image_match:
        image_topics = [t for t in image_topics if any(m in t for m in image_match)]

    def sensor_dir(topic):
        """/davis346/events -> <out>/davis346 ; fall back to a flat name."""
        parts = [p for p in topic.split("/") if p]
        d = os.path.join(out, parts[0]) if len(parts) > 1 else out
        os.makedirs(d, exist_ok=True)
        return d

    os.makedirs(out, exist_ok=True)

    ev_writers, img_state, imu_writers, pose_writers, pose_tum = {}, {}, {}, {}, {}

    for topic in event_topics:
        ev_writers[topic] = EventWriter(os.path.join(sensor_dir(topic), "events.h5"), compression)
    for topic in image_topics:
        d = sensor_dir(topic)
        img_dir = os.path.join(d, "images")
        os.makedirs(img_dir, exist_ok=True)
        img_state[topic] = {
            "dir": img_dir,
            "list": open(os.path.join(d, "images.txt"), "w", buffering=1 << 16),
            "ts": open(os.path.join(d, "timestamps.txt"), "w", buffering=1 << 16),
            "n": 0,
        }
    for topic in imu_topics:
        imu_writers[topic] = CsvWriter(
            os.path.join(sensor_dir(topic), "imu.csv"),
            "#timestamp[ns],wx[rad/s],wy[rad/s],wz[rad/s],ax[m/s^2],ay[m/s^2],az[m/s^2]",
        )
    for topic in pose_topics:
        base = topic.strip("/").replace("/", "_")
        pose_writers[topic] = CsvWriter(
            os.path.join(out, base + ".csv"),
            "#timestamp[ns],px[m],py[m],pz[m],qw,qx,qy,qz",
        )
        pose_tum[topic] = open(os.path.join(out, base + "_tum.txt"), "w", buffering=1 << 16)

    wanted = list(ev_writers) + list(img_state) + list(imu_writers) + list(pose_writers)
    png_params = [cv2.IMWRITE_PNG_COMPRESSION, png_level]

    t_end = None
    if limit_sec is not None:
        import rospy

        t_end = rospy.Time.from_sec(bag.get_start_time() + limit_sec)

    n_msg = 0
    for topic, (_dt, data, _md5, _pos, _pyt), _t in bag.read_messages(
        topics=wanted, raw=True, end_time=t_end
    ):
        n_msg += 1
        w = ev_writers.get(topic)
        if w is not None:
            w.add(*parse_event_array(data))
            continue
        st = img_state.get(topic)
        if st is not None:
            stamp_ns, img = parse_image(data)
            fn = "%06d.png" % st["n"]
            cv2.imwrite(os.path.join(st["dir"], fn), img, png_params)
            ts = stamp_ns / 1e9
            st["list"].write("%.9f images/%s\n" % (ts, fn))
            st["ts"].write("%.9f\n" % ts)
            st["n"] += 1
            continue
        c = imu_writers.get(topic)
        if c is not None:
            stamp_ns, _q, g, a = parse_imu(data)
            c.write(
                "%d,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g\n"
                % (stamp_ns, g[0], g[1], g[2], a[0], a[1], a[2])
            )
            continue
        c = pose_writers.get(topic)
        if c is not None:
            stamp_ns, pos, q = POSE_PARSERS[type_by_topic[topic]](data)
            c.write(
                "%d,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g,%.9g\n"
                % (stamp_ns, pos[0], pos[1], pos[2], q[3], q[0], q[1], q[2])
            )
            pose_tum[topic].write(
                "%.9f %.9g %.9g %.9g %.9g %.9g %.9g %.9g\n"
                % (stamp_ns / 1e9, pos[0], pos[1], pos[2], q[0], q[1], q[2], q[3])
            )
            continue

        if not quiet and n_msg % 200000 == 0:
            print("  [%s] %d msgs, %.0fs" % (name, n_msg, time.time() - t_wall), flush=True)

    summary = []
    for topic, w in ev_writers.items():
        w.close(topic, name)
        summary.append(
            "%-24s %13d events, %7d packets, %dx%d" % (topic, w.n, w.n_ms, w.width, w.height)
        )
    for topic, st in img_state.items():
        st["list"].close()
        st["ts"].close()
        summary.append("%-24s %13d images" % (topic, st["n"]))
    for topic, c in imu_writers.items():
        c.close()
        summary.append("%-24s %13d imu samples" % (topic, c.n))
    for topic, c in pose_writers.items():
        c.close()
        pose_tum[topic].close()
        summary.append("%-24s %13d poses" % (topic, c.n))

    info = str(bag)
    bag.close()

    elapsed = time.time() - t_wall
    with open(os.path.join(out, "info.txt"), "w") as f:
        f.write("# rosbag info\n%s\n\n# extracted\n" % info)
        f.write("\n".join(sorted(summary)))
        f.write(
            "\n\nsource: %s\nextraction time: %.1f s\nevent compression: %s\n"
            % (bag_path, elapsed, compression)
        )

    print("[done] %-26s %6.1f min  %d msgs" % (name, elapsed / 60.0, n_msg), flush=True)
    for line in sorted(summary):
        print("       " + line, flush=True)
    return out


def main():
    """Extract each bag in turn; a bag that fails is reported and skipped."""
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("bags", nargs="+", help="bag files to extract")
    ap.add_argument("-o", "--out", required=True, help="output root directory")
    ap.add_argument(
        "--compression",
        choices=["lzf", "gzip", "none"],
        default="lzf",
        help="HDF5 compression of the extracted events",
    )
    ap.add_argument("--png-level", type=int, default=3, help="PNG compression 0-9")
    ap.add_argument(
        "--limit-sec",
        type=float,
        default=None,
        help="only extract the first N seconds (for testing)",
    )
    ap.add_argument("--skip-events", action="store_true", help="do not extract events")
    ap.add_argument("--skip-images", action="store_true", help="do not extract images")
    ap.add_argument(
        "--image-match",
        default=None,
        help="comma-separated substrings; only extract images from "
        "matching topics (e.g. 'davis_left')",
    )
    args = ap.parse_args()
    image_match = args.image_match.split(",") if args.image_match else None

    for i, b in enumerate(args.bags, 1):
        print("=== (%d/%d) %s" % (i, len(args.bags), b), flush=True)
        try:
            extract_bag(
                b,
                args.out,
                compression=args.compression,
                png_level=args.png_level,
                limit_sec=args.limit_sec,
                skip_events=args.skip_events,
                skip_images=args.skip_images,
                image_match=image_match,
            )
        except Exception as e:  # keep going through the remaining bags
            print("[FAIL] %s: %s: %s" % (b, type(e).__name__, e), flush=True)
            import traceback

            traceback.print_exc()
    return 0


if __name__ == "__main__":
    sys.exit(main())
