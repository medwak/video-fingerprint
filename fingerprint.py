#!/usr/bin/env python3
"""Detect registered (copyrighted) video/audio inside a file or live stream.

  python3 fingerprint.py register movie.mp4 --title "My Movie"
  python3 fingerprint.py check upload.mp4
  python3 fingerprint.py check https://host/live/index.m3u8
  python3 fingerprint.py list

Needs ffmpeg, numpy, scipy.
"""
import argparse, json, sqlite3, subprocess, sys, tempfile
from collections import Counter, defaultdict

import numpy as np
from scipy.fft import dctn
from scipy.ndimage import maximum_filter

DB = "fingerprints.db"
FPS = 2                  # video frames hashed per second
SR, HOP = 8000, 512      # audio sample rate and STFT step
MAX_BITS = 10            # max differing bits (of 64) for two frames to match
MIN_VIDEO_SEC = 4        # seconds of matching frames needed to flag
MIN_AUDIO_HITS = 25      # time-aligned audio hashes needed to flag


def db():
    con = sqlite3.connect(DB)
    con.executescript("""
      CREATE TABLE IF NOT EXISTS works(id INTEGER PRIMARY KEY, title TEXT UNIQUE);
      CREATE TABLE IF NOT EXISTS video(work INT, t REAL, hash TEXT);
      CREATE TABLE IF NOT EXISTS audio(work INT, t REAL, hash INT);
      CREATE INDEX IF NOT EXISTS ai ON audio(hash);
    """)
    return con


def ffmpeg(source, out_args, seconds=None):
    cmd = ["ffmpeg", "-v", "error", "-nostdin"]
    if seconds:
        cmd += ["-t", str(seconds)]
    return cmd + ["-i", source] + out_args


# ---------- video: 64-bit perceptual hash per frame ----------
def phash(frame):
    low = dctn(frame.astype(float), norm="ortho")[:8, :8].flatten()
    bits = low > np.median(low[1:])
    return int.from_bytes(np.packbits(bits).tobytes(), "big")


def video_hashes(source, seconds=None):
    args = ["-an", "-vf", f"fps={FPS},scale=32:32,format=gray", "-f", "rawvideo", "-"]
    run = subprocess.run(ffmpeg(source, args, seconds), capture_output=True)
    out = []
    for i in range(len(run.stdout) // 1024):
        f = np.frombuffer(run.stdout, np.uint8, 1024, i * 1024).reshape(32, 32)
        if f.std() > 8:                       # skip black / flat frames
            out.append((i / FPS, phash(f)))
    return out


# ---------- audio: spectral peak pairs (Shazam style) ----------
def audio_hashes(source, seconds=None, shifts=(0,)):
    args = ["-vn", "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"]
    run = subprocess.run(ffmpeg(source, args, seconds), capture_output=True)
    x = np.frombuffer(run.stdout[: len(run.stdout) // 2 * 2], np.int16).astype(float)
    out = []
    for shift in shifts:                      # query clips may start mid-window
        out += peak_hashes(x[shift:])
    return out


def peak_hashes(x):
    if len(x) < 1024:
        return []
    frames = np.lib.stride_tricks.sliding_window_view(x, 1024)[::HOP]
    spec = np.log1p(np.abs(np.fft.rfft(frames * np.hanning(1024), axis=1)))
    peaks = (spec == maximum_filter(spec, size=(15, 15))) & (spec > spec.mean() + spec.std())
    pts = np.argwhere(peaks)                  # (time, freq), sorted by time
    out = []
    for i, (t1, f1) in enumerate(pts):
        paired = 0
        for t2, f2 in pts[i + 1:]:
            dt = t2 - t1
            if dt > 60 or paired == 5:
                break
            if dt > 0:
                out.append((t1 * HOP / SR, (int(f1) << 20) | (int(f2) << 6) | int(dt)))
                paired += 1
    return out


def register(source, title):
    v, a = video_hashes(source), audio_hashes(source)
    if not v and not a:
        sys.exit("Could not read any video or audio from that source.")
    con = db()
    with con:
        try:
            wid = con.execute("INSERT INTO works(title) VALUES(?)", (title,)).lastrowid
        except sqlite3.IntegrityError:
            sys.exit(f"'{title}' is already registered.")
        con.executemany("INSERT INTO video VALUES(?,?,?)", [(wid, t, f"{h:016x}") for t, h in v])
        con.executemany("INSERT INTO audio VALUES(?,?,?)", [(wid, float(t), h) for t, h in a])
    print(f"Registered '{title}': {len(v)} video, {len(a)} audio hashes")


def match(v, a):
    """Return works whose content appears, time-aligned, in the query hashes."""
    con = db()
    found = defaultdict(dict)

    rows = con.execute("SELECT work, t, hash FROM video").fetchall()
    if rows and v:
        works = np.array([r[0] for r in rows])
        times = np.array([r[1] for r in rows])
        hashes = np.array([int(r[2], 16) for r in rows], dtype=np.uint64)
        votes = defaultdict(set)             # (work, offset) -> query times
        for qt, qh in v:
            x = hashes ^ np.uint64(qh)
            dist = np.unpackbits(x.view(np.uint8).reshape(-1, 8), axis=1).sum(1)
            for i in np.nonzero(dist <= MAX_BITS)[0]:
                votes[(int(works[i]), round(times[i] - qt))].add(qt)
        for (w, off) in list(votes):
            hits = votes[(w, off)]
            if len(hits) >= MIN_VIDEO_SEC * FPS:
                best = found[w].get("video")
                if not best or len(hits) / FPS > best["seconds"]:
                    found[w]["video"] = {"seconds": len(hits) / FPS, "offset": off}

    if a:
        qmap = defaultdict(list)
        for t, h in a:
            qmap[h].append(t)
        keys, votes = list(qmap), Counter()
        for i in range(0, len(keys), 900):
            chunk = keys[i:i + 900]
            sql = f"SELECT work, t, hash FROM audio WHERE hash IN ({','.join('?' * len(chunk))})"
            for w, t, h in con.execute(sql, chunk):
                for qt in qmap[h]:
                    votes[(w, round(float(t - qt)))] += 1
        for (w, off), n in votes.most_common():
            if n >= MIN_AUDIO_HITS and "audio" not in found[w]:
                found[w]["audio"] = {"hits": n, "offset": off}

    titles = dict(con.execute("SELECT id, title FROM works"))
    return [{"title": titles[w], **d} for w, d in found.items() if d]


def check(source, seconds=None):
    v, a = video_hashes(source, seconds), audio_hashes(source, seconds, range(0, HOP, HOP // 4))
    if not v and not a:
        raise RuntimeError("no readable video or audio")
    return match(v, a)


def check_live(url, window):
    """Cut the stream into windows and check each one until it ends."""
    with tempfile.TemporaryDirectory() as tmp:
        seg = subprocess.Popen(ffmpeg(url, [
            "-c", "copy", "-f", "segment", "-segment_time", str(window),
            "-segment_list", "pipe:1", "-segment_list_type", "flat", f"{tmp}/%06d.ts"]),
            stdout=subprocess.PIPE, text=True)
        flagged = False
        for name in seg.stdout:               # one line per finished segment
            path = f"{tmp}/{name.strip()}"
            try:
                hits = check(path)
                flagged = flagged or bool(hits)
                print(json.dumps({"segment": name.strip(), "matches": hits}), flush=True)
            except RuntimeError as e:
                print(json.dumps({"segment": name.strip(), "error": str(e)}), flush=True)
            subprocess.run(["rm", "-f", path])
        if seg.wait() != 0:
            sys.exit("Stream reading failed.")
    return flagged


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("register"); r.add_argument("source"); r.add_argument("--title", required=True)
    c = sub.add_parser("check"); c.add_argument("source")
    c.add_argument("--window", type=int, default=15, help="seconds per live segment")
    sub.add_parser("list")
    args = p.parse_args()

    if args.cmd == "register":
        register(args.source, args.title)
    elif args.cmd == "list":
        for row in db().execute("SELECT id, title FROM works"):
            print(*row)
    else:
        if args.source.startswith(("http://", "https://", "rtmp://", "rtsp://")):
            flagged = check_live(args.source, args.window)
        else:
            try:
                hits = check(args.source)
            except RuntimeError as e:
                sys.exit(f"Error: {e}")
            print(json.dumps({"matches": hits}, indent=2))
            flagged = bool(hits)
        sys.exit(2 if flagged else 0)         # exit code 2 = copyright match


if __name__ == "__main__":
    main()
