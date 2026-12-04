"""hf-mirror 并行分块下载器（单线程被限流 ~43KB/s 时用）。12 线程 × Range。"""
import os
import sys
import threading
import urllib.request

URL = sys.argv[1]
DST = sys.argv[2]
NTHREADS = 12
PART_DIR = DST + ".parts"

req = urllib.request.Request(URL, method="HEAD", headers={"User-Agent": "Mozilla/5.0"})
with urllib.request.urlopen(req, timeout=60) as r:
    total = int(r.headers["Content-Length"])
print("total:", total)

os.makedirs(PART_DIR, exist_ok=True)
chunk = (total + NTHREADS - 1) // NTHREADS


def fetch(i: int):
    lo, hi = i * chunk, min((i + 1) * chunk - 1, total - 1)
    part = os.path.join(PART_DIR, f"part{i:02d}")
    expect = hi - lo + 1
    for attempt in range(50):
        if os.path.exists(part) and os.path.getsize(part) >= expect:
            print(f"part{i:02d} done (cached)")
            return
        head = 0
        if os.path.exists(part):
            head = os.path.getsize(part)
        if head >= expect:
            return
        try:
            rr = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0",
                                                      "Range": f"bytes={lo + head}-{hi}"})
            with urllib.request.urlopen(rr, timeout=120) as r, open(part, "ab") as f:
                while True:
                    b = r.read(1 << 20)
                    if not b:
                        break
                    f.write(b)
        except Exception as e:
            print(f"part{i:02d} attempt {attempt}: {type(e).__name__} {e} (at {os.path.getsize(part) if os.path.exists(part) else 0})")
            import time
            time.sleep(3)
    got = os.path.getsize(part)
    print(f"part{i:02d}: {got}/{expect}" + (" OK" if got == expect else " INCOMPLETE"))


threads = [threading.Thread(target=fetch, args=(i,)) for i in range(NTHREADS)]
for t in threads:
    t.start()
for t in threads:
    t.join()

sizes = [os.path.getsize(os.path.join(PART_DIR, f"part{i:02d}")) for i in range(NTHREADS)]
if sum(sizes) != total:
    print("INCOMPLETE, aborting merge")
    sys.exit(1)
with open(DST, "wb") as out:
    for i in range(NTHREADS):
        with open(os.path.join(PART_DIR, f"part{i:02d}"), "rb") as f:
            while True:
                b = f.read(1 << 22)
                if not b:
                    break
                out.write(b)
print("merged:", os.path.getsize(DST))
