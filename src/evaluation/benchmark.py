"""Model size and CPU inference speed."""
import time
from common_eval import *

d = load("main"); X = d["X"][:1000]
out = {}
for n in NAMES[1:]:
    m = NETS[n](); m.load_state_dict(torch.load(MODELS / f"{n}_best.pt", map_location="cpu")); m.eval()
    with torch.no_grad():
        m(torch.from_numpy(X[:8]))
        times = []
        for _ in range(3):
            t = time.time()
            for i in range(0, 1000, 256): m(torch.from_numpy(X[i:i + 256]))
            times.append(time.time() - t)
    sec = float(np.median(times))
    out[n] = {"parameters": sum(p.numel() for p in m.parameters()), "size_kb": round((MODELS / f"{n}_best.pt").stat().st_size / 1024),
              "cpu_seconds_per_1000_meters": round(sec, 3), "meters_per_second": int(1000 / sec)}
    print(n, out[n])
save(out, "benchmark.json")
