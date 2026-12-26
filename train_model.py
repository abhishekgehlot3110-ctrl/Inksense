"""NumPy-only CNN for InkSense (MNIST + EMNIST byclass). Writes model/weights.bin"""
import os, gzip, zipfile, urllib.request
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as windows
from PIL import Image

SAMPLES, EPOCHS, BATCH = 300_000, 6, 128   # raise for better accuracy (slower)
MNIST = "https://ossci-datasets.s3.amazonaws.com/mnist/"
EMNIST = "https://biometrics.nist.gov/cs_links/EMNIST/gzip.zip"

def fetch(url, name):
    path = os.path.join("data", name)
    if not os.path.exists(path):
        print("Downloading", name, "(please wait)")
        urllib.request.urlretrieve(url, path + ".part")
        os.replace(path + ".part", path)
    return path

def idx(raw):
    a = np.frombuffer(gzip.decompress(raw), np.uint8)
    n = a[3]
    shape = [int.from_bytes(a[4+4*i:8+4*i].tobytes(), "big") for i in range(n)]
    return a[4+4*n:].reshape(shape)

def load(split):  # split: "train" or "t10k"/"test"
    m = "train" if split == "train" else "t10k"
    e = "train" if split == "train" else "test"
    X = [idx(open(fetch(MNIST+f, f), "rb").read()) for f in (f"{m}-images-idx3-ubyte.gz", f"{m}-labels-idx1-ubyte.gz")]
    with zipfile.ZipFile(fetch(EMNIST, "emnist.zip")) as z:
        ex = idx(z.read(f"gzip/emnist-byclass-{e}-images-idx3-ubyte.gz")).transpose(0, 2, 1)
        ey = idx(z.read(f"gzip/emnist-byclass-{e}-labels-idx1-ubyte.gz"))
    return np.concatenate([X[0], ex]), np.concatenate([X[1], ey])

def prep(a):  # must match preprocess() in index.html
    a = np.where(a < 60, 0, a).astype(np.uint8)
    y, x = np.nonzero(a)
    out = Image.new("L", (28, 28))
    if len(x):
        c = Image.fromarray(a[y.min():y.max()+1, x.min():x.max()+1])
        s = 20 / max(c.size)
        c = c.resize((max(1, round(c.width*s)), max(1, round(c.height*s))), Image.BILINEAR)
        out.paste(c, ((28-c.width)//2, (28-c.height)//2))
    return np.asarray(out, np.uint8)

rng = np.random.default_rng(0)
def init(*shape):
    return (rng.standard_normal(shape) * np.sqrt(2 / np.prod(shape[:-1]))).astype(np.float32)
# same order and layout as the TensorFlow.js model in index.html
P = [init(3,3,1,32), np.zeros(32, np.float32), init(3,3,32,64), np.zeros(64, np.float32),
     init(1600,256), np.zeros(256, np.float32), init(256,62), np.zeros(62, np.float32)]

def conv(x, k, b):
    p = windows(x, (3,3), axis=(1,2)).transpose(0,1,2,4,5,3)
    p = p.reshape(*p.shape[:3], -1)
    return np.maximum(p @ k.reshape(-1, k.shape[-1]) + b, 0), p

def conv_back(d, p, k, shape, need_input=True):
    f = p.reshape(-1, p.shape[-1]); g = d.reshape(-1, d.shape[-1])
    gk, gb = (f.T @ g).reshape(k.shape), g.sum(0)
    if not need_input: return None, gk, gb
    dp = (d @ k.reshape(-1, k.shape[-1]).T).reshape(*d.shape[:3], 3, 3, shape[-1])
    dx = np.zeros(shape, np.float32)
    for i in range(3):
        for j in range(3):
            dx[:, i:i+d.shape[1], j:j+d.shape[2]] += dp[:, :, :, i, j]
    return dx, gk, gb

def pool(x):
    n, h, w, c = x.shape
    b = x[:, :h//2*2, :w//2*2].reshape(n, h//2, 2, w//2, 2, c)
    out = b.max((2,4))
    return out, (b == out[:, :, None, :, None], x.shape)

def pool_back(d, cache):
    mask, shape = cache
    n, h, w, c = shape
    dx = np.zeros(shape, np.float32)
    dx[:, :h//2*2, :w//2*2] = (mask * d[:, :, None, :, None]).reshape(n, h//2*2, w//2*2, c)
    return dx

def step(x, y=None):
    a, p1 = conv(x, P[0], P[1]); a2, m1 = pool(a)
    b, p2 = conv(a2, P[2], P[3]); b2, m2 = pool(b)
    f = b2.reshape(len(x), -1)
    h = np.maximum(f @ P[4] + P[5], 0)
    keep = 1 if y is None else (rng.random(h.shape) > 0.3).astype(np.float32) / 0.7
    hd = h * keep
    z = hd @ P[6] + P[7]
    z -= z.max(1, keepdims=True)
    pr = np.exp(z); pr /= pr.sum(1, keepdims=True)
    if y is None: return pr
    loss = -np.log(pr[np.arange(len(y)), y] + 1e-9).mean()
    d = pr.copy(); d[np.arange(len(y)), y] -= 1; d /= len(y)
    g = [None]*8
    g[6], g[7] = hd.T @ d, d.sum(0)
    dh = (d @ P[6].T) * keep * (h > 0)
    g[4], g[5] = f.T @ dh, dh.sum(0)
    db = pool_back((dh @ P[4].T).reshape(b2.shape), m2) * (b > 0)
    da2, g[2], g[3] = conv_back(db, p2, P[2], a2.shape)
    da = pool_back(da2, m1) * (a > 0)
    _, g[0], g[1] = conv_back(da, p1, P[0], x.shape, False)
    return loss, g

def tensor(a):
    return a.astype(np.float32)[..., None] / 255

M, V, t = [np.zeros_like(p) for p in P], [np.zeros_like(p) for p in P], 0
def adam(g, lr=0.001):
    global t
    t += 1
    for p, gr, m, v in zip(P, g, M, V):
        m += 0.1 * (gr - m); v += 0.001 * (gr*gr - v)
        p -= lr * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1e-8)

def main():
    os.makedirs("data", exist_ok=True); os.makedirs("model", exist_ok=True)
    X, Y = load("train"); Xt, Yt = load("test")
    w = 1 / np.sqrt(np.bincount(Y)[Y])
    pick = rng.choice(len(X), min(SAMPLES, len(X)), replace=False, p=w / w.sum())
    test = rng.choice(len(Xt), min(10000, len(Xt)), replace=False)
    print("Preparing images...")
    x, y = np.stack([prep(X[i]) for i in pick]), Y[pick]
    xt, yt = np.stack([prep(Xt[i]) for i in test]), Yt[test]
    for e in range(EPOCHS):
        order = rng.permutation(len(x))
        for n, s in enumerate(range(0, len(x), BATCH)):
            i = order[s:s+BATCH]
            loss, g = step(tensor(x[i]), y[i])
            adam(g, 0.001 if e < EPOCHS-1 else 0.0003)
            if n % 100 == 0: print(f"epoch {e+1}/{EPOCHS} batch {n}/{len(x)//BATCH} loss {loss:.3f}", flush=True)
        acc = np.mean(np.concatenate([step(tensor(xt[s:s+500])).argmax(1) for s in range(0, len(xt), 500)]) == yt)
        print(f"Test accuracy: {acc:.1%}")
        np.concatenate([p.ravel() for p in P]).astype("<f4").tofile("model/weights.bin")
    print("Saved model/weights.bin")

if __name__ == "__main__":
    main()
