"""
PNG 画面诊断（纯 Python，无第三方依赖）：按网格输出亮度，判断过曝 / 欠曝 / 空画面。

    python3 tools/png_stats.py 图片.png [列数 行数]
"""
import struct
import sys
import zlib


def load(p):
    d = open(p, "rb").read()
    i, idat = 8, b""
    w = h = bd = ct = 0
    while i < len(d):
        n, = struct.unpack(">I", d[i:i + 4])
        t, c = d[i + 4:i + 8], d[i + 8:i + 8 + n]
        if t == b"IHDR":
            w, h, bd, ct = struct.unpack(">IIBB", c[:10])
        elif t == b"IDAT":
            idat += c
        i += 12 + n
    raw = zlib.decompress(idat)
    ch = {0: 1, 2: 3, 4: 2, 6: 4}[ct] * (bd // 8)
    st = w * ch
    rows, prev, p = [], bytearray(st), 0
    for _ in range(h):
        f = raw[p]
        line = bytearray(raw[p + 1:p + 1 + st])
        p += 1 + st
        for x in range(st):
            a = line[x - ch] if x >= ch else 0
            b = prev[x]
            c = prev[x - ch] if x >= ch else 0
            if f == 1:
                line[x] = (line[x] + a) & 255
            elif f == 2:
                line[x] = (line[x] + b) & 255
            elif f == 3:
                line[x] = (line[x] + (a + b) // 2) & 255
            elif f == 4:
                pa, pb, pc = abs(b - c), abs(a - c), abs(a + b - 2 * c)
                line[x] = (line[x] + (a if pa <= pb and pa <= pc else b if pb <= pc else c)) & 255
        rows.append(line)
        prev = line
    return w, h, ch, rows


def grid(p, gx=8, gy=6):
    w, h, ch, rows = load(p)
    out = []
    for j in range(gy):
        r = []
        for i in range(gx):
            s, n = 0, 0
            for y in range(j * h // gy, (j + 1) * h // gy, 3):
                row = rows[y]
                for x in range(i * w // gx, (i + 1) * w // gx, 3):
                    s += sum(row[x * ch:x * ch + min(3, ch)]) / min(3, ch)
                    n += 1
            r.append(s / max(n, 1))
        out.append(r)
    return out


if __name__ == "__main__":
    p = sys.argv[1]
    gx, gy = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 3 else (8, 6)
    g = grid(p, gx, gy)
    print(p)
    for r in g:
        print(" ".join(f"{v:4.0f}" for v in r))
