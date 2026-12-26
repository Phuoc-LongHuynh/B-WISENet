"""B-WISENet | Training, validation and NMSE evaluation on CDL or TDL.

Requirements: Python 3.10+, PyTorch 2.5+, numpy, tqdm.
Run from a terminal or use !python main.py ... in a notebook.

    python main.py train --data-root data --channel TDL
    python main.py eval --data-root data --channel TDL --checkpoint runs/TDL/best.pt
    torchrun --standalone --nproc-per-node=2 main.py train --data-root data --channel CDL

Training automatically tests the best validation checkpoint unless --no-test is set.
For interrupted training, repeat the training command with --resume.
Each split contains cir_manifest.json and numbered cir_XXXXX.npz shards.
Point --data-root to the dataset root, e.g. data/TDL/train or data/TDL/TDL/train
both use --data-root data. Evaluation reads only the requested test splits.
"""

import argparse
import csv
import hashlib
import json
import math
import os
import time
import zipfile
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from datetime import timedelta
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from tqdm import tqdm


# --- Experiment defaults ---

LR, DROP_EVERY, DROP_FACTOR = 1e-3, 4, 0.5
SEED = 42
PILOT_MODE, PILOT_SYMBOLS = "tdd_ul", (2, 5, 8, 11)
TRAIN_SNR, VAL_SNRS = (-10.0, 25.0), (-10, 0, 10, 20)
TEST_SNRS = tuple(range(-10, 26, 5))
NRB, FREQ, TIME, K = 51, 12, 14, 32
NF, SCS = NRB * FREQ, 30e3
D, HEADS, L, HID_MASK, ERR_HID = 24, 4, 3, 16, 8
AUX_WEIGHT, ERROR_WEIGHT, CLIP_NORM = 0.3, 0.01, 1.0
DGMAX, EPS = 0.1, 1e-8
BLOCK_SLOTS = 128
CACHE_VAL = True
NUM_WORKERS, PREFETCH_FACTOR = 4, 3


# --- B-WISENet ---


def dct_matrix(n):
    k = torch.arange(n, dtype=torch.float64)[:, None]
    t = torch.arange(n, dtype=torch.float64)[None, :]
    d = math.sqrt(2 / n) * torch.cos(math.pi * (2 * t + 1) * k / (2 * n))
    d[0] = math.sqrt(1 / n)
    return d.float()


def he(layer, mult=1.0):
    nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
    with torch.no_grad():
        layer.weight.mul_(mult)
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)


class GBCA(nn.Module):
    """Geometry-biased cross-beam attention at each time-frequency position."""

    def __init__(self, d, heads):
        super().__init__()
        self.heads = heads
        self.dh = d // heads
        self.conv = nn.Conv2d(d, d, 3, padding=1)
        self.ln1 = nn.LayerNorm(d, eps=1e-5)
        self.ln2 = nn.LayerNorm(d, eps=1e-5)
        self.q = nn.Linear(d, d, bias=False)
        self.k = nn.Linear(d, d, bias=False)
        self.v = nn.Linear(d, d, bias=False)
        self.proj = nn.Linear(d, d)
        self.ff1 = nn.Linear(d, 2 * d)
        self.ff2 = nn.Linear(2 * d, d)
        self.alpha = nn.Parameter(torch.full((heads,), 0.5))
        he(self.conv, 0.5)
        for p in (self.q, self.k, self.v):
            nn.init.normal_(p.weight, std=1 / math.sqrt(d))
        nn.init.normal_(self.proj.weight, std=0.1 / math.sqrt(d))
        nn.init.zeros_(self.proj.bias)
        he(self.ff1)
        he(self.ff2, 0.1)

    def forward(self, e, dist):
        b, k, d, f, t = e.shape
        loc = e + F.gelu(self.conv(e.reshape(b * k, d, f, t))).reshape_as(e)
        tokens = loc.permute(0, 3, 4, 1, 2).reshape(b, f * t, k, d)
        norm = self.ln1(tokens)

        def to_heads(x):
            return x.reshape(b, f * t, k, self.heads, self.dh).permute(0, 1, 3, 2, 4)

        q, key, v = to_heads(self.q(norm)), to_heads(self.k(norm)), to_heads(self.v(norm))
        with torch.autocast(device_type=e.device.type, enabled=False):
            score = (q.float() @ key.float().transpose(-1, -2)) / math.sqrt(self.dh)
        bias = self.alpha.float().abs()[None, None, :, None, None] * dist[:, None, None, :, :]
        a = (score - bias).softmax(-1)
        z = (a.to(v.dtype) @ v).permute(0, 1, 3, 2, 4).reshape(b, f * t, k, d)
        z = tokens + self.proj(z)
        z = z + self.ff2(F.gelu(self.ff1(self.ln2(z))))
        return z.reshape(b, f, t, k, d).permute(0, 3, 4, 1, 2).contiguous()


class BWISENet(nn.Module):
    """Denoise normalized RBs with shape [B, 2K, 12, 14].

    Pass 1-based beam indices [B, K] and antenna counts [B]. Returns
    refined and preliminary RBs, plus DCT error power if requested.
    The first K channels hold real parts and the last K hold imaginary parts.
    The input is already beam-selected and RMS-normalized. The two estimates
    preserve the input layout. Error power has shape [B, K, 12, 14].
    """

    def __init__(self):
        super().__init__()
        self.register_buffer("df", dct_matrix(FREQ))
        self.register_buffer("dt", dct_matrix(TIME))
        u, v = torch.meshgrid(torch.linspace(0, 1, FREQ), torch.linspace(0, 1, TIME), indexing="ij")
        self.register_buffer("coords", torch.stack((u, v))[None, None])
        self.enc = nn.Conv2d(2, D, 3, padding=1)
        he(self.enc)
        self.film1 = nn.Linear(4, 32)
        self.film2 = nn.Linear(32, 2 * D)
        he(self.film1)
        nn.init.normal_(self.film2.weight, std=0.01)
        nn.init.zeros_(self.film2.bias)
        self.ang1 = nn.Linear(9, 32)
        self.ang2 = nn.Linear(32, D)
        he(self.ang1)
        he(self.ang2, 0.1)
        self.blocks = nn.ModuleList([GBCA(D, HEADS) for _ in range(L)])
        self.error_net = nn.Sequential(
            nn.Conv2d(7, ERR_HID, 3, padding=1), nn.GELU(), nn.Conv2d(ERR_HID, 1, 1)
        )
        self.feature_proj = nn.Conv2d(D, D, 1)
        nn.init.dirac_(self.feature_proj.weight)
        nn.init.zeros_(self.feature_proj.bias)
        self.mask1 = nn.Conv2d(D + 2, HID_MASK, 1)
        self.mask2 = nn.Conv2d(HID_MASK, 2, 1)
        he(self.mask1)
        he(self.mask2, 0.1)
        with torch.no_grad():
            self.mask2.bias[0] = 3.0
            self.error_net[-1].bias.fill_(-2.0)

    def dct(self, x):
        with torch.autocast(device_type=x.device.type, enabled=False):
            return (self.df @ x.float()) @ self.dt.T

    def idct(self, x):
        with torch.autocast(device_type=x.device.type, enabled=False):
            return (self.df.T @ x.float()) @ self.dt

    @staticmethod
    def haar(ri):
        a, b = ri[..., 0::2, 0::2], ri[..., 0::2, 1::2]
        c, d = ri[..., 1::2, 0::2], ri[..., 1::2, 1::2]
        return (
            torch.stack((a + b + c + d, a - b + c - d, a + b - c - d, a - b - c + d), dim=2) * 0.5
        )

    @staticmethod
    def profile_stats(profile):
        size = profile.shape[-1]
        probs = profile / profile.sum(-1, keepdim=True).clamp_min(1e-12)
        axis = 2 * torch.fft.fftfreq(size, device=profile.device)
        mean = (probs * axis).sum(-1, keepdim=True)
        rms = ((axis - mean).square() * probs).sum(-1).clamp_min(0).sqrt()
        entropy = -(probs * probs.clamp_min(1e-12).log()).sum(-1) / math.log(size)
        return rms, entropy

    def analyze(self, x, beam, nt):
        with torch.autocast(device_type=x.device.type, enabled=False):
            b, twok, f, t = x.shape
            k = twok // 2
            if (twok, f, t) != (2 * k, FREQ, TIME) or beam.shape != (b, k) or nt.numel() != b:
                raise ValueError("Expected x[B,2K,F,T], beam[B,K], nt[B]")
            re, im = x.float().chunk(2, dim=1)
            ri = torch.stack((re, im), dim=2)
            cr, ci = self.dct(re), self.dct(im)
            logP = (cr.square() + ci.square() + EPS).log()
            wave = self.haar(ri)
            en = wave.square().sum((-3, -2, -1))
            ser = en / en.sum(-1, keepdim=True).clamp_min(1e-12)
            dd = torch.fft.fft(
                torch.fft.ifft(torch.complex(re, im), dim=-2, norm="ortho"),
                dim=-1,
                norm="ortho",
            )
            pdd = dd.abs().square()
            pt, pn = pdd.sum(-1), pdd.sum(-2)
            tr, te = self.profile_stats(pt)
            nr, ne = self.profile_stats(pn)
            gf = torch.stack((tr, nr, te, ne), -1)
            nt = nt.reshape(b, 1).long()
            m = torch.where(nt == 256, 16, 8)
            n = nt // m
            bi = beam.long() - 1
            row, col = bi % m, bi // m
            pw = (re.square() + im.square()).mean((-2, -1))
            u, w = row.float() / m, col.float() / n
            pe = torch.stack(
                [
                    fn(2 * math.pi * j * axis)
                    for j in (1, 2)
                    for axis in (u, w)
                    for fn in (torch.sin, torch.cos)
                ],
                -1,
            )
            bf = torch.cat(((pw + EPS).log()[..., None], pe), -1)
            dr = (row[:, :, None] - row[:, None, :]).abs()
            dc = (col[:, :, None] - col[:, None, :]).abs()
            dr = torch.minimum(dr, m[:, :, None] - dr)
            dc = torch.minimum(dc, n[:, :, None] - dc)
            dist = (dr.float().square() + dc.float().square()).sqrt()
            return dict(ri=ri, cr=cr, ci=ci, logP=logP, ser=ser, gf=gf, bf=bf, dist=dist)

    def forward(self, x, beam, nt, return_power=False):
        b, k, f, t = x.shape[0], beam.shape[1], FREQ, TIME
        a = self.analyze(x, beam, nt)

        # Beam encoder with delay-Doppler conditioning and angular features.
        enc = F.gelu(self.enc(a["ri"].reshape(b * k, 2, f, t))).reshape(b, k, D, f, t)
        film = self.film2(F.gelu(self.film1(a["gf"])))
        gamma, beta = film.chunk(2, -1)
        mod = enc * (1 + gamma[..., None, None]) + beta[..., None, None]
        emb = self.ang2(F.gelu(self.ang1(a["bf"])))
        e = mod + emb[..., None, None]

        # Cross-beam attention with periodic grid distances.
        for block in self.blocks:
            e = block(e, a["dist"])

        # Error-power estimation using Haar energies and DCT features.
        coords = self.coords.expand(b, k, -1, -1, -1)
        error_in = torch.cat(
            (a["ser"][..., None, None].expand(-1, -1, -1, f, t), coords, a["logP"].unsqueeze(2)), 2
        )
        with torch.autocast(device_type=x.device.type, enabled=False):
            raw = self.error_net(error_in.float().reshape(b * k, 7, f, t)).reshape(b, k, f, t)
            var = F.softplus(raw) + EPS
            logE = var.log()

        # Predict the preliminary mask and bounded Wiener gain correction.
        fd = self.dct(e)
        proj = self.feature_proj(fd.reshape(b * k, D, f, t)).reshape(b, k, D, f, t)
        hin = torch.cat((proj, a["logP"].unsqueeze(2), logE.unsqueeze(2)), dim=2)
        hm = F.gelu(self.mask1(hin.reshape(b * k, D + 2, f, t)))
        logits = self.mask2(hm).reshape(b, k, 2, f, t).float()
        with torch.autocast(device_type=x.device.type, enabled=False):
            g1 = logits[:, :, 0].sigmoid()
            c1r, c1i = g1 * a["cr"], g1 * a["ci"]
            y1 = self.idct(torch.cat((c1r, c1i), 1))
            dg = DGMAX * logits[:, :, 1].tanh()
            p1 = c1r.square() + c1i.square()
            gw = p1 / (p1 + var + EPS)
            g2 = (gw + dg).clamp(0, 1)
            c2r, c2i = g2 * a["cr"], g2 * a["ci"]
            yh = self.idct(torch.cat((c2r, c2i), 1))
        if return_power:
            return yh, y1, var
        return yh, y1


# --- Loss ---


def objective(net, x, y, pred, stage, var):
    with torch.autocast(device_type=x.device.type, enabled=False):
        final = (pred.float() - y).square().mean()
        aux = (stage.float() - y).square().mean()
        if ERROR_WEIGHT > 0:
            with torch.no_grad():
                rr, ii = net.dct(x.float() - y.float()).chunk(2, 1)
                true_power = rr.square() + ii.square() + EPS
            ratio = true_power / var
            calibration = (ratio - 1 - ratio.clamp_min(1e-30).log()).mean()
        else:
            calibration = final.new_zeros(())
        return final + AUX_WEIGHT * aux + ERROR_WEIGHT * calibration


# --- Execution and checkpoint utilities ---

RANK = int(os.environ.get("RANK", 0))
WORLD = int(os.environ.get("WORLD_SIZE", 1))
LOCAL = int(os.environ.get("LOCAL_RANK", 0))
MAIN = RANK == 0
CUDA = torch.cuda.is_available()
DEVICE = torch.device("cuda", LOCAL) if CUDA else torch.device("cpu")
AMP_DTYPE = torch.bfloat16 if CUDA and torch.cuda.get_device_capability()[0] >= 8 else torch.float16
AMP_ENABLED = CUDA
RESERVE = 120
START = time.monotonic()
LIMIT = math.inf


def initialize(hours=None):
    global LIMIT, START
    START = time.monotonic()
    LIMIT = hours * 3600 if hours is not None else math.inf
    if CUDA:
        torch.cuda.set_device(LOCAL)
    if WORLD > 1:
        if not CUDA or not dist.is_nccl_available():
            raise RuntimeError(
                "Distributed runs need CUDA and NCCL. Use python for a single process."
            )
        dist.init_process_group("nccl", device_id=DEVICE, timeout=timedelta(hours=2))


def synchronize():
    if WORLD > 1:
        dist.barrier()


def log(*args):
    if MAIN:
        print(*args, flush=True)


def reduce_sum(x):
    if WORLD > 1:
        dist.all_reduce(x)
    return x


def remaining():
    return LIMIT - (time.monotonic() - START)


class TimeLimit(Exception):
    pass


def guard(need=0):
    if math.isinf(LIMIT):
        return
    stop = torch.tensor(int(remaining() <= RESERVE + need), device=DEVICE)
    if reduce_sum(stop).item():
        raise TimeLimit


def hms(seconds):
    if math.isinf(seconds):
        return "unlimited"
    return str(timedelta(seconds=max(0, round(seconds))))


def meter(label, done, total, started, detail=""):
    if not MAIN:
        return
    line = tqdm.format_meter(
        done,
        total,
        time.monotonic() - started,
        prefix=label,
        postfix=detail or None,
        ascii=True,
        bar_format="{desc} {percentage:3.0f}%|{bar:12}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]{postfix}",
    )
    print("\r" + line.ljust(125), end="\n" if done == total else "", flush=True)


def autocast():
    return torch.autocast(device_type=DEVICE.type, dtype=AMP_DTYPE, enabled=AMP_ENABLED)


def rank_shard(src):
    return range(RANK, len(src), WORLD)


def save(path, data):
    tmp = path.with_suffix(".tmp")
    torch.save(data, tmp)
    os.replace(tmp, path)


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def csv_save(path, rows):
    if not rows:
        return
    fields = []
    for r in rows:
        for k in r.keys():
            if k not in fields:
                fields.append(k)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def db(e, p):
    return 10.0 * math.log10(max(float(e) / max(float(p), 1e-30), 1e-30))


def stable_seed(*parts):
    return int.from_bytes(
        hashlib.sha256("|".join(map(str, parts)).encode()).digest()[:8], "little"
    ) % (2**63 - 1)


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def energy(x):
    return x.float().square().flatten(1).sum(1)


def slices(data, bs):
    for i in range(0, len(data[0]), bs):
        yield tuple(t[i : i + bs] for t in data)


# --- CIR data, pilot LS and beam selection ---


class CirSplit:
    def __init__(self, root, model, split):
        self.model, self.split = model, split
        root = Path(root)
        # Allow data/TDL/TDL, data/TDL, or the channel directory itself.
        if (root / model).is_dir():
            root = root / model
        if (root / model).is_dir():
            root = root / model
        self.folder = root / split
        self.archive = None
        name = "cir_manifest.json"
        if not (self.folder / name).is_file():
            self.locate(root, name)
        with self.open(name) as stream:
            meta = json.load(stream)
        spec = meta["spec"]
        if (spec["model"], spec["split"], spec["nrb"], spec["steps"]) != (model, split, NRB, TIME):
            raise ValueError(f"Wrong dataset: {self.folder}")
        self.signature = meta["signature"]
        self.npatch, self.chunk = spec["rbs"], spec["pieces"]
        self.items = [SimpleNamespace(**r) for r in spec["realizations"]]
        self.count = sum(p.Nr for p in self.items) * self.npatch
        if self.count != meta["samples"]:
            raise ValueError(f"Incomplete {model}/{split}")

    def locate(self, root, name):
        hits = [(None, f.parent) for f in root.rglob(name) if f.parent.name == self.split]
        if not hits:
            for path in root.rglob("MD_CIR_*.zip"):
                with zipfile.ZipFile(path) as z:
                    hits.extend(
                        (path, Path(n).parent)
                        for n in z.namelist()
                        if n.endswith(f"{self.model}/{self.split}/{name}")
                    )
        if len(hits) != 1:
            raise FileNotFoundError(
                f"Expected one {self.split}/{name} under {root}, found {len(hits)}"
            )
        self.archive, self.folder = hits[0]

    def open(self, name):
        path = self.folder / name
        if self.archive:
            with zipfile.ZipFile(self.archive) as z:
                return z.open(path.as_posix())
        return path.open("rb")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        q, j = divmod(i, self.chunk)
        with self.open(f"cir_{q:05d}.npz") as f, np.load(f, allow_pickle=False) as data:
            a, tau = data[f"a{j}"], data[f"t{j}"]
        return i, torch.from_numpy(a), torch.from_numpy(tau)


def slot_reader(src, order):
    def fetch(i):
        j, a, tau = src[i]
        if CUDA:
            with torch.cuda.device(LOCAL):
                a, tau = a.pin_memory(), tau.pin_memory()
        return j, a, tau

    workers = max(1, NUM_WORKERS // WORLD)
    ids = iter(order)
    with ThreadPoolExecutor(workers) as pool:
        queue = deque()
        for _ in range(workers * PREFETCH_FACTOR):
            i = next(ids, None)
            if i is not None:
                queue.append(pool.submit(fetch, i))
        while queue:
            item = queue.popleft().result()
            i = next(ids, None)
            if i is not None:
                queue.append(pool.submit(fetch, i))
            yield item


def synthesize(a, tau):
    a = a.to(DEVICE, non_blocking=True)
    tau = tau.to(DEVICE, non_blocking=True)
    f = (torch.arange(NF, device=DEVICE, dtype=torch.float32) - NF // 2) * SCS
    phase = torch.exp((-2j * math.pi) * tau[:, None] * f[None, :])
    return (a.transpose(-1, -2).contiguous().view(-1, len(tau)) @ phase).reshape(
        a.shape[0], a.shape[1], TIME, NF
    )


@lru_cache(maxsize=24)
def pilot_plan(ports, syms, device):
    f = torch.arange(NF, device=device)
    times = torch.tensor(syms, dtype=torch.long, device=device)
    port = f.remainder(ports)
    g = torch.Generator(device="cpu").manual_seed(stable_seed("pilot", ports, syms))
    bits = torch.randint(2, (2, len(syms), NF), generator=g).float().to(device)
    pilots = torch.complex(2 * bits[0] - 1, 2 * bits[1] - 1) / math.sqrt(2)
    j = torch.arange(ports, device=device)[:, None]
    last = j + ((NF - 1 - j) // ports) * ports
    lo = torch.maximum(j, j + ((f[None, :] - j) // ports) * ports)
    hi = torch.minimum(last, lo + ports)
    wf = ((f[None, :] - lo).float() / ports).clamp(0.0, 1.0)
    t = torch.arange(TIME, device=device)
    t1 = torch.searchsorted(times, t).clamp(1, len(syms) - 1)
    t0 = t1 - 1
    wt = ((t - times[t0]).float() / (times[t1] - times[t0])).clamp(0.0, 1.0)
    return times, f, port, pilots, lo, hi, wf, t0, t1, wt


def pilot_channel(h, snr, seed, mode):
    links = h if mode == "tdd_ul" else h.transpose(0, 1)
    times, f, port, pilots, *_ = pilot_plan(len(links), tuple(PILOT_SYMBOLS), h.device)
    hp = links.permute(1, 2, 3, 0)[:, times[:, None], f[None, :], port[None, :]]
    gen = torch.Generator(device=h.device).manual_seed(int(seed))
    noise = torch.randn(hp.shape, generator=gen, dtype=torch.complex64, device=h.device)
    return hp * pilots + noise * (10.0 ** (-float(snr) / 20.0))


def pilot_ls(y, ports, mode):
    _, _, _, pilot, lo, hi, wf, t0, t1, wt = pilot_plan(ports, tuple(PILOT_SYMBOLS), y.device)
    ls = y * pilot.conj()
    left = ls[..., lo]
    freq = left + (ls[..., hi] - left) * wf
    v = freq.permute(2, 0, 1, 3)
    a = v.index_select(2, t0)
    full = a + (v.index_select(2, t1) - a) * wt[None, None, :, None]
    return full if mode == "tdd_ul" else full.transpose(0, 1)


def spatial_transform(h):
    nr, nt, t, f = h.shape
    m = 16 if nt == 256 else 8
    x = h.reshape(nr, nt // m, m, t, f)
    return torch.fft.fft2(x, dim=(1, 2), norm="ortho").reshape_as(h)


def pack_rbs(z, ids, rb):
    nr = z.shape[0]
    k_eff = ids.numel()
    band = z.index_select(1, ids).reshape(nr, k_eff, TIME, NRB, FREQ).index_select(3, rb)
    band = band.permute(3, 0, 1, 4, 2).reshape(-1, k_eff, FREQ, TIME)
    return torch.cat([band.real, band.imag], 1)


def observe_slot(h, p, rb, snr, seed, scale, full=False):
    k_use = min(K, p.Nt)
    meas = pilot_channel(h, snr, seed, PILOT_MODE)
    ports = p.Nr if PILOT_MODE == "tdd_ul" else p.Nt
    obs = spatial_transform(pilot_ls(meas, ports, PILOT_MODE))
    power = obs.abs().square().mean(dim=(0, 2, 3))
    ids = power.argsort(descending=True, stable=True)[:k_use].sort().values
    target = spatial_transform(h)
    x = pack_rbs(obs, ids, rb) / scale
    y = pack_rbs(target, ids, rb) / scale
    b = (ids + 1).view(1, -1).expand(len(x), -1)
    ants = torch.full((len(x),), p.Nt, dtype=torch.long, device=DEVICE)
    data = x, y, b, ants
    return (data, obs, ids, target) if full else data


def random_patches(seed, n_patches):
    if n_patches == NRB:
        return np.arange(NRB)
    return np.sort(np.random.RandomState(seed + 7).choice(NRB, n_patches, replace=False))


def rb_indices(p, npatch):
    return torch.as_tensor(random_patches(p.seed, npatch), device=DEVICE, dtype=torch.long)


def snr_draw(src, p, epoch):
    seed = stable_seed("snr", SEED, src.model, src.split, p.seed, epoch)
    return float(np.random.default_rng(seed).uniform(*TRAIN_SNR))


def noise_key(src, p, snr, ep=0):
    return stable_seed("pilot-noise", SEED, src.model, src.split, p.seed, ep, float(snr))


# --- Training and validation ---


@torch.no_grad()
def train_rms(src):
    ids = rank_shard(src)
    total = torch.zeros((), dtype=torch.float64, device=DEVICE)
    start = time.monotonic()
    for j, (i, a, tau) in enumerate(slot_reader(src, ids), 1):
        if remaining() <= RESERVE:
            break
        p = src.items[i]
        snr = snr_draw(src, p, 0)
        _, y, _, _ = observe_slot(
            synthesize(a, tau), p, rb_indices(p, src.npatch), snr, noise_key(src, p, snr), 1.0
        )
        total += y.square().sum()
        if j % 32 == 0 or j == len(ids):
            meter("Train RMS", j, len(ids), start)
    guard()
    scale = math.sqrt(reduce_sum(total).item() / (src.count * 2 * K * FREQ * TIME))
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid training RMS scale.")
    return scale


def local_plan(src, group, rank=RANK, world=WORLD):
    count = sum(src.items[i].Nr * src.npatch for i in group)
    if count % world:
        raise RuntimeError("Incompatible number of patches per group")
    width = count // world
    lo, hi = rank * width, (rank + 1) * width
    off, plan = 0, []
    for i in group:
        stop = off + src.items[i].Nr * src.npatch
        if stop > lo and off < hi:
            plan.append((i, max(lo, off) - off, min(hi, stop) - off))
        off = stop
    return plan


def train_blocks(src, epoch, groups, first, scale):
    plans = [local_plan(src, g) for g in groups[first:]]
    if not plans:
        return
    stream = iter(slot_reader(src, (i for plan in plans for i, _, _ in plan)))
    for gi, plan in enumerate(plans, first):
        slots = []
        for want, lo, hi in plan:
            i, a, tau = next(stream)
            if i != want:
                raise RuntimeError("CIR loader order mismatch")
            p = src.items[i]
            snr = snr_draw(src, p, epoch)
            slot = observe_slot(
                synthesize(a, tau),
                p,
                rb_indices(p, src.npatch),
                snr,
                noise_key(src, p, snr, epoch),
                scale,
            )
            slots.append(tuple(v[lo:hi] for v in slot))
        count = sum(len(slot[0]) for slot in slots)
        rng = torch.Generator(device=DEVICE).manual_seed(
            stable_seed("shuffle-ddp", SEED, epoch, gi, RANK)
        )
        perm = torch.randperm(count, generator=rng, device=DEVICE)
        block = tuple(torch.cat(col).index_select(0, perm) for col in zip(*slots))
        del slots
        yield block
        del block


def update_block(net, model, block, opt, scaler, local_batch, micro_batch):
    size = len(block[0])
    total = torch.zeros(3, device=DEVICE, dtype=torch.float64)
    for i in range(0, size, local_batch):
        num = min(local_batch, size - i)
        opt.zero_grad(set_to_none=True)
        for mi in range(0, num, micro_batch):
            n = min(num - mi, micro_batch)
            x, y, b, nt = (v[i + mi : i + mi + n] for v in block)
            ctx = model.no_sync() if WORLD > 1 and mi + n < num else nullcontext()
            with ctx:
                with autocast():
                    pred, y1, var = model(x, b, nt, return_power=True)
                loss = objective(net, x, y, pred, y1, var)
                scaler.scale(loss * (n / num)).backward()
            with torch.no_grad():
                total += torch.stack(
                    (energy(pred - y).sum(), energy(y).sum(), loss.detach() * n)
                ).double()
            del pred, y1, var, loss
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(
            net.parameters(), CLIP_NORM, error_if_nonfinite=not scaler.is_enabled()
        )
        scaler.step(opt)
        scaler.update()
    return reduce_sum(total).tolist()


@torch.inference_mode()
def validate(net, src, scale, cache, ep, args):
    net.eval()
    ids = rank_shard(src)
    start = time.monotonic()
    total = torch.zeros(4, dtype=torch.float64, device=DEVICE)
    reader = None if cache else slot_reader(src, ids)
    for step, i in enumerate(ids, 1):
        if remaining() <= RESERVE:
            break
        if i in cache:
            data = tuple(v.to(DEVICE, non_blocking=True) for v in cache[i])
        else:
            p = src.items[i]
            _, a, tau = next(reader)
            h, rb = synthesize(a, tau), rb_indices(p, src.npatch)
            slots = [observe_slot(h, p, rb, snr, noise_key(src, p, snr), scale) for snr in VAL_SNRS]
            data = tuple(torch.cat(col) for col in zip(*slots))
            if CACHE_VAL:
                cache[i] = tuple(v.cpu() for v in data)
        for x, y, b, nt in slices(data, args.eval_batch):
            with autocast():
                pred, y1, var = net(x, b, nt, return_power=True)
            loss = objective(net, x, y, pred, y1, var)
            total[:3] += torch.stack(
                (energy(pred - y).sum(), energy(y).sum(), loss * len(x))
            ).double()
            total[3] += len(x)
        if step % 10 == 0 or step == len(ids):
            meter(f"Val {ep}/{args.epochs}", step, len(ids), start)
    guard()
    err, power, loss, n = reduce_sum(total).tolist()
    if n != src.count * len(VAL_SNRS) or not math.isfinite(err + power + loss):
        raise RuntimeError("Invalid validation metrics")
    return db(err, power), loss / n


def train(net, train_set, val_set, out, run_id, args):
    local_batch = args.batch_size // WORLD
    micro_batch = min(local_batch, args.micro_batch)
    model = DDP(net, device_ids=[LOCAL], broadcast_buffers=False) if WORLD > 1 else net
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    scaler = torch.amp.GradScaler("cuda", enabled=CUDA and AMP_DTYPE == torch.float16)
    resume = out / "resume.pt"
    first, offset, history, cache = 1, 0, [], {}
    sums = [0.0, 0.0, 0.0, 0]
    elapsed = 0.0
    if args.resume and not resume.exists():
        raise FileNotFoundError("Training progress exists but resume.pt is missing.")
    if args.resume and resume.exists():
        state = load(resume)
        if state.get("run_id") != run_id:
            raise ValueError("Checkpoint and training configuration differ")
        net.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        scale, history = state["scale"], state["history"]
        first, offset = state["epoch"], state["next_group"]
        sums, elapsed = state["sums"], state["elapsed"]
        log(f"Resume | {len(history)} epochs done | {offset} additional groups")
    else:
        scale = train_rms(train_set)

    def checkpoint(ep, group):
        if MAIN:
            save(
                resume,
                dict(
                    run_id=run_id,
                    model=net.state_dict(),
                    optimizer=opt.state_dict(),
                    scaler=scaler.state_dict(),
                    scale=scale,
                    history=history,
                    epoch=ep,
                    next_group=group,
                    sums=sums,
                    elapsed=elapsed,
                ),
            )

    best = min((r["val_nmse_db"] for r in history), default=math.inf)
    checkpoint(first, offset)
    for ep in range(first, args.epochs + 1):
        recent = [r["seconds"] for r in history[-3:]]
        estimate = sum(recent) / len(recent) if recent else 0
        guard(1.05 * max(recent, default=0) if offset == 0 else 0)
        start = time.monotonic() - elapsed
        model.train()
        lr = LR * DROP_FACTOR ** ((ep - 1) // DROP_EVERY)
        opt.param_groups[0]["lr"] = lr
        rng = np.random.default_rng(stable_seed("order", SEED, ep))
        order = rng.permutation(len(train_set)).tolist()
        groups = [order[i : i + BLOCK_SLOTS] for i in range(0, len(order), BLOCK_SLOTS)]
        count = len(groups)
        label = f"{train_set.model} {ep}/{args.epochs}"
        meter(label, offset, count, start, "ETA train ...")
        stream = train_blocks(train_set, ep, groups, offset, scale)
        for done in range(offset + 1, count + 1):
            guard()
            block = next(stream)
            err, power, loss = update_block(
                net, model, block, opt, scaler, local_batch, micro_batch
            )
            if not math.isfinite(err + power + loss):
                raise FloatingPointError("Non-finite train metrics")
            for j, value in enumerate((err, power, loss, len(block[0]) * WORLD)):
                sums[j] += value
            del block
            elapsed = time.monotonic() - start
            checkpoint(ep, done)
            train_time = elapsed * count / done
            val_time = history[-1]["val_s"] if history else 0
            eta = train_time - elapsed + val_time + (args.epochs - ep) * (estimate or train_time)
            meter(
                label,
                done,
                count,
                start,
                f"{db(*sums[:2]):.2f} dB | ETA train {hms(eta)} | limit {hms(remaining())}",
            )
        stream.close()
        if sums[3] != train_set.count:
            raise RuntimeError("Incomplete training epoch")

        guard()
        val_start = time.monotonic()
        vn, vl = validate(net, val_set, scale, cache, ep, args)
        seconds = time.monotonic() - start
        history.append(
            dict(
                epoch=ep,
                train_loss=sums[2] / sums[3],
                val_loss=vl,
                train_nmse_db=db(*sums[:2]),
                val_nmse_db=vn,
                lr=lr,
                seconds=seconds,
                val_s=time.monotonic() - val_start,
            )
        )
        if MAIN:
            weights = dict(
                channel=args.channel,
                model=net.state_dict(),
                epoch=ep,
                scale=scale,
                val_nmse_db=vn,
            )
            save(out / "last.pt", weights)
            if vn <= best:
                save(out / "best.pt", weights)
            csv_save(out / "history.csv", history)
            eta = (args.epochs - ep) * (estimate or seconds)
            meter(
                label,
                count,
                count,
                start,
                f"val {vn:.2f} | best {min(best, vn):.2f} dB | ETA train {hms(eta)}",
            )
        best = min(best, vn)
        offset, elapsed, sums = 0, 0.0, [0.0, 0.0, 0.0, 0]
        checkpoint(ep + 1, 0)

    synchronize()
    weights = load(out / "best.pt")
    net.load_state_dict(weights["model"])
    log(f"Best epoch {weights['epoch']} | val NMSE {weights['val_nmse_db']:.3f} dB")
    return net.eval(), scale


# --- Evaluation at the trained beam count ---


@torch.no_grad()
def evaluate(net, scale, tests, out, eval_batch):
    """Pool linear energies within groups, then average group NMSEs in dB."""
    net.eval()
    rb = torch.arange(NRB, device=DEVICE)
    keys = sorted({(p.Nt, p.Nr, snr) for src in tests for p in src.items for snr in TEST_SNRS})
    if not keys:
        raise ValueError("The requested test splits are empty.")
    positions = {key: i for i, key in enumerate(keys)}
    totals = torch.zeros(len(keys), 5, device=DEVICE, dtype=torch.float64)
    for src in tests:
        ids = rank_shard(src)
        start = time.monotonic()
        for done, (i, a, tau) in enumerate(slot_reader(src, ids), 1):
            if remaining() <= RESERVE:
                break
            p, h = src.items[i], synthesize(a, tau)
            for snr in TEST_SNRS:
                data, obs, idx, target = observe_slot(
                    h, p, rb, snr, noise_key(src, p, snr), scale, full=True
                )
                err = torch.zeros(2, device=DEVICE, dtype=torch.float64)
                for x, y, b, nt in slices(data, eval_batch):
                    with autocast():
                        pred, _ = net(x, b, nt)
                    err[0] += (x - y).square().sum(dtype=torch.float64)
                    err[1] += (pred.float() - y).square().sum(dtype=torch.float64)
                total = target.abs().square().sum(dtype=torch.float64)
                selected = target.index_select(1, idx).abs().square().sum(dtype=torch.float64)
                ls = (obs - target).abs().square().sum(dtype=torch.float64)
                totals[positions[p.Nt, p.Nr, snr]] += torch.stack(
                    (err[0] * scale**2, err[1] * scale**2, selected, total, ls)
                )
            if done % 4 == 0 or done == len(ids):
                meter(src.split, done, len(ids), start)
        guard()
    reduce_sum(totals)
    if not MAIN:
        return
    if not torch.isfinite(totals).all() or (totals[:, 2:4] <= 0).any():
        raise ValueError("Non-finite test values or zero reference power.")
    rows = []
    for (nt, nr, snr), (ls_k, err, selected, total, ls) in zip(keys, totals.tolist()):
        # Unitary spatial FFT: zero-filled beams contribute their full target energy.
        dropped = max(0.0, total - selected)
        rows.append(
            dict(
                Nt=nt,
                Nr=nr,
                SNR_dB=snr,
                LS_retained_dB=db(ls_k, selected),
                MD_retained_dB=db(err, selected),
                LS_full_dB=db(ls, total),
                MD_full_dB=db(err + dropped, total),
            )
        )
    csv_save(out / "test_nmse.csv", rows)
    by_snr = []
    for snr in TEST_SNRS:
        group = [r for r in rows if r["SNR_dB"] == snr]
        by_snr.append(
            dict(
                SNR_dB=snr,
                Retained_dB=np.mean([r["MD_retained_dB"] for r in group]),
                Full_dB=np.mean([r["MD_full_dB"] for r in group]),
                LS_retained_dB=np.mean([r["LS_retained_dB"] for r in group]),
                LS_full_dB=np.mean([r["LS_full_dB"] for r in group]),
            )
        )
    csv_save(out / "nmse_by_SNR.csv", by_snr)
    log("SNR (dB)   Retained NMSE (dB)   Full NMSE (dB)")
    for row in by_snr:
        log(f"{row['SNR_dB']:8} {row['Retained_dB']:20.3f} {row['Full_dB']:16.3f}")
    log(
        f"Average  {np.mean([r['MD_retained_dB'] for r in rows]):20.3f} "
        f"{np.mean([r['MD_full_dB'] for r in rows]):16.3f}"
    )


def parse_args():
    p = argparse.ArgumentParser(description="Train or evaluate B-WISENet (K=32).")
    p.add_argument("mode", choices=["train", "eval"], nargs="?", default="train")
    p.add_argument("--data-root", type=Path, default=Path("data"))
    p.add_argument("--channel", choices=["CDL", "TDL"], default="TDL")
    p.add_argument("--output", type=Path, help="Defaults to runs/<channel>.")
    p.add_argument(
        "--checkpoint",
        type=Path,
        help="Evaluation weights. Defaults to best.pt in the output folder.",
    )
    p.add_argument("--resume", action="store_true", help="Continue training from output/resume.pt.")
    p.add_argument(
        "--no-test", action="store_true", help="Train and validate without running test splits."
    )
    p.add_argument("--nr", type=int, nargs="+", choices=[1, 2, 4], default=[1, 2, 4])
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--micro-batch", type=int, default=128)
    p.add_argument("--eval-batch", type=int, default=128)
    p.add_argument(
        "--limit-hours", type=float, help="Optional soft deadline for a notebook session."
    )
    args = p.parse_args()
    args.output = args.output or Path("runs") / args.channel
    if min(args.epochs, args.batch_size, args.micro_batch, args.eval_batch) < 1:
        p.error("Epochs and batch sizes must be positive.")
    if args.mode == "train" and args.batch_size % WORLD:
        p.error("Global batch size must be divisible by the number of processes.")
    if len(set(args.nr)) != len(args.nr):
        p.error("Specify each test split once.")
    if args.limit_hours is not None and (
        not math.isfinite(args.limit_hours) or args.limit_hours * 3600 <= RESERVE
    ):
        p.error("The deadline must exceed two minutes.")
    if args.mode == "eval" and (args.resume or args.no_test):
        p.error("--resume and --no-test are training options.")
    if args.mode == "train" and args.checkpoint:
        p.error("Use eval --checkpoint for evaluation, or train --resume to continue training.")
    return args


def main():
    args = parse_args()
    initialize(args.limit_hours)
    try:
        torch.manual_seed(SEED)
        net = BWISENet().to(DEVICE)
        out = args.output
        out.mkdir(parents=True, exist_ok=True)
        log(f"B-WISENet | {args.channel} | K={K} | device={DEVICE} | workers={WORLD}")
        tests = (
            []
            if args.no_test
            else [CirSplit(args.data_root, args.channel, f"test_nr{nr}") for nr in args.nr]
        )
        if args.mode == "train":
            if not args.resume and any(
                (out / name).exists() for name in ("best.pt", "resume.pt", "last.pt")
            ):
                raise FileExistsError("Use --resume or choose a new --output directory.")
            tr, val = [CirSplit(args.data_root, args.channel, s) for s in ("train", "val")]
            run_id = digest(
                [
                    tr.signature,
                    val.signature,
                    args.channel,
                    WORLD,
                    SEED,
                    args.batch_size,
                    args.micro_batch,
                    LR,
                    DROP_EVERY,
                    DROP_FACTOR,
                    BLOCK_SLOTS,
                    K,
                    D,
                    HEADS,
                    L,
                    PILOT_SYMBOLS,
                    PILOT_MODE,
                    TRAIN_SNR,
                    VAL_SNRS,
                    ERROR_WEIGHT,
                    AUX_WEIGHT,
                    CLIP_NORM,
                    DGMAX,
                    str(AMP_DTYPE) if CUDA else "cpu",
                ]
            )
            log(f"{tr.count:,} train | {val.count:,} validation")
            net, scale = train(net, tr, val, out, run_id, args)
        else:
            path = args.checkpoint or out / "best.pt"
            ckpt = load(path)
            if ckpt.get("channel", args.channel) != args.channel or not all(
                ckpt.get("architecture", {}).values()
            ):
                raise ValueError("Expected a full B-WISENet checkpoint for the selected channel.")
            net.load_state_dict(ckpt["model"], strict=True)
            scale = float(ckpt["scale"])
            if not math.isfinite(scale) or scale <= 0:
                raise ValueError("The checkpoint RMS scale must be finite and positive.")
            log(f"Loaded {path}")
        if tests:
            evaluate(net, scale, tests, out, args.eval_batch)
        log(f"Saved results in {out}")
    except TimeLimit:
        log("Time limit reached. Continue training with --resume or rerun eval from best.pt.")
        raise SystemExit(2)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
