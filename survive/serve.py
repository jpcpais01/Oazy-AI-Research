"""Creature: watch a saved mind live in a fresh world.

    python3 -m survive.serve --runs /workspace/oazy_runs/survive --port 8000

Shows only what the creature really sees (its two eyes, real pixels), a map from above (for us:
it never sees this), its body feelings and senses, what its inner state imagines 0.3-1.2 s ahead
(drawn by the detached mind's-eye decoder), its fear (imagined chance of dying within 1.2 s),
how it learned (training curves) and an About card. A background thread runs the world ahead of
the page and keeps a buffer of frames, so playback is smooth.
"""
from __future__ import annotations

import argparse
import base64
import glob
import gzip
import json
import sys
import math
import os
import struct
import threading
import time
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import torch

from .model import gdist, gsample, load_mind, make_mind, wellbeing
from .render import render, set_eyes
from .train import Actor
from .world import DEATH_CAUSES, L, World
from . import world as _wmod

PAGE = (Path(__file__).parent / "page.html")


def png64(a):
    """H,W,3 uint8 numpy -> base64 lossless PNG (stdlib only). The raw pixels were ~70 KB a frame, ~0.7 MB/s
    over the pod proxy, which a phone connection could not keep up with."""
    h, w = a.shape[:2]
    raw = b"".join(b"\x00" + a[y].tobytes() for y in range(h))
    ch = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    png = b"\x89PNG\r\n\x1a\n" + ch(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + ch(b"IDAT", zlib.compress(raw, 6)) + ch(b"IEND", b"")
    return base64.b64encode(png).decode()


def mind_name(path):
    p = Path(path)
    ck = p.stem.replace("mind_", "")
    return f"{p.parent.name} · {ck}"


class Sim:
    def __init__(self, runs, dev, gdev=None):
        # the little world, the eyes and the creature's moment-to-moment acting run on the CPU (many cores,
        # no fight with training for the GPU); only the 16 dreams run on the GPU, on a second copy of the mind
        self.runs, self.dev, self.gdev = runs, dev, gdev
        self.lock = threading.Lock()
        self.frames, self.seq = [], 0
        self.reader = 0           # the furthest frame any page has asked past: the world runs ~12 s ahead of it
        self.cfg = None
        self.want = None
        threading.Thread(target=self.loop, daemon=True).start()

    def minds(self):
        out = []
        for f in sorted(glob.glob(os.path.join(self.runs, "*", "mind_*min.pt")), key=os.path.getmtime):
            d = dict(path=f, name=mind_name(f))
            b = Path(f).with_suffix(".bench.json")       # survival in new worlds (test bench), seconds alive
            if b.exists():
                try:
                    t = json.loads(b.read_text()).get("test")
                    if t and t.get("lives", 0) >= 32:              # a 1-life smoke bench is not a score
                        d["score_s"] = round(t["steps"] / 10)
                        d["score_lives"] = t.get("lives")
                except Exception:  # noqa
                    pass
            if "score_s" not in d:                            # else the 64-life quick test logged at that minute
                q = self._quick(Path(f))
                if q is not None:
                    d["score_s"], d["score_lives"] = round(q / 10), 64
            out.append(d)
        return out

    _qcache = {}

    def _quick(self, f):
        log = f.parent / "log.jsonl"
        try:
            mins = float(f.stem.replace("mind_", "").replace("min", ""))
        except ValueError:
            return None
        if not log.exists():
            return None
        key = (str(log), log.stat().st_mtime)
        if key not in self._qcache:
            rows = {}
            for line in log.read_text().splitlines():
                if '"test_steps"' in line:
                    try:
                        r = json.loads(line); rows[round(r["min"])] = r["test_steps"]
                    except Exception:  # noqa
                        pass
            self._qcache[key] = rows
        return self._qcache[key].get(round(mins))

    def select(self, path, mode, seed, det=True):
        with self.lock:
            self.want = dict(path=path, mode=mode, seed=seed, det=bool(det))

    def _load(self, w):
        ck = torch.load(w["path"], map_location="cpu")
        res = ck["args"]["res"]
        set_eyes(ck["args"])
        self.world_v = int(ck["args"].get("world_v", 1))
        m = make_mind(ck["args"]).to(self.dev)
        load_mind(m, ck["mind"])
        m.eval()
        if self.gdev is not None:                 # the dreaming copy
            mg = make_mind(ck["args"]).to(self.gdev)
            load_mind(mg, ck["mind"])
            mg.eval()
        else:
            mg = m
        self.mg = mg
        world = World(1, self.dev, mode=w["mode"], seed=w["seed"])
        act = Actor(m, world, res, self.dev, deterministic=w.get("det", True))   # habit, or with its training wobble
        self.motion = None if hasattr(world, "basket") else self._motion_probe(mg, res, w["path"])   # the table robot doesn't walk
        return m, world, act, res

    _probes = {}

    @torch.no_grad()
    def _motion_probe(self, m, res, path, n=64, steps=150):
        """How does the body move, read from the inner state? A ridge map from (memory h, moment z, chosen
        muscles a) to the body-frame motion of the next step (forward m, sideways m, turn rad), fitted on
        real lives with this mind and scored on held-out lives. Used to turn each dream into a path."""
        if path in self._probes:
            return self._probes[path]
        pdev = next(m.parameters()).device
        w = World(n, pdev, mode="train", seed=777)
        act = Actor(m, w, res, pdev, deterministic=True)
        X, Y = [], []
        for _ in range(steps):
            a, _, _ = act.observe_act(bf16=pdev.type == "cuda")
            x = torch.cat([act.h.float(), act.z.float().reshape(n, -1), a.float()], -1)
            p0, h0 = w.pos[:, :2].clone(), w.head.clone()
            act.advance(a)
            done, trunc, *_ = w.step(a)
            dp = w.pos[:, :2] - p0
            c, s_ = torch.cos(h0), torch.sin(h0)
            fwd, side = c * dp[:, 0] + s_ * dp[:, 1], -s_ * dp[:, 0] + c * dp[:, 1]
            dh = torch.remainder(w.head - h0 + math.pi, 2 * math.pi) - math.pi
            ok = ~(done | trunc) & (w.dying == 0)
            X.append(x[ok]); Y.append(torch.stack([fwd, side, dh], -1)[ok])
            if (done | trunc).any():
                w.reset(torch.nonzero(done | trunc).squeeze(-1)); act.first[done | trunc] = True
        X, Y = torch.cat(X), torch.cat(Y)
        perm = torch.randperm(len(X), generator=torch.Generator().manual_seed(0)).to(X.device)
        X, Y = X[perm], Y[perm]
        k = len(X) * 3 // 4
        mu, sd = X[:k].mean(0), X[:k].std(0) + 1e-3
        A = torch.cat([(X - mu) / sd, torch.ones(len(X), 1, device=X.device)], 1)
        Wt = torch.linalg.solve(A[:k].T @ A[:k] + 30.0 * torch.eye(A.shape[1], device=X.device), A[:k].T @ Y[:k])
        P = A[k:] @ Wt
        r2 = (1 - ((P - Y[k:]) ** 2).mean(0) / Y[k:].var(0).clamp(min=1e-9)).tolist()
        pr = dict(mu=mu, sd=sd, W=Wt, r2=[round(v, 3) for v in r2])
        print("motion probe", path, "R2 fwd/side/turn", pr["r2"], flush=True)
        self._probes[path] = pr
        return pr

    def _dream_step(self, m):
        """The dream step (act, remember, imagine the next moment, its feelings), compiled once per mind."""
        if getattr(self, "_step_for", None) is not m:
            def f(h, z, g):
                x = torch.cat([h, z], -1)
                a, _ = m.act(torch.cat([x, g.to(x.dtype)], -1) if getattr(m, "goal_d", 0) else x, deterministic=True)
                h2 = m.step_h(h, z, a, g)
                z2 = m.sample(m.imagine_z(h2))
                ft = torch.cat([h2, z2], -1)
                return a, h2, z2, torch.sigmoid(m.cont_head(ft)).reshape(-1), wellbeing(m.sense_head(ft)).reshape(-1)
            try:
                self._step = torch.compile(f, mode="reduce-overhead", dynamic=False)
            except Exception:  # noqa
                self._step = f
            self._step_for = m
        return self._step

    DREAM_AT = tuple(range(1, 16)) + (20, 30, 50)   # imagined pictures every 0.1 s up to 1.5 s, then +2, 3, 5 s

    @torch.no_grad()
    def imagine(self, m, act, steps=100, n=16):
        """n dreams from the same moment (the moment slots are sampled, so each dream differs). Pictures come
        from the first dream; expected wellbeing and the death chance are averaged over all n, so they show
        what it expects rather than one random dream."""
        dd_ = next(m.parameters()).device
        h, z = act.h.to(dd_).expand(n, -1).clone(), act.z.to(dd_).expand(n, -1).clone()
        code, ctr = act.code.to(dd_).expand(n, -1).clone(), int(act.ctr[0])
        gd = getattr(m, "goal_d", 0)
        g = act.w.senses[:1, -gd:].to(dd_).expand(n, -1).clone() if gd else torch.zeros(n, 1, device=dd_)   # the sentence it heard, kept through the dream
        pics, conts, wbs, mot = [], [], [], []
        pr = getattr(self, "motion", None)
        step = None if m.intent else self._dream_step(m)
        for k in range(1, steps + 1):
            if step is not None:                    # one compiled, graph-captured dream step (far fewer kernel launches)
                a, h2, z2, ct, wbt = step(h, z, g)
                if pr is not None:
                    mot.append((h, z, a.clone()))
                h, z = h2.clone(), z2.clone()
                conts.append(ct.clone()); wbs.append(wbt.clone())
                if k in self.DREAM_AT:
                    pics.append(m.minds_eye(torch.cat([h[:1], z[:1]], -1)).clamp(0, 1)[0])
                continue
            x = torch.cat([h, z], -1)
            if m.intent:                            # the will keeps choosing inside the dream too
                if ctr >= m.intent:
                    code, ctr = gsample(gdist(m.will(x), m.g_cls), True).float(), 0
                ctr += 1
                x = torch.cat([x, code], -1)
            if gd:
                x = torch.cat([x, g.to(x.dtype)], -1)
            a, _ = m.act(x, deterministic=True)
            if pr is not None:                      # how this dreamed step would move the body (decoded after the loop)
                mot.append((h, z, a))
            h = m.step_h(h, z, a, g if gd else None)
            z = m.sample(m.imagine_z(h))
            ft = torch.cat([h, z], -1)
            conts.append(torch.sigmoid(m.cont_head(ft)).reshape(n))
            wbs.append(wellbeing(m.sense_head(ft)).reshape(n))
            if k in self.DREAM_AT:
                pics.append(m.minds_eye(ft[:1]).clamp(0, 1)[0])         # copied to the CPU after the loop, all at once
        # everything the page needs is gathered on the GPU and copied to the CPU in ONE transfer: each copy
        # waits for the GPU, which is shared with training, so a dozen small copies made the viewer stall
        C = torch.cumprod(torch.stack(conts), 0)                         # steps, n: chance each dream is still alive
        alive = C.mean(1)
        W = torch.stack(wbs)                                             # steps, n
        q = torch.quantile(W.float(), torch.tensor([0.1, 0.9], device=W.device), dim=1)
        pack = [alive.float(), W.mean(1).float(), q.reshape(-1)]
        use_paths = bool(mot) and pr is not None and pr["r2"][0] > 0.5 and pr["r2"][2] > 0.5   # forward and turn carry the path; sideways slip is tiny
        if use_paths:
            xa = torch.cat([torch.stack([q_[0] for q_ in mot]), torch.stack([q_[1] for q_ in mot]).reshape(len(mot), n, -1),
                            torch.stack([q_[2] for q_ in mot])], -1).float()   # steps, n, features
            M = torch.cat([(xa - pr["mu"]) / pr["sd"], torch.ones(*xa.shape[:2], 1, device=xa.device)], -1) @ pr["W"]   # steps, n, (fwd, side, turn)
            pos = act.w.pos[0, :2].float().to(dd_).expand(n, -1); hd = act.w.head[0].float().to(dd_).expand(n)
            # integrate all steps at once: heading before each step, then rotate the body-frame steps into the world
            hds = hd[None] + torch.cat([torch.zeros_like(M[:1, :, 2]), M[:-1, :, 2]], 0).cumsum(0)      # steps, n
            c, s_ = torch.cos(hds), torch.sin(hds)
            d = torch.stack([c * M[..., 0] - s_ * M[..., 1], s_ * M[..., 0] + c * M[..., 1]], -1)       # steps, n, 2
            P = torch.cat([pos[None], pos[None] + d.cumsum(0)], 0).clamp(0.25, L - 0.25).transpose(0, 1)[:, ::2]   # n, 51 (every 0.2 s)
            die = (C < 0.5).float().argmax(0) + (C.min(0).values >= 0.5).long() * steps
            pack += [P.reshape(-1), W.mean(0).float(), die.float()]
        flat = torch.cat(pack).cpu()
        pic_bytes = (torch.stack(pics) * 255).byte().permute(0, 2, 3, 1).contiguous().cpu().numpy() if pics else []
        pics = [png64(b) for b in pic_bytes]
        k = 0
        def take(cnt):
            nonlocal k
            out = flat[k:k + cnt]; k += cnt
            return out
        alive = take(steps); wbm = take(steps); qq = take(2 * steps).reshape(2, steps)
        self.wb_band = [[round(v, 3) for v in qq[0].tolist()], [round(v, 3) for v in qq[1].tolist()]]
        wb = [round(v, 3) for v in wbm.tolist()]
        self.paths = None
        if use_paths:
            Pc = take(n * P.shape[1] * 2).reshape(n, -1, 2); wbd = take(n); dd = take(n)
            self.paths = dict(pts=[[[round(v, 1) for v in q_] for q_ in Pc[i].tolist()] for i in range(n)],
                              wb=[round(v, 3) for v in wbd.tolist()], die=[int(v) if v < steps else None for v in dd.tolist()], r2=pr["r2"])
            # honesty check: where the dreams put it at +1.6 s and +4 s vs where it really is then (live, this life)
            self._pending.append((self._t, Pc[:, 8].clone(), Pc[:, 20].clone()))
            self.paths["err"] = {k_: (round(sorted(v)[len(v) // 2], 2) if v else None) for k_, v in self._errs.items()}
        return pics, 1 - alive[11].item(), wb, 1 - alive[-1].item()

    def _check_paths(self, world, t_life):
        """Score past dream paths against the real position now (median over the last 300 checks)."""
        p = world.pos[0, :2].cpu()
        keep = []
        for (t0, p16, p40) in self._pending:
            for dt, pp, key in ((16, p16, "mean_1.6s"), (40, p40, "mean_4s")):
                if t_life - t0 == dt:
                    self._errs[key].append((pp.mean(0) - p).norm().item())
                    self._errs[key.replace("mean", "best")].append((pp - p).norm(dim=-1).min().item())
                    self._errs[key] = self._errs[key][-300:]; self._errs[key.replace("mean", "best")] = self._errs[key.replace("mean", "best")][-300:]
            if t_life - t0 < 40:
                keep.append((t0, p16, p40))
        self._pending = keep

    def loop(self):
        m = world = act = None
        self._pending, self._t = [], 0
        self._errs = {"mean_1.6s": [], "best_1.6s": [], "mean_4s": [], "best_4s": []}
        life, t_life, food = 0, 0, 0
        while True:
            with self.lock:
                w, self.want = self.want, None
                nbuf = (self.seq - self.reader) if self.frames else 0
            if w is not None:
                try:
                    m, world, act, res = self._load(w)
                    self.res = res
                    with self.lock:
                        self.frames, self.cfg = [], w
                        self.seq += 1000
                        self.reader = self.seq
                    life, t_life, food = 1, 0, 0
                    self._pending = []
                    self._errs = {k: [] for k in self._errs}
                except Exception as e:  # noqa
                    print("load failed", e, flush=True)
                continue
            if m is None or nbuf >= 120:
                time.sleep(0.05)
                continue
            self._t = t_life
            say = getattr(self, "say_req", None)
            if say and hasattr(world, "instr"):       # LANG worlds: the page typed a sentence -> the arm hears it now
                self.say_req = None
                try:
                    self._say(world, say)
                except Exception as e:  # noqa
                    print("say failed", e, flush=True)
            self._check_paths(world, t_life)
            a, rec, _ = act.observe_act(bf16=self.dev.type == "cuda")
            img = rec[0][0]
            fr = dict(seq=self.seq, life=life, t=t_life, food=food)
            e = img.permute(1, 2, 0).contiguous().cpu().numpy()          # H, W, 6: left rgb, right rgb
            fr["eyeL"], fr["eyeR"], fr["png"] = png64(e[..., :3].copy()), png64(e[..., 3:].copy()), 1
            fr["res"] = img.shape[-1]
            if t_life % 3 == 0:
                if self.gdev is not None:
                    fr["dream"], fr["fear"], fr["wb"], fr["fear10"] = self.imagine(self.mg, act)
                else:                                     # no GPU: fewer, shorter dreams keep the CPU viewer live
                    fr["dream"], fr["fear"], fr["wb"], fr["fear10"] = self.imagine(m, act, steps=50, n=8)
                fr["wb_band"] = self.wb_band
                if self.paths is not None:
                    fr["paths"] = self.paths
            fr["state"] = self.state(world)
            fr["act"] = [round(x, 2) for x in a[0].tolist()]
            if m.intent:                                   # the will's current intention (the slow level)
                code = act.code[:1]
                fr["intent"] = dict(slots=code.view(-1, m.g_cls).argmax(-1).tolist(), age=int(act.ctr[0]), every=int(m.intent))
                if t_life % 3 == 0:                        # the wanted memory, drawn by the mind's eye
                    with torch.no_grad():
                        g = m.goal_dec(code)
                        ft = torch.cat([g, m.sample(m.imagine_z(g))], -1)
                        pic = m.minds_eye(ft).clamp(0, 1)[0]
                    fr["intent"]["pic"] = png64((pic * 255).byte().permute(1, 2, 0).contiguous().cpu().numpy())
            act.advance(a)
            done, trunc, cause, ate = world.step(a)
            t_life += 1
            if ate[0] >= 0:
                food += 1
            if done[0] or trunc[0]:
                fr["end"] = "lived 100 s" if trunc[0] else f"died: {DEATH_CAUSES[int(cause[0])]}"
                world.reset(torch.arange(1, device=self.dev))
                act.first[:] = True
                self._pending = []
                life, t_life, food = life + 1, 0, 0
            with self.lock:
                self.seq += 1
                self.frames.append(fr)
                if len(self.frames) > 400:          # a ring of the last 40 s: every open page reads it, none removes
                    del self.frames[:len(self.frames) - 400]

    def _say(self, w, text):
        """Embed a typed sentence (frozen CLIP, the training map) into what env 0 hears; the world's 'what feeds'
        follows the nearest known phrase (colour, shape), so food still comes only from what was asked."""
        from . import lang_table
        from . import world as _tw
        if not hasattr(self, "_ltab"):
            self._ltab = torch.load(getattr(_tw, "LANG_TABLE"), map_location="cpu")
        t = self._ltab
        v = lang_table.embed([text], t)[0]
        j = int(torch.nn.functional.normalize(t["vec"], dim=-1).matmul(torch.nn.functional.normalize(v, dim=0)).argmax())
        w.instr[0] = v.to(w.instr.device)
        w.tcol[0], w.tshp[0], w.phrase[0] = int(t["col"][j]), int(t["shape"][j]), j
        w.said = (text, j)
        w._sense()

    def table_state(self, w):
        """Creature two (the tabletop arm), in the same shape the page reads, plus a 'table' block."""
        from .world import fk, BALL_R, B_IN, B_WALL, B_H, G_MAX
        from . import world as _tw
        cam = list(getattr(_tw, "CAM", (0.5, -0.22, 0.82)))
        P = fk(w.q[:1])
        pts = [P[k][0].tolist() for k in ("sh", "el", "wr", "root", "tip")]
        r = lambda xs: [round(v, 3) for v in xs]
        far = [-50.0, -50.0]
        t = w.touch[0].tolist()
        return dict(
            pos=r(w.pos[0].tolist()), head=round(float(w.head[0]), 3), gaze=0, L=1.0, boxes=[], lava=[], food=[],
            pred=far, wand=far, strange=far, dying=0, energy=round(float(w.energy[0].clamp(0, 1)), 3),
            health=round(float(w.health[0].clamp(0, 1)), 3),
            body=[0, 0, float(max(t) > 0.2), 0, float(w.held[0])], intensity=[0] * 16, ears=[0] * 8, stamina=None, hunger=None, v5=False,
            table=dict(arm=[r(p) for p in pts], pl=r(P["pl"][0].tolist()), pr=r(P["pr"][0].tolist()), side=r(P["side"][0].tolist()),
                       hand=r(P["hand"][0].tolist()), sens=r(w.senses[0].tolist()), ball=r(w.ball[0].tolist()), ball2=(r(w.ball2[0].tolist()) if getattr(sys.modules[type(w).__module__], 'N_BALLS', 1) > 1 else None), ball_r=BALL_R, held=bool(w.held[0]),
                       basket=r(w.basket[0].tolist()), b_in=B_IN, b_wall=B_WALL, b_h=B_H, touch=r(t),
                       claw=round(float(w.q[0, 4]) / G_MAX, 3), scored=int(w.score_t[0]) > 0,
                       cam=cam, pitch=round(math.degrees(getattr(_tw, "CAM_PITCH", 0.82)), 1), fov=getattr(_tw, "FOV_DEG", 70),
                       base=list(getattr(_tw, "BASE", (0.5, 0.06))), sh_z=getattr(_tw, "SH_Z", 0.12),
                       **self._lang_state(w, r)))

    def _lang_state(self, w, r):
        if not hasattr(w, "instr"):
            return {}
        from . import world as _tw
        pal = getattr(_tw, "OBJ_COLS")
        hexc = lambda c: "#%02x%02x%02x" % tuple(int(255 * x) for x in pal[c])
        objs = []
        for k, bp in enumerate((w.ball, w.ball2)):
            c = int(w.ocol[0, k])
            objs.append(dict(p=r(bp[0].tolist()), c=hexc(max(c, 0)), cube=int(w.oshp[0, k]) == 1,
                             asked=bool(w._match(k)[0]), name=f"{_tw.lang_table_names[0][max(c, 0)]} {_tw.lang_table_names[1][int(w.oshp[0, k])]}"))
        ph = int(w.phrase[0])
        said = getattr(w, "said", None)
        text = said[0] if said and said[1] == ph else w.lang_text[ph]
        return dict(objs=objs, say=text, wrong=int(w.n_wrong[0]))

    def state(self, w):
        if hasattr(w, "basket"):
            return self.table_state(w)
        """The world for the page, copied to the CPU in one go (one GPU sync instead of a hundred)."""
        g = lambda x: x[0].detach().float().reshape(-1)
        parts = dict(pos=g(w.pos), head=g(w.head), gaze=g(torch.as_tensor(w.gaze, device=w.pos.device).reshape(1, -1)),
                     bmin=g(w.bmin), bmax=g(w.bmax), bcol=g(w.bcol), bmov=g(w.bmov), bact=g(w.bact), held=g(w.held),
                     lmin=g(w.lmin), lmax=g(w.lmax), lact=g(w.lact), fpos=g(w.fpos), fkind=g(w.fkind), fup=g(w.fup),
                     pred=g(w.pred), wand=g(w.wand), strange=g(w.strange), dying=g(w.dying), energy=g(w.energy), health=g(w.health), sen=g(w.senses),
                     dash=g(w.dash), dash_on=g(w.dash_on), dash_wind=g(w.dash_wind), prey=g(w.prey), prey_alive=g(w.prey_alive), prey_dead=g(w.prey_dead),
                     arm_a=g(w.arm_a), arm_r=g(w.arm_r), tip=g(w.tip))
        flat = torch.cat(list(parts.values())).cpu().tolist()
        c, k = {}, 0
        for name, t in parts.items():
            c[name] = flat[k:k + t.numel()]; k += t.numel()
        r = lambda xs: [round(v, 2) for v in xs]
        NB, NL, NF = w.bmin.shape[1], w.lmin.shape[1], w.fpos.shape[1]
        bmin, bmax, bcol = (c[n] for n in ("bmin", "bmax", "bcol"))
        sen = c["sen"]
        return dict(
            pos=r(c["pos"]), head=round(c["head"][0], 3), gaze=round(c["gaze"][0], 3), L=L,
            boxes=[r(bmin[3 * i:3 * i + 3] + bmax[3 * i:3 * i + 3] + bcol[3 * i:3 * i + 3]) + [int(c["bmov"][i]), int(c["held"][0] == i)]
                   for i in range(NB) if c["bact"][i]],
            lava=[r(c["lmin"][2 * i:2 * i + 2] + c["lmax"][2 * i:2 * i + 2]) for i in range(NL) if c["lact"][i]],
            food=[r(c["fpos"][3 * i:3 * i + 3]) + [int(c["fkind"][i])] for i in range(NF) if c["fup"][i]],
            pred=r(c["pred"]), wand=r(c["wand"]), strange=r(c["strange"]),
            dying=int(c["dying"][0]), energy=round(min(max(c["energy"][0], 0), 1), 3), health=round(min(max(c["health"][0], 0), 1), 3),
            body=r(sen[:5]), intensity=r(sen[5:21]), ears=r(sen[21:29]), stamina=round(sen[29], 3), hunger=round(sen[30], 3),
            # world 5 (empty / zero in older worlds): the dasher, the small prey and carcasses, the arm
            v5=bool(getattr(self, "world_v", 1) >= 5), prey_r=_wmod.PREY_R, v6=bool(getattr(self, "world_v", 1) >= 6),
            dash=r(c["dash"]), dash_on=bool(c["dash_on"][0]), dash_crouch=bool(c["dash_on"][0] and c["dash_wind"][0] <= 10),
            prey=[r(c["prey"][2 * i:2 * i + 2]) + [1 if c["prey_alive"][i] else 0] for i in range(len(c["prey_alive"]))
                  if c["prey_alive"][i] or c["prey_dead"][i]],
            arm=dict(a=round(c["arm_a"][0], 3), r=round(c["arm_r"][0], 3), tip=r(c["tip"])))

    def take(self, since, most=150):
        with self.lock:
            # frames are shared, not consumed: two open tabs each see every frame (before, each took half)
            fr = [f for f in self.frames if f["seq"] > since][:max(0, most)]
            if fr:
                self.reader = max(self.reader, fr[-1]["seq"])
            return fr


def about(path):
    ck = torch.load(path, map_location="cpu")
    a = ck["args"]
    d = Path(path)
    out = dict(name=mind_name(path), path=path, minutes=round(ck.get("minutes", 0), 1), frames=ck.get("frames"),
               updates=ck.get("updates"), res=a["res"], gamma=a["gamma"], horizon=a["horizon"],
               params=round(sum(v.numel() for v in ck["mind"].values()) / 1e6, 1), drive=a.get("drive", "linear"))
    # how this mind was built (what the About card describes); missing keys = the old default
    keys = dict(recon=0, smell=0, stamina=0, metab=1, world_v=1, jumps="", jump_w=0, init="", gaze=0, fovea=0, eye_sep=0.08,
                life_cap=100, light=0, matter=0, intent=0, heat=1, back_speed=1, ent_per=0, long_fresh=0, seed=0)
    keys.update(curious=0, cur_w=0, recon_focus=0, drive="linear")
    out["cfg"] = {k: a.get(k, v) for k, v in keys.items()}
    from . import world as _w
    if hasattr(_w, "BALL_E"):      # creature two: the table world's own numbers (as this viewer runs it)
        g = lambda k, v=None: getattr(_w, k, v)
        out["table"] = dict(fov=g("FOV_DEG"), max_steps=g("MAX_STEPS"), causes=list(g("DEATH_CAUSES", [])), ball_e=g("BALL_E"),
                            drain=g("DRAIN"), effort=g("EFFORT"), muscle_k=g("MUSCLE_K", 1.0), p_around=g("P_AROUND", 0.0),
                            p_held_over=g("P_HELD_OVER", 0.0), p_held=g("P_HELD", 0.0), p_under=g("P_UNDER", 0.0),
                            ball_r=g("BALL_R"), g_max=g("G_MAX"), cam=list(g("CAM", ())), pitch=round(math.degrees(g("CAM_PITCH", 0.0)), 1))
    b = d.with_suffix(".bench.json")
    if b.exists():
        bb = {k: v for k, v in json.loads(b.read_text()).items() if isinstance(v, dict) and v.get("lives", 0) >= 32}
        if bb:
            out["bench"] = bb
    return out


def curves(path):
    log = Path(path).parent / "log.jsonl"
    rows = []
    if log.exists():
        for line in log.read_text().splitlines():
            try:
                rows.append(json.loads(line))
            except Exception:  # noqa
                pass
    mins = torch.load(path, map_location="cpu").get("minutes", 1e9)
    return [r for r in rows if r.get("min", 0) <= mins + 0.01]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="/workspace/oazy_runs/survive")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    torch.set_num_threads(8)
    gdev = torch.device(a.device) if (a.device != "cpu" and torch.cuda.is_available()) else None
    sim = Sim(a.runs, torch.device("cpu"), gdev)
    ms = sim.minds()
    if ms:
        sim.select(ms[-1]["path"], "test", 1)

    class H(BaseHTTPRequestHandler):
        def log_message(self, *x):
            pass

        def send(self, obj, ctype="application/json"):
            body = obj if isinstance(obj, bytes) else json.dumps(obj, separators=(",", ":")).encode()
            gz = len(body) > 2048 and "gzip" in self.headers.get("Accept-Encoding", "")
            if gz:
                body = gzip.compress(body, 5)
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            if gz:
                self.send_header("Content-Encoding", "gzip")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            try:
                if u.path == "/":
                    self.send(PAGE.read_bytes(), "text/html; charset=utf-8")
                elif u.path == "/api/minds":
                    self.send(dict(minds=sim.minds(), cfg=sim.cfg))
                elif u.path == "/api/frames":
                    self.send(dict(frames=sim.take(int(q.get("since", -1)), int(q.get("max", 150))), cfg=sim.cfg))
                elif u.path == "/api/select":
                    sim.select(q["mind"], q.get("mode", "test"), int(q.get("seed", int(time.time()) % 100000)),
                               det=q.get("act", "habit") != "wobble")
                    self.send(dict(ok=True))
                elif u.path == "/api/say":
                    sim.say_req = q.get("text", "")[:200]
                    self.send(dict(ok=True))
                elif u.path == "/api/about":
                    self.send(about(q["mind"]))
                elif u.path == "/api/curves":
                    self.send(dict(rows=curves(q["mind"])))
                elif u.path == "/story":
                    self.send((Path(__file__).parent / "story.html").read_bytes(), "text/html; charset=utf-8")
                elif u.path.startswith("/media/"):
                    # read-only: plain files from survive/media (no sub-folders, known types only)
                    name = Path(u.path[len("/media/"):]).name
                    types_ = {".gif": "image/gif", ".png": "image/png", ".json": "application/json", ".mp4": "video/mp4"}
                    f = Path(__file__).parent / "media" / name
                    if f.suffix in types_ and f.is_file():
                        self.send(f.read_bytes(), types_[f.suffix])
                    else:
                        self.send_error(404)
                else:
                    self.send_error(404)
            except Exception as e:  # noqa
                self.send(dict(error=str(e)))

    print(f"Creature page on http://0.0.0.0:{a.port}", flush=True)
    ThreadingHTTPServer(("0.0.0.0", a.port), H).serve_forever()


if __name__ == "__main__":
    main()
