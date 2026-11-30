"""Creature two: a robot arm on a tabletop (drop-in for survive.world; select with SURVIVE_WORLD=table).

The world: a 1 m x 1 m table with a low rim, one ball (r 3 cm) and an open box, "the basket"
(14 cm inside, 5 cm walls). Simple but real physics: gravity, bounces, rolling friction, walls,
the ball pushed by the claw plates, a friction grasp when both inner faces squeeze it.

The robot: a fixed base at the near edge, two eyes on a head above it looking down at the table
(the same ray caster as creature one, pitched down), and one arm:
    shoulder yaw, shoulder pitch, elbow, wrist pitch, and a claw of two flat plates.
Muscles (5, in -1..1): the four joints are speeds (relaxed = the arm holds still); the claw is a
spring that is open when relaxed and closes as its muscle pulls (pulling past the ball = squeezing). Body feelings (senses): energy, health, 4 touch sensors (inner and
outer face of each plate), the 4 joint angles and the claw opening it feels.

Its only drive is the same as creature one's: wellbeing = (energy + health) / 2. Energy drains
slowly, faster when the arm works hard; at 0 the life ends. Slamming the claw into the table or
basket hurts (health). The world has ONE rule that feeds it: a ball that lands in the basket gives
energy (like a feeder), and a new ball appears. Nothing tells it to grasp, lift or carry.

To make the first discovery possible, the world (never the reward) starts kind: some lives start
with the ball already in its claw, sometimes right above the basket; some new balls appear just
under the claw. Test worlds ("test") use the same mix; "hard" never starts it with a ball.
"""
from __future__ import annotations

import math
import os

import torch

# ---- the contract with survive.train / render ---------------------------------------------------
ACT = 5
# LANG worlds: the arm also HEARS an instruction ("put the red cube in the basket"), a frozen CLIP phrase vector
# (survive/lang_table.py) appended to its senses; only the named object feeds it.
LANG = os.environ.get("LANG_WORLD", "0") == "1"
LANG_D = int(os.environ.get("LANG_D", "32"))
SENSES = 11 + (LANG_D if LANG else 0)
DEATH_CAUSES = ["cap", "hunger", "pain"]
NF = 1
DT = 0.1
SUB = 5                      # physics substeps per step
MAX_STEPS = 1200             # 120 s life cap
LIGHT = 0
L = 1.0                      # the table (the renderer's "room")
WALL_H = 0.04                # the rim
EYE_H = 0.0                  # the camera height lives in pos[:, 2]
EYE_SEP = 0.03               # half the distance between the eyes
CAM = (0.5, -0.22, 0.82)     # a tall head behind the base: the arm can't reach up in front of its eyes (t2 parked the claw there)
CAM_PITCH = math.radians(47)
FOV_DEG = 70                 # narrower eyes than creature one: it looks at a table, not a room
TILE = 0.1                   # the table top: 10 cm tiles (depth cues)
OUTSIDE = (0.30, 0.30, 0.34) # the floor far below, beyond the table

# ---- body -----------------------------------------------------------------------------------------
BASE = (0.5, 0.06)
SH_Z = 0.12                  # shoulder height (on a short post)
L1, L2, L3, LF = 0.46, 0.44, 0.05, 0.07     # upper arm, forearm, hand, finger plates (was .30/.28: half the 1 m table was out of reach)
PT, PW = 0.010, 0.040        # plate thickness, plate width
G_MAX = max(0.11, 2 * float(os.environ.get("BALL_R", "0.035")) + 0.04)   # widest claw opening (gap between inner faces)
LO = torch.tensor([-1.75, -0.35, 0.0, -1.9, 0.0])
HI = torch.tensor([1.75, 1.4, 2.7, 1.9, G_MAX])      # shoulder lifts to 80 deg: the long arm still stays >= 33 cm from the eyes
RATE = torch.tensor([0.15, 0.15, 0.18, 0.3, 0.025])   # rad/step; slower than before for the longer arm (tip ~1.4 m/s)   # per step
# ---- things ---------------------------------------------------------------------------------------
BALL_R = float(os.environ.get("BALL_R", "0.035"))   # 0.035 = 2-3 px far away in 64 px eyes; 0.05 doubles its area
B_IN, B_WALL, B_H = float(os.environ.get("B_IN", "0")) or max(0.07, float(os.environ.get("BALL_R", "0.035")) + 0.035), 0.01, 0.05        # basket inner half size, wall thickness, height
BALL_E = 1.0                 # a ball in the basket fills the tank (0.4 paid less than fetching it cost; at 0.7 a scripted arm only broke even)
DRAIN = 1 / 600              # per step (60 s from full, resting)
EFFORT = 0.001               # extra drain at full joint speed (all joints)
N_BALLS = 2 if LANG else int(os.environ.get("N_BALLS", "1"))   # balls on the table at once (1 or 2)
_rf = os.environ.get("REFILL", "1,3" if N_BALLS > 1 else "")   # after a score, a new ball comes in REFILL "lo,hi" seconds (random); "" = the old fixed 1.1 s
assert not (N_BALLS > 1 and os.environ.get("LOST_WAIT", "0") not in ("", "0")), "LOST_WAIT is single-ball only"
REFILL = tuple(int(round(float(x) / 0.1)) for x in _rf.split(",")) if _rf else None
BASKET_MOVE = os.environ.get("BASKET_MOVE", "0") == "1"   # after each score the basket also moves to a new random spot
LANG_TABLE = os.environ.get("LANG_TABLE", "/workspace/oazy_runs/lang_table.pt")
LANG_ANY_P = float(os.environ.get("LANG_ANY_P", "0"))   # training curriculum: share of requests where ANY object feeds (learn the new looks first)
# an easier language world (training only): objects drawn only from these colours / shapes, e.g. LANG_COLS=0,1 (red, green)
# LANG_SHAPES=0 (balls): the two objects differ by colour alone -> tests whether listening can be learned at all
LANG_COLS = [int(x) for x in os.environ.get("LANG_COLS", "0,1,2,3,4").split(",")]
LANG_SHAPES = [int(x) for x in os.environ.get("LANG_SHAPES", "0,1").split(",")]
LANG_LIE = os.environ.get("LANG_LIE", "0") == "1"        # test only: it hears the name of the OTHER object (food still from the asked one) -> does it listen?
LANG_SPLIT = os.environ.get("LANG_SPLIT", "train")      # what test worlds say: train | words (unseen words) | combo (unseen objects)
lang_table_names = (["red", "green", "blue", "yellow", "purple"], ["ball", "cube"])
OBJ_COLS = [(1.0, 0.22, 0.12), (0.15, 0.72, 0.22), (0.18, 0.32, 1.0), (1.0, 0.88, 0.12), (0.62, 0.22, 0.85)]   # red green blue yellow purple
LOST_WAIT = int(float(os.environ.get("LOST_WAIT", "0")) / 0.1)   # seconds before a lost ball (off the table / dead spot) is replaced (0 = at once)
R_DEAD = float(os.environ.get("R_DEAD", "0"))   # a loose ball resting closer than this to the base (out of the claw's reach) is swept away and a new one appears (0 = off)
CLAW_EFFORT = float(os.environ.get("CLAW_EFFORT", "0"))   # extra drain per step at a full claw squeeze/pull (|claw muscle| = 1); 0 = the claw is free
GRAV, REST, ROLL = 9.81, 0.35, 2.5
P_HELD_OVER = float(os.environ.get("P_HELD_OVER", "0.2"))   # life starts: ball in the claw above the basket
P_HELD = float(os.environ.get("P_HELD", "0.1"))             # ... ball in the claw anywhere
CLAW_SPEED = int(os.environ.get("CLAW_SPEED", "0"))         # 1: the claw keeps its opening when relaxed (a grasp lasts without effort; letting go is a choice)
START_E = float(os.environ.get("START_E", "0.8"))         # life starts with energy START_E..1
HELD_D = float(os.environ.get("HELD_D", "0"))
HELD_GROW = int(os.environ.get("HELD_GROW", "0"))           # 1: start "over" starts at 3 cm and widen toward HELD_D as the creature scores               # "over" starts: basket up to HELD_D m from the held ball (0 = right under it)
NEAR = float(os.environ.get("NEAR", "0"))                   # share of balls that appear right beside the basket (a gentler world;
                                                            # training may fade it as the creature succeeds: World.near)
P_AROUND = float(os.environ.get("P_AROUND", "0"))   # life starts: ball on the table between the OPEN plates (one squeeze grabs it)
MUSCLE_K = float(os.environ.get("MUSCLE_K", "1"))   # muscles follow the command with a lag: m += K*(a-m); 1 = no lag
P_UNDER = 0.4                # a new ball appears just under the claw


def set_gaze(deg):
    pass


def set_light(n):
    pass


def set_arm_seen(on):
    pass


def set_body(*a, **k):
    pass


def _dirs(th0):
    """Horizontal forward (yaw 0 = +y) and side vectors."""
    f = torch.stack([-torch.sin(th0), torch.cos(th0)], -1)
    s = torch.stack([torch.cos(th0), torch.sin(th0)], -1)
    return f, s


def fk(q):
    """q: (..., 5) -> dict of 3D points (..., 3) and frames for the plates."""
    th0, a1 = q[..., 0], q[..., 1]
    a2 = a1 - q[..., 2]
    a3 = a2 - q[..., 3]
    f, s = _dirs(th0)
    dev = q.device
    base = torch.tensor(BASE, device=dev).expand(*q.shape[:-1], 2)

    def pt(r, z):
        return torch.cat([base + f * r[..., None], z[..., None]], -1)
    r1, z1 = L1 * torch.cos(a1), SH_Z + L1 * torch.sin(a1)
    r2, z2 = r1 + L2 * torch.cos(a2), z1 + L2 * torch.sin(a2)
    r3, z3 = r2 + L3 * torch.cos(a3), z2 + L3 * torch.sin(a3)
    r4, z4 = r3 + LF * torch.cos(a3), z3 + LF * torch.sin(a3)
    sh = pt(torch.zeros_like(r1), torch.full_like(r1, SH_Z))
    el, wr, root, tip = pt(r1, z1), pt(r2, z2), pt(r3, z3), pt(r4, z4)
    hand = torch.stack([f[..., 0] * torch.cos(a3), f[..., 1] * torch.cos(a3), torch.sin(a3)], -1)   # along the plates
    side = torch.cat([s, torch.zeros_like(s[..., :1])], -1)
    up = torch.cross(hand, side, dim=-1)
    g = q[..., 4]
    mid = (root + tip) / 2
    off = (g / 2 + PT / 2)[..., None] * side
    return dict(sh=sh, el=el, wr=wr, root=root, tip=tip, hand=hand, side=side, up=up,
                pl=mid - off, pr=mid + off, grip=root + hand * (LF * 0.55))


def ik_pitch(xyz, g, phi):
    """Joint angles that put the grip point at xyz with the hand pitched phi (rad, -pi/2 = straight down)."""
    base = torch.tensor(BASE, device=xyz.device)
    d = xyz[:, :2] - base
    th0 = torch.atan2(-d[:, 0], d[:, 1])
    reach = L3 + LF * 0.55
    R = d.norm(dim=-1) - reach * math.cos(phi)
    Z = xyz[:, 2] - reach * math.sin(phi) - SH_Z
    D = ((R ** 2 + Z ** 2 - L1 ** 2 - L2 ** 2) / (2 * L1 * L2)).clamp(-1, 1)
    el = torch.acos(D)
    a1 = torch.atan2(Z, R) + torch.atan2(L2 * torch.sin(el), L1 + L2 * torch.cos(el))
    th3 = a1 - el - phi
    return torch.stack([th0, a1, el, th3, torch.full_like(th0, g)], -1)


def ik_down(xyz, g):
    """Grip at xyz, hand as close to straight down as the joint limits allow (tries -90 deg, then flatter)."""
    lo, hi = LO.to(xyz.device), HI.to(xyz.device)
    best = ik_pitch(xyz, g, -math.pi / 2)
    done = ((best >= lo) & (best <= hi)).all(-1) & ((fk(best)["grip"] - xyz).norm(dim=-1) < 0.01)
    for deg in (-75, -60, -45, -30, -15):
        q = ik_pitch(xyz, g, math.radians(deg))
        fit = ((q >= lo) & (q <= hi)).all(-1) & ((fk(q)["grip"] - xyz).norm(dim=-1) < 0.01)
        use = fit & ~done
        best = torch.where(use[:, None], q, best)
        done = done | fit
    return best


def obb_contact(p, c, ax, half):
    """Sphere centre p (B,3) vs an oriented box (centre c, axes ax = 3 x (B,3), half extents).
    Returns the distance from p to the box, the unit normal (box -> p) and p in box coordinates."""
    d = p - c
    loc = torch.stack([(d * a).sum(-1) for a in ax], -1)
    hh = torch.tensor(half, device=p.device)
    cl = torch.maximum(torch.minimum(loc, hh), -hh)
    diff = loc - cl
    dist = diff.norm(dim=-1)
    inside = dist < 1e-7
    # inside the box: push out along the side axis (the plates are thin)
    sgn = torch.where(loc[..., 1] >= 0, 1.0, -1.0)
    diff = torch.where(inside[..., None], torch.stack([torch.zeros_like(sgn), sgn, torch.zeros_like(sgn)], -1), diff)
    nl = diff / diff.norm(dim=-1, keepdim=True).clamp(min=1e-9)
    n = nl[..., :1] * ax[0] + nl[..., 1:2] * ax[1] + nl[..., 2:3] * ax[2]
    dist = torch.where(inside, -(hh[1] - loc[..., 1].abs()), dist)
    return dist, n, loc


def held_pos(P, off):
    """Where a held ball sits: fixed in the claw's frame (where it was caught), between the plates."""
    mid = (P["pl"] + P["pr"]) / 2
    return mid + off[..., 0:1] * P["hand"] + off[..., 1:2] * P["side"] + off[..., 2:3] * P["up"]


def link_points(P):
    """Spheres along the upper arm, forearm and hand that push the ball (r LINK_R)."""
    pts = []
    for a_, b_, k in ((P["sh"], P["el"], 6), (P["el"], P["wr"], 6), (P["wr"], P["root"], 1)):
        for i in range(k):
            pts.append(a_ + (b_ - a_) * ((i + 0.5) / k))
    return torch.stack(pts, -2)


LINK_R = 0.02
GRIP_OFF = (LF * 0.05, 0.0, 0.0)


class Mode:
    def __init__(self, name):
        self.name = name
        self.curriculum = name != "hard"
        self.far = name == "hard"


def _boxes(p, v, mn, mx):
    """Ball (centre p, vel v) against solid boxes mn/mx (B,K,3): pushed out, bounced. A centre that got
    inside a box leaves along the axis of least penetration (not straight up: the post is taller than the ball)."""
    for j in range(mn.shape[1]):
        lo, hi = mn[:, j], mx[:, j]
        qn = torch.maximum(torch.minimum(p, hi), lo)
        d = p - qn
        dist = d.norm(dim=-1)
        inside = dist < 1e-7
        pen = torch.cat([p - lo, hi - p], -1)                    # B,6: distance to each face
        pen[:, 2] = 1e9                                          # never out through the bottom (the table)
        k = pen.argmin(-1)
        ax, sg = k % 3, torch.where(k < 3, -1.0, 1.0)
        n_in = torch.nn.functional.one_hot(ax, 3).float() * sg[:, None]
        face = torch.where(k[:, None] < 3, lo.gather(1, ax[:, None]), hi.gather(1, ax[:, None]))
        q_in = p.clone().scatter(1, ax[:, None], face)
        n = torch.where(inside[:, None], n_in, d / dist.clamp(min=1e-7)[:, None])
        qn = torch.where(inside[:, None], q_in, qn)
        hit = inside | (dist < BALL_R)
        p = torch.where(hit[:, None], qn + n * BALL_R, p)
        vn = (v * n).sum(-1)
        v = torch.where((hit & (vn < 0))[:, None], v - (1 + REST) * vn[:, None] * n, v)
    return p, v


class Demo:
    """A scripted pick-and-place arm (for optional demonstrations: it shows what the body can do;
    the creature's pay is unchanged). Phases: above ball, down, squeeze, up, over basket, open."""

    def __init__(self, B, dev, noise=0.2):
        self.phase = torch.zeros(B, dtype=torch.long, device=dev)
        self.timer = torch.zeros(B, device=dev)
        self.noise = noise

    def reset(self, idx):
        self.phase[idx] = 0
        self.timer[idx] = 0

    def act(self, w):
        B, dev = w.B, w.dev
        b = w.target_pos() if LANG else w.ball
        above = torch.cat([b[:, :2], torch.full((B, 1), 0.14, device=dev)], -1)
        low = torch.cat([b[:, :2], torch.full((B, 1), BALL_R, device=dev)], -1)
        bk = torch.cat([w.basket, torch.full((B, 1), 0.16, device=dev)], -1)
        ph = self.phase
        tgt = torch.where((ph == 0)[:, None], above, torch.where((ph <= 2)[:, None], low,
                          torch.where((ph == 3)[:, None], above, bk)))
        q = ik_down(tgt, G_MAX)
        a = ((q - w.q) / w.rate).clamp(-1, 1)
        a[:, 4] = torch.where((ph >= 2) & (ph <= 4), torch.ones_like(a[:, 4]), -torch.ones_like(a[:, 4]))
        a = (a + self.noise * torch.randn_like(a)).clamp(-1, 1)
        err = (fk(w.q)["grip"] - tgt).norm(dim=-1)
        self.timer += 1
        t = self.timer
        nxt = ((ph == 0) & (err < 0.03)) | ((ph == 1) & (err < 0.02)) | ((ph == 2) & (t > (9 if CLAW_SPEED else 3))) | \
              ((ph == 3) & (err < 0.04)) | ((ph == 4) & (err < 0.03)) | ((ph == 5) & (t > (9 if CLAW_SPEED else 4))) | (t > 40)
        self.phase = torch.where(nxt, (ph + 1) % 6, ph)
        self.timer = torch.where(nxt, torch.zeros_like(t), t)
        lost = (self.phase >= 3) & (self.phase <= 4) & ~w.held
        self.phase = torch.where(lost, torch.zeros_like(self.phase), self.phase)
        return a


class World:
    def __init__(self, B, dev, mode="train", seed=0, compile=False, rooms=0):
        self.B, self.dev = B, dev
        self.mode = Mode(mode)
        self.g = torch.Generator(device=dev)
        self.g.manual_seed(int(seed) * 7919 + {"train": 0, "test": 1, "hard": 2}.get(mode, 3))
        z = lambda *s, dt=torch.float32: torch.zeros(*s, device=dev, dtype=dt)
        self.lo, self.hi, self.rate = LO.to(dev), HI.to(dev), RATE.to(dev)
        self.q = z(B, 5)
        self.qv = z(B, 5)                               # the arm's real motion last step
        self.m = z(B, 5)                                # muscle activation (follows the command with a lag)
        self.ball, self.bv = z(B, 3), z(B, 3)
        # N_BALLS 2: a second ball. Slot 1 (self.ball) is always the one the claw can grasp: the one nearest the claw
        # while nothing is held (the two swap slots then); slot 2 is a loose ball with the same physics, pushed by the arm.
        self.ball2, self.bv2 = z(B, 3), z(B, 3)
        if LANG:
            t = torch.load(LANG_TABLE, map_location="cpu")
            assert t["D"] == LANG_D, f"lang table has D={t['D']}, LANG_D={LANG_D}"
            self.lang_vec = t["vec"].to(dev)
            self.lang_text = t["text"]
            self.lang_held = [tuple(h) for h in t["held"]]
            self.split = 0 if self.mode.name == "train" else ["train", "words", "combo"].index(LANG_SPLIT)
            idx_lists = [[[[] for _ in range(2)] for _ in range(5)] for _ in range(3)]
            for i, (c, sh, sp) in enumerate(zip(t["col"].tolist(), t["shape"].tolist(), t["split"].tolist())):
                idx_lists[sp][c][sh].append(i)
            mx = max(1, max(len(l) for a in idx_lists for b in a for l in b))
            self.ph_idx = torch.zeros(3, 5, 2, mx, dtype=torch.long, device=dev)
            self.ph_n = torch.zeros(3, 5, 2, dtype=torch.long, device=dev)
            for sp in range(3):
                for c in range(5):
                    for sh in range(2):
                        l = idx_lists[sp][c][sh]
                        self.ph_n[sp, c, sh] = len(l)
                        if l:
                            self.ph_idx[sp, c, sh, :len(l)] = torch.tensor(l, device=dev)
            self.held_mask = torch.zeros(5, 2, dtype=torch.bool, device=dev)
            for c, sh in self.lang_held:
                self.held_mask[c, sh] = True
            self.ocol = torch.full((B, 2), -1, dtype=torch.long, device=dev)     # each object's colour / shape (slot 1, slot 2)
            self.oshp = torch.zeros(B, 2, dtype=torch.long, device=dev)
            self.tcol = torch.zeros(B, dtype=torch.long, device=dev)            # what it was asked for
            self.tshp = torch.zeros(B, dtype=torch.long, device=dev)
            self.phrase = torch.zeros(B, dtype=torch.long, device=dev)
            self.instr = z(B, LANG_D)
            self.any_ok = torch.zeros(B, dtype=torch.bool, device=dev)          # this request: any object feeds (curriculum, train only)
            self.n_wrong = z(B)                                                  # wrong objects dropped in the basket this life (a diagnostic)
        self.score2_t = z(B, dt=torch.long)
        self.held = z(B, dt=torch.bool)
        self.hold_off = torch.tensor(GRIP_OFF, device=dev).expand(B, 3).clone()   # the held ball in the claw's frame
        self.basket = z(B, 2)
        self.energy, self.health = z(B), z(B)
        self.touch = z(B, 4)
        self.t = z(B, dt=torch.long)
        self.dead = z(B, dt=torch.bool)
        self.cause = z(B, dt=torch.long)
        self.dying = z(B, dt=torch.long)
        self.lost_t = z(B, dt=torch.long)              # >0: the ball was lost, a new one comes when this runs out
        self.score_t = z(B, dt=torch.long)             # >0: the ball sits in the basket, a new one soon
        self.held_d = min(HELD_D, 0.03) if (HELD_GROW and self.mode.name == "train") else HELD_D                          # basket distance for "over" starts (HELD_GROW: training widens it as it succeeds)
        self.near = NEAR if self.mode.name == "train" else 0.0     # balls beside the basket (train worlds only, so tests stay comparable; training may fade it)
        self.ball_col = z(B, 3)
        self.basket_col = z(B, 3)
        self.floor_col = z(B, 2, 3)
        self.wall_col = z(B, 4, 3)
        self.arm_col = z(B, 3)
        self.senses = z(B, SENSES)
        self.pos = torch.tensor(CAM, device=dev).expand(B, 3).clone()
        self.head = torch.full((B,), math.pi / 2, device=dev)
        self.pitch = torch.full((B,), CAM_PITCH, device=dev)
        self.reset(torch.arange(B, device=dev))

    def _rand(self, *shape):
        return torch.rand(*shape, generator=self.g, device=self.dev)

    # ------------------------------------------------------------------ generation
    def _reach_xy(self, n, rmin, rmax, yaw):
        r = rmin + self._rand(n) * (rmax - rmin)
        th = (self._rand(n) * 2 - 1) * yaw
        f, _ = _dirs(th)
        xy = torch.tensor(BASE, device=self.dev) + f * (r[:, None] + 0.0)
        return xy.clamp(0.08, L - 0.08)                  # on the table, clear of the rim

    def _pose(self, n):
        """A random arm pose with the claw 8-25 cm above the table, pointing down-ish."""
        q = torch.zeros(n, 5, device=self.dev)
        q[:, 0] = (self._rand(n) * 2 - 1) * 1.2
        q[:, 1] = 0.2 + self._rand(n) * 0.9
        q[:, 2] = 0.9 + self._rand(n) * 1.2
        q[:, 3] = 0.3 + self._rand(n) * 0.9
        q[:, 4] = G_MAX * (0.6 + 0.4 * self._rand(n))
        return q

    def reset(self, idx):
        if len(idx) == 0:
            return
        n, dev = len(idx), self.dev
        far = self.mode.far
        self.basket[idx] = self._reach_xy(n, 0.50 if far else 0.32, 0.82 if far else 0.70, 1.3)
        q = self._pose(n)
        # the arm must clear the table; redraw bad poses a few times, else a safe default
        for _ in range(4):
            bad = ~self._ok(q, idx)
            if not bad.any():
                break
            q[bad] = self._pose(int(bad.sum()))
        bad = ~self._ok(q, idx)
        q[bad] = torch.tensor([0.0, 0.8, 1.3, 0.5, G_MAX], device=dev)   # claw 13 cm above the table (the old one had a plate 9 mm inside it)
        self.q[idx] = q
        self.qv[idx] = 0
        self.m[idx] = 0
        self.held[idx] = False
        self.bv[idx] = 0
        self._new_ball(idx, start=True)
        self.energy[idx] = START_E + (1 - START_E) * self._rand(n)   # a full tank at birth made the free first drop worth ~0.1
        self.health[idx] = 1.0
        self.t[idx] = 0
        self.dead[idx] = False
        self.cause[idx] = 0
        self.score_t[idx] = 0
        self.lost_t[idx] = 0
        if LANG:
            self.n_wrong[idx] = 0
        if N_BALLS > 1:
            self.score2_t[idx] = 0
            self._new_ball(idx, slot=2)
        if LANG:
            self._pick_instr(idx)
        self.touch[idx] = 0
        jit = lambda *s: 1 + (self._rand(n, *s) * 2 - 1) * 0.08
        self.ball_col[idx] = torch.tensor([1.0, 0.25, 0.12], device=dev) * jit(3)
        self.basket_col[idx] = torch.tensor([0.45, 0.55, 0.85], device=dev) * jit(3)
        self.floor_col[idx] = torch.tensor([[0.80, 0.72, 0.58], [0.76, 0.68, 0.54]], device=dev) * jit(1, 3)
        self.wall_col[idx] = torch.tensor([0.55, 0.45, 0.35], device=dev) * jit(4, 3)
        self.arm_col[idx] = torch.tensor([0.22, 0.26, 0.45], device=dev) * jit(3)   # dark blue: stands out on the beige table (light grey nearly vanished)
        self._sense()

    def _new_ball(self, idx, start=False, slot=1):
        """Place a ball for envs idx: on the table, under the claw, or (life start) in the claw. slot 2: the second ball."""
        n, dev = len(idx), self.dev
        u = self._rand(n)
        cur = self.mode.curriculum
        P = fk(self.q[idx])
        held = torch.zeros(n, dtype=torch.bool, device=dev)
        if start and cur:
            over = u < P_HELD_OVER
            held = u < P_HELD_OVER + P_HELD
            # "over": move the basket under the claw (if the claw is above the table, inside the reach)
            gxy = P["grip"][:, :2]
            if self.held_d > 0:
                # graded starts: the basket 0..HELD_D away from the held ball (a short carry, then a longer one)
                ang = self._rand(n) * 2 * math.pi
                gxy = gxy + (self._rand(n) * self.held_d)[:, None] * torch.stack([ang.cos(), ang.sin()], -1)
            gxy = gxy.clamp(B_IN + B_WALL + 0.02, L - B_IN - B_WALL - 0.02)
            ok_over = over & (P["grip"][:, 2] > B_H + BALL_R + 0.02)
            b = self.basket[idx]
            self.basket[idx] = torch.where(ok_over[:, None], gxy, b)
        xy = self._reach_xy(n, 0.25, 0.85, 1.4)
        other = None
        if N_BALLS > 1:
            other = (self.ball if slot == 2 else self.ball2)[idx, :2]
        # keep loose balls out of the basket footprint (and off the other ball)
        for _ in range(6):
            inb = ((xy - self.basket[idx]).abs() < B_IN + B_WALL + BALL_R + 0.02).all(-1)
            if other is not None:
                inb = inb | ((xy - other).norm(dim=-1) < 2 * BALL_R + 0.03)
            if not inb.any():
                break
            xy = torch.where(inb[:, None], self._reach_xy(n, 0.25, 0.85, 1.4), xy)
        if cur and not start and slot == 1:
            under = (self._rand(n) < P_UNDER) & (P["grip"][:, 2] > 0.02)
            gxy = P["grip"][:, :2].clamp(0.05, L - 0.05)
            inb = ((gxy - self.basket[idx]).abs() < B_IN + B_WALL + BALL_R + 0.02).all(-1)
            xy = torch.where((under & ~inb)[:, None], gxy, xy)
        if self.near > 0:
            # a gentler world: some balls appear just outside the basket wall (1-10 cm gap, any side), on the table
            fp = B_IN + B_WALL + BALL_R + 0.02                       # the footprint kept clear above
            side = (self._rand(n) * 4).long()
            nrm = torch.tensor([[1., 0.], [-1., 0.], [0., 1.], [0., -1.]], device=dev)[side]
            tan = torch.stack([-nrm[:, 1], nrm[:, 0]], -1)
            nxy = self.basket[idx] + nrm * (fp + 0.01 + self._rand(n)[:, None] * 0.09) + tan * ((self._rand(n)[:, None] * 2 - 1) * fp)
            r = (nxy - torch.tensor(BASE, device=dev)).norm(dim=-1)
            ok = (self._rand(n) < self.near) & (r > 0.25) & (r < 0.85) & (nxy > 0.08).all(-1) & (nxy < L - 0.08).all(-1)
            xy = torch.where(ok[:, None], nxy, xy)
        pos = torch.cat([xy, torch.full((n, 1), BALL_R, device=dev)], -1)
        if slot == 2:
            self.ball2[idx] = pos
            self.bv2[idx] = 0
            if LANG:
                self._new_attrs(idx, 1)
            return
        if start and cur and P_AROUND > 0:
            # the open claw already around the ball on the table (if that pose is reachable and clear)
            around = (u >= P_HELD_OVER + P_HELD) & (u < P_HELD_OVER + P_HELD + P_AROUND)
            qa = ik_down(pos, G_MAX)
            use = torch.zeros_like(around)
            for _ in range(6):                     # near balls (< 30 cm) can't be reached hand-down: redraw farther
                fits = ((qa >= self.lo) & (qa <= self.hi)).all(-1) & ((fk(qa)["grip"] - pos).norm(dim=-1) < 0.01)
                fits = fits & self._ok(qa, idx) & ~(((pos[:, :2] - self.basket[idx]).abs() < B_IN + B_WALL + BALL_R + 0.02).all(-1))
                use = use | (around & fits)
                redo = around & ~use
                if not redo.any():
                    break
                p2 = torch.cat([self._reach_xy(n, 0.30, 0.80, 1.4), torch.full((n, 1), BALL_R, device=dev)], -1)
                pos = torch.where(redo[:, None], p2, pos)
                qa = torch.where(redo[:, None], ik_down(pos, G_MAX), qa)
            self.q[idx] = torch.where(use[:, None], qa, self.q[idx])
        off0 = torch.tensor(GRIP_OFF, device=dev).expand(n, 3)
        pos = torch.where(held[:, None], held_pos(P, off0), pos)
        self.hold_off[idx] = off0
        self.ball[idx] = pos
        self.bv[idx] = 0
        self.held[idx] = held
        if LANG:
            if start:
                self.ocol[idx] = -1
            self._new_attrs(idx, 0)
        q = self.q[idx]
        q[:, 4] = torch.where(held, torch.full_like(q[:, 4], 2 * BALL_R - 0.004), q[:, 4])
        self.q[idx] = q

    # ------------------------------------------------------------------ geometry
    def _walls(self, bxy, post=True):
        """The basket's 4 walls (+ the arm's post, solid for the ball and the arm) as AABBs: (B,4|5,3) min and max."""
        dev = bxy.device
        o, w, h = B_IN + B_WALL / 2, B_WALL / 2, B_H
        c = torch.tensor([[-o, 0], [o, 0], [0, -o], [0, o]], device=dev)
        hx = torch.tensor([[w, B_IN + B_WALL], [w, B_IN + B_WALL], [B_IN + B_WALL, w], [B_IN + B_WALL, w]], device=dev)
        cen = bxy[:, None] + c
        mn = torch.cat([cen - hx, torch.zeros(*cen.shape[:2], 1, device=dev)], -1)
        mx = torch.cat([cen + hx, torch.full((*cen.shape[:2], 1), h, device=dev)], -1)
        if post:
            n = bxy.shape[0]
            mn = torch.cat([mn, torch.tensor([BASE[0] - 0.03, BASE[1] - 0.03, 0.0], device=dev).expand(n, 1, 3)], 1)
            mx = torch.cat([mx, torch.tensor([BASE[0] + 0.03, BASE[1] + 0.03, SH_Z - 0.02], device=dev).expand(n, 1, 3)], 1)
        return mn, mx

    def _arm_points(self, P):
        """Points that must stay above the table and outside the basket walls (B,K,3)."""
        lo = -P["up"] * (PW / 2)
        pts = [P["el"], P["wr"], P["root"], P["tip"]]
        for c in (P["pl"], P["pr"]):
            for a in (-1, 1):
                pts.append(c + P["hand"] * (a * LF / 2) + lo)
                pts.append(c + P["hand"] * (a * LF / 2) - lo)
        return torch.stack(pts, 1)

    def _ok(self, q, idx=None):
        P = fk(q)
        pts = self._arm_points(P)
        ok = (pts[..., 2] > 0.003).all(-1)
        inside_table = ((pts[..., :2] > 0.0) & (pts[..., :2] < L)).all(-1)    # beyond the rim: no table under it
        ok = ok | ~inside_table.any(-1) & False
        bxy = self.basket if idx is None else self.basket[idx]
        mn, mx = self._walls(bxy)
        inw = ((pts[:, :, None] > mn[:, None] - 0.004) & (pts[:, :, None] < mx[:, None] + 0.004)).all(-1).any(-1).any(-1)
        ok = ok & ~inw
        if idx is None:      # a ball in the claw is solid too: it can't be pushed into the table or a wall
            bp = held_pos(P, self.hold_off)
            qn = torch.maximum(torch.minimum(bp[:, None], mx), mn)
            into = ((bp[:, None] - qn).norm(dim=-1) < BALL_R - 0.004).any(-1) | (bp[:, 2] < BALL_R - 0.003)
            ok = ok & ~(self.held & into)
        return ok

    # ------------------------------------------------------------------ step
    # ------------------------------------------------------------------ LANG: objects and what it hears
    def _new_attrs(self, idx, k):
        """A colour and shape for object slot k (0/1) in envs idx: never a held-out combination in training,
        never the same description as the other object; in 'combo' test worlds one object is always a held-out one."""
        n, dev = len(idx), self.dev
        oc, osh = self.ocol[idx, 1 - k], self.oshp[idx, 1 - k]
        cols = torch.tensor(LANG_COLS, device=dev)
        shs = torch.tensor(LANG_SHAPES, device=dev)
        pick = lambda opts: opts[(self._rand(n) * len(opts)).long().clamp(max=len(opts) - 1)]
        c, sh = pick(cols), pick(shs)
        for _ in range(24):
            bad = (c == oc) & (sh == osh)
            if self.split == 2:
                other_held = (oc >= 0) & self.held_mask[oc.clamp(min=0), osh]
                bad = bad | (other_held & self.held_mask[c, sh]) | (~other_held & ~self.held_mask[c, sh])
            else:
                bad = bad | self.held_mask[c, sh]
            if not bad.any():
                break
            c = torch.where(bad, pick(cols), c)
            sh = torch.where(bad, pick(shs), sh)
        self.ocol[idx, k] = c
        self.oshp[idx, k] = sh

    def _match(self, k):
        return (self.ocol[:, k] == self.tcol) & (self.oshp[:, k] == self.tshp)

    def _pick_instr(self, idx):
        """Ask for one of the two objects on the table (in 'combo' worlds: the held-out one) with a phrase from the split."""
        n, dev = len(idx), self.dev
        k = (self._rand(n) < 0.5).long()
        if self.split == 2:
            h0 = self.held_mask[self.ocol[idx, 0].clamp(min=0), self.oshp[idx, 0]]
            h1 = self.held_mask[self.ocol[idx, 1].clamp(min=0), self.oshp[idx, 1]]
            k = torch.where(h1 & ~h0, torch.ones_like(k), torch.where(h0 & ~h1, torch.zeros_like(k), k))
        c = self.ocol[idx].gather(1, k[:, None]).squeeze(1).clamp(min=0)
        sh = self.oshp[idx].gather(1, k[:, None]).squeeze(1)
        nph = self.ph_n[self.split, c, sh]
        if (nph == 0).any():        # no phrase of this split for that object (e.g. a held-out combo asked in a 'words' world)
            nph = torch.where(nph == 0, self.ph_n[0, c, sh], nph)
        j = (self._rand(n) * nph.float()).long().clamp(max=(nph - 1).clamp(min=0))
        sp = torch.where(self.ph_n[self.split, c, sh] > 0, torch.full_like(c, self.split), torch.zeros_like(c))
        ph = self.ph_idx[sp, c, sh, j]
        self.tcol[idx], self.tshp[idx], self.phrase[idx] = c, sh, ph
        self.any_ok[idx] = (self._rand(n) < LANG_ANY_P) if self.mode.name == "train" else False
        self.instr[idx] = self.lang_vec[ph]
        if LANG_LIE and self.mode.name != "train":
            c2 = self.ocol[idx].gather(1, (1 - k)[:, None]).squeeze(1).clamp(min=0)
            s2 = self.oshp[idx].gather(1, (1 - k)[:, None]).squeeze(1)
            n2 = self.ph_n[0, c2, s2].clamp(min=1)
            j2 = (self._rand(n) * n2.float()).long().clamp(max=n2 - 1)
            self.instr[idx] = self.lang_vec[self.ph_idx[0, c2, s2, j2]]

    def target_pos(self):
        """Where the asked-for object is (for the scripted examples and the viewer)."""
        return torch.where(self._match(0)[:, None], self.ball, self.ball2)

    def _swap(self, sw):
        """Swap the two balls' slots where sw (nothing held there)."""
        s3 = sw[:, None]
        if LANG:
            self.ocol = torch.where(sw[:, None], self.ocol.flip(1), self.ocol)
            self.oshp = torch.where(sw[:, None], self.oshp.flip(1), self.oshp)
        self.ball, self.ball2 = torch.where(s3, self.ball2, self.ball), torch.where(s3, self.ball, self.ball2)
        self.bv, self.bv2 = torch.where(s3, self.bv2, self.bv), torch.where(s3, self.bv, self.bv2)
        self.score_t, self.score2_t = torch.where(sw, self.score2_t, self.score_t), torch.where(sw, self.score_t, self.score2_t)

    def step(self, a):
        B, dev = self.B, self.dev
        a = a.clamp(-1, 1)
        alive = ~self.dead
        if N_BALLS > 1:
            # the graspable slot is the ball nearest the claw (a ball waiting in the basket counts as far away)
            gr = fk(self.q)["grip"]
            d1 = (self.ball - gr).norm(dim=-1) + 9.0 * (self.score_t > 0) + 9.0 * (self.lost_t > 0)
            d2 = (self.ball2 - gr).norm(dim=-1) + 9.0 * (self.score2_t > 0)
            self._swap(~self.held & (d2 < d1))
        # a real muscle can't flip every 0.1 s: activation follows the command with a lag (body, not shaping)
        self.m = self.m + MUSCLE_K * (a - self.m)
        a = self.m
        # muscles: the 4 joints are speeds (relaxed = the arm holds its pose); the claw is a spring that
        # stays open when relaxed (a <= 0) and closes as the muscle pulls (a = 1: fully shut, a firm squeeze)
        target = (self.q + a * self.rate).clamp(self.lo, self.hi)
        if CLAW_SPEED:
            target[:, 4] = (self.q[:, 4] - a[:, 4] * self.rate[4]).clamp(self.lo[4], self.hi[4])
        else:
            target[:, 4] = G_MAX * (1 - a[:, 4].clamp(min=0))
        # CLAW_SPEED: the claw is a speed muscle like the joints (a > 0 closes, a < 0 opens, relaxed keeps its grip)
        dq = (target - self.q).clamp(-self.rate, self.rate) * alive[:, None]
        # the ball blocks the claw from closing while it is between the plates
        q_new = self.q + dq
        q_new = q_new.clamp(self.lo, self.hi)
        q_new[:, 4] = torch.where(self.held, q_new[:, 4].clamp(min=2 * BALL_R - 0.004), q_new[:, 4])
        # solid table and basket: try the full move, then half, then none (per env)
        q_half = (self.q + q_new) / 2
        ok_full, ok_half = self._ok(q_new), self._ok(q_half)
        blocked = ~ok_full
        q_go = torch.where(ok_full[:, None], q_new, torch.where(ok_half[:, None], q_half, self.q))
        # the claw opening is never blocked by the table (it opens sideways)
        q_go[:, 4] = q_new[:, 4]
        # a blow hurts: the arm was really moving fast (last step) and now hits something; steady pushing doesn't
        speed_hit = (self.qv[:, :4].abs() / self.rate[:4]).max(-1).values
        pain = blocked & ~ok_half & (speed_hit > 0.7)
        q0, q1 = self.q, q_go
        self.qv = q_go - self.q
        self.q = q_go
        effort = (dq[:, :4].abs() / self.rate[:4]).mean(-1)

        # ---- physics substeps
        h = DT / SUB
        touch = torch.zeros(B, 4, device=dev)
        on_ball = torch.zeros(B, 2, dtype=torch.bool, device=dev)     # the BALL on each plate's inner face (grasping)
        P_prev = fk(q0)
        mn, mx = self._walls(self.basket)
        for k in range(1, SUB + 1):
            P = fk(q0 + (q1 - q0) * (k / SUB))
            vpl = (P["pl"] - P_prev["pl"]) / h
            vpr = (P["pr"] - P_prev["pr"]) / h
            for slot in ((1, 2) if N_BALLS > 1 else (1,)):
                if slot == 1:
                    p, v = self.ball, self.bv
                    held = self.held
                else:
                    p, v = self.ball2, self.bv2
                    held = torch.zeros_like(self.held)
                # held: the ball rides in the claw
                gp = held_pos(P, self.hold_off)
                v_h = (gp - p) / h
                p_h = gp
                # free: gravity and motion
                v = v - torch.tensor([0, 0, GRAV * h], device=dev)
                p = p + v * h
                # table
                on_tab = ((p[:, :2] > 0) & (p[:, :2] < L)).all(-1)
                low = (p[:, 2] < BALL_R) & on_tab & (p[:, 2] > -0.05)
                vz = torch.where(low & (v[:, 2] < 0), -REST * v[:, 2], v[:, 2])
                vz = torch.where(low & (vz.abs() < 0.15), torch.zeros_like(vz), vz)
                p = torch.cat([p[:, :2], torch.where(low, torch.full_like(p[:, 2], BALL_R), p[:, 2:3].squeeze(-1))[:, None]], -1)
                roll = torch.where(low, 1 - ROLL * h, torch.ones_like(vz))
                v = torch.cat([v[:, :2] * roll[:, None], vz[:, None]], -1)
                # rim
                for ax in (0, 1):
                    # the rim stops a ball rolling on the table; one carried higher than the rim passes over it
                    # (and falls off the table: lost, a new one appears)
                    rim = p[:, 2] < WALL_H + BALL_R
                    lo_ = rim & (p[:, ax] < BALL_R) & (p[:, ax] > -0.05)
                    hi_ = rim & (p[:, ax] > L - BALL_R) & (p[:, ax] < L + 0.05)
                    pa = torch.where(lo_ | hi_, p[:, ax].clamp(BALL_R, L - BALL_R), p[:, ax])
                    va = torch.where((lo_ & (v[:, ax] < 0)) | (hi_ & (v[:, ax] > 0)), -0.5 * v[:, ax], v[:, ax])
                    p = torch.cat([p[:, :ax], pa[:, None], p[:, ax + 1:]], -1)
                    v = torch.cat([v[:, :ax], va[:, None], v[:, ax + 1:]], -1)
                p, v = _boxes(p, v, mn, mx)
                # the plates push the ball (kinematic)
                ax = (P["hand"], P["side"], P["up"])
                for side, (c, vp) in enumerate(((P["pl"], vpl), (P["pr"], vpr))):
                    dist, n, loc = obb_contact(p, c, ax, (LF / 2, PT / 2, PW / 2))
                    hit = dist < BALL_R
                    p = torch.where(hit[:, None], p + n * (BALL_R - dist)[:, None], p)
                    vr = v - vp
                    vn = (vr * n).sum(-1)
                    v = torch.where((hit & (vn < 0))[:, None], v - (1 + REST) * vn[:, None] * n, v)
                    near = (dist < BALL_R + 0.004).float() * ((BALL_R + 0.004 - dist) / 0.008).clamp(0.3, 1)
                    inner = loc[:, 1] > 0 if side == 0 else loc[:, 1] < 0     # left plate's inner face looks to +side
                    touch[:, 2 * side] = torch.maximum(touch[:, 2 * side], near * inner.float())
                    if slot == 1:
                        on_ball[:, side] |= (near > 0) & inner
                    touch[:, 2 * side + 1] = torch.maximum(touch[:, 2 * side + 1], near * (~inner).float())
                # the arm's links push it too (no passing through the forearm)
                lp = link_points(P)                                              # B,K,3
                d = p[:, None] - lp
                dist = d.norm(dim=-1).clamp(min=1e-6)
                hit = dist < BALL_R + LINK_R
                n = d / dist[..., None]
                push = (n * (BALL_R + LINK_R - dist).clamp(min=0)[..., None] * hit[..., None]).sum(1)
                p = p + push
                nn_ = push / push.norm(dim=-1, keepdim=True).clamp(min=1e-9)
                vn = (v * nn_).sum(-1)
                v = torch.where((hit.any(-1) & (vn < 0))[:, None], v - vn[:, None] * nn_, v)
                # the arm can't shove it into the table, the basket or the post
                p, v = _boxes(p, v, mn, mx)
                on_tab = ((p[:, :2] > 0) & (p[:, :2] < L)).all(-1)
                p = torch.cat([p[:, :2], torch.where(on_tab[:, None], p[:, 2:3].clamp(min=BALL_R), p[:, 2:3])], -1)
                p = torch.where(held[:, None], p_h, p)
                v = torch.where(held[:, None], v_h, v)
                if slot == 1:
                    self.ball, self.bv = p, v
                else:
                    self.ball2, self.bv2 = p, v
            if N_BALLS > 1:
                # the two balls bump (equal masses, the held one is fixed in the claw)
                dd = self.ball2 - self.ball
                dist = dd.norm(dim=-1).clamp(min=1e-6)
                hit = dist < 2 * BALL_R
                nb = dd / dist[:, None]
                pen = (2 * BALL_R - dist).clamp(min=0)[:, None]
                fr = torch.where(self.held, torch.ones_like(dist), torch.full_like(dist, 0.5))[:, None]
                self.ball2 = torch.where(hit[:, None], self.ball2 + nb * pen * fr, self.ball2)
                self.ball = torch.where((hit & ~self.held)[:, None], self.ball - nb * pen * 0.5, self.ball)
                vrel = ((self.bv2 - self.bv) * nb).sum(-1)
                bump = hit & (vrel < 0)
                self.bv2 = torch.where(bump[:, None], self.bv2 - nb * vrel[:, None] * fr, self.bv2)
                self.bv = torch.where((bump & ~self.held)[:, None], self.bv + nb * vrel[:, None] * 0.5, self.bv)
                self.ball2, self.bv2 = _boxes(self.ball2, self.bv2, mn, mx)
            P_prev = P
        # plates on the table or basket rim: felt on both faces
        tp = self._arm_points(P)[:, 4:]                                     # plate corners, 4 per plate
        on = (tp[..., 2] < 0.006) | blocked[:, None]
        # (felt on the OUTER face only: the inner faces feel only the ball, so "something between my plates"
        #  is never confused with the table; before, table and ball both read ~0.6 on all four faces)
        touch[:, 1:2] = torch.maximum(touch[:, 1:2], on[:, :4].any(-1, keepdim=True).float() * 0.6)
        touch[:, 3:4] = torch.maximum(touch[:, 3:4], on[:, 4:].any(-1, keepdim=True).float() * 0.6)
        # grasp: both inner faces on the ball and the claw nearly closed on it
        g = self.q[:, 4]
        both = on_ball[:, 0] & on_ball[:, 1]          # the ball itself between both inner faces (not the table)
        grab = ~self.held & both & (g < 2 * BALL_R + 0.012) & alive
        self.held = self.held | grab
        # caught where it is: remember the ball in the claw's frame (centred between the plates)
        Pg = fk(self.q)
        mid = (Pg["pl"] + Pg["pr"]) / 2
        dlt = self.ball - mid
        off = torch.stack([(dlt * Pg["hand"]).sum(-1).clamp(-LF / 2, LF / 2), torch.zeros_like(dlt[:, 0]),
                           (dlt * Pg["up"]).sum(-1).clamp(-PW / 2, PW / 2)], -1)
        self.hold_off = torch.where(grab[:, None], off, self.hold_off)
        # how hard it squeezes: how far past the ball the claw is told to close
        squeeze = ((2 * BALL_R + 0.004 - target[:, 4]) / 0.03).clamp(0, 0.5)
        # it lets go when the claw opens; a weak squeeze on a fast swing slips
        swing = self.bv.norm(dim=-1)
        slip = self.held & ~grab & (squeeze < 0.12) & (swing > 1.2)
        drop = self.held & ((g > 2 * BALL_R + 0.015) | slip)
        self.held = self.held & ~drop
        # a ball let go a few mm low (the held-ball check allows 3 mm) sits on the table, not in it
        on_tab = ((self.ball[:, :2] > 0) & (self.ball[:, :2] < L)).all(-1) & ~self.held & (self.ball[:, 2] > -0.05)
        self.ball = torch.cat([self.ball[:, :2], torch.where(on_tab[:, None], self.ball[:, 2:3].clamp(min=BALL_R), self.ball[:, 2:3])], -1)
        self.q[:, 4] = torch.where(self.held, g.clamp(min=2 * BALL_R - 0.004), g)
        touch[:, 0] = torch.where(self.held, 0.5 + squeeze, touch[:, 0])
        touch[:, 2] = torch.where(self.held, 0.5 + squeeze, touch[:, 2])
        self.touch = touch

        # ---- the basket feeds it
        bl = self.ball
        inb = ((bl[:, :2] - self.basket).abs() < B_IN).all(-1) & (bl[:, 2] < max(B_H, BALL_R + 0.015)) & ~self.held
        scored = inb & (self.score_t == 0) & alive
        if LANG:
            was_t1, was_t2 = self._match(0), self._match(1)
            ok1, ok2 = was_t1 | self.any_ok, was_t2 | self.any_ok
            fed = scored & ok1                        # only what it was asked for feeds it; the other just goes away
            self.n_wrong = self.n_wrong + (scored & ~ok1).float()
        else:
            fed = scored
        self.energy = torch.where(fed, (self.energy + BALL_E).clamp(max=1.0), self.energy)
        wait = torch.full_like(self.score_t, 12)
        if REFILL is not None:
            wait = REFILL[0] + 1 + (self._rand(B) * (REFILL[1] - REFILL[0] + 1)).long().clamp(max=REFILL[1] - REFILL[0])
        self.score_t = torch.where(scored, wait, self.score_t)
        due = (self.score_t == 1)
        self.score_t = (self.score_t - 1).clamp(min=0)
        due2 = torch.zeros_like(due)
        if N_BALLS > 1:
            # the second (loose) ball can land in the basket too: it feeds the same
            b2 = self.ball2
            inb2 = ((b2[:, :2] - self.basket).abs() < B_IN).all(-1) & (b2[:, 2] < max(B_H, BALL_R + 0.015))
            sc2 = inb2 & (self.score2_t == 0) & alive
            fed2 = sc2 & ok2 if LANG else sc2
            if LANG:
                self.n_wrong = self.n_wrong + (sc2 & ~ok2).float()
            self.energy = torch.where(fed2, (self.energy + BALL_E).clamp(max=1.0), self.energy)
            fed = fed | fed2
            self.score2_t = torch.where(sc2, wait, self.score2_t)
            due2 = (self.score2_t == 1)
            self.score2_t = (self.score2_t - 1).clamp(min=0)
            lost2 = (b2[:, 2] < -0.1) & (self.score2_t == 0)
            if R_DEAD > 0:
                r2 = (b2[:, :2] - torch.tensor(BASE, device=dev)).norm(dim=-1)
                lost2 = lost2 | ((r2 < R_DEAD) & (self.bv2.norm(dim=-1) < 0.05) & (b2[:, 2] < BALL_R + 0.01) & (self.score2_t == 0))
            due2 = due2 | lost2
        # a ball dropped off the table is lost: a new one appears; also a new ball after scoring
        lost = ~self.held & (self.ball[:, 2] < -0.1) & (self.score_t == 0)
        if R_DEAD > 0:
            # the arm can't bend down to a ball beside its own foot (grip reach ~20 cm, hand straight down);
            # a ball that comes to rest there is out of play, like one that fell off the table
            r_b = (self.ball[:, :2] - torch.tensor(BASE, device=dev)).norm(dim=-1)
            lost = lost | (~self.held & (r_b < R_DEAD) & (self.bv.norm(dim=-1) < 0.05) & (self.ball[:, 2] < BALL_R + 0.01) & (self.score_t == 0))
        if LOST_WAIT > 0:
            # a lost ball is really gone for a while: it waits under the table, out of sight, then a new one comes
            waiting = self.lost_t > 0
            back = self.lost_t == 1
            fresh = lost & ~waiting
            self.lost_t = torch.where(fresh, torch.full_like(self.lost_t, LOST_WAIT), (self.lost_t - 1).clamp(min=0))
            hide = fresh | (waiting & ~back)
            self.ball = torch.where(hide[:, None], torch.tensor([0.5, 0.5, -1.0], device=dev).expand_as(self.ball), self.ball)
            self.bv = torch.where(hide[:, None], torch.zeros_like(self.bv), self.bv)
            lost = back
        if BASKET_MOVE:
            di = (due | due2).nonzero().squeeze(-1)
            if len(di):
                far = self.mode.far
                old_b = self.basket[di].clone()
                keep = torch.ones(len(di), dtype=torch.bool, device=dev)
                for _ in range(6):        # a spot where the basket walls don't land on the arm
                    if not keep.any():
                        break
                    ki = di[keep]
                    self.basket[ki] = self._reach_xy(len(ki), 0.50 if far else 0.32, 0.82 if far else 0.70, 1.3)
                    ok = self._ok(self.q[ki], ki)
                    for bb, dd_ in ((self.ball, due), (self.ball2, due2)):   # never drop the basket onto a ball that stays
                        if bb is self.ball2 and N_BALLS < 2:
                            continue
                        stay = ~dd_[ki]
                        ok = ok & ~(stay & ((bb[ki, :2] - self.basket[ki]).abs() < B_IN + B_WALL + BALL_R + 0.02).all(-1))
                    keep[keep.clone()] = ~ok
                if keep.any():
                    self.basket[di[keep]] = old_b[keep]
        idx = (due | lost).nonzero().squeeze(-1)
        if len(idx):
            self._new_ball(idx)
        if N_BALLS > 1:
            i2 = due2.nonzero().squeeze(-1)
            if len(i2):
                self._new_ball(i2, slot=2)
        if LANG:
            # the asked-for object was used up (scored, or lost): a new request, once its replacement is on the table
            ask = ((due | lost) & ok1) | (due2 & ok2)
            ia = ask.nonzero().squeeze(-1)
            if len(ia):
                self._pick_instr(ia)

        # ---- body
        self.energy = self.energy - (DRAIN + EFFORT * effort + CLAW_EFFORT * self.m[:, 4].abs()) * alive
        self.health = (self.health - 0.03 * pain.float() + 0.003).clamp(max=1.0)
        self.t += 1
        starve, hurt = self.energy <= 0, self.health <= 0
        newly = alive & (starve | hurt)
        self.cause = torch.where(newly, torch.where(starve, 1, 2), self.cause)
        self.dead = self.dead | newly
        trunc = alive & ~newly & (self.t >= MAX_STEPS)
        ate = torch.where(fed, torch.zeros_like(self.t), torch.full_like(self.t, -1))
        self._sense()
        return self.dead.clone(), trunc, self.cause.clone(), ate

    def _sense(self):
        qn = ((self.q - self.lo) / (self.hi - self.lo) * 2 - 1).clamp(-1, 1)
        self.senses = torch.cat([self.energy.clamp(0, 1)[:, None], self.health.clamp(0, 1)[:, None],
                                 self.touch, qn] + ([self.instr] if LANG else []), -1)

    # ------------------------------------------------------------------ the eyes
    def scene(self):
        B, dev = self.B, self.dev
        mn, mx = self._walls(self.basket, post=False)
        post_mn = torch.tensor([BASE[0] - 0.03, BASE[1] - 0.03, 0.0], device=dev).expand(B, 1, 3)
        post_mx = torch.tensor([BASE[0] + 0.03, BASE[1] + 0.03, SH_Z - 0.02], device=dev).expand(B, 1, 3)
        amin = torch.cat([mn, post_mn], 1)
        amax = torch.cat([mx, post_mx], 1)
        acol = torch.cat([self.basket_col[:, None].expand(B, 4, 3), (self.arm_col * 0.6)[:, None]], 1)
        glow = torch.zeros(B, 5, device=dev)
        P = fk(self.q)
        beads, rad, col = [], [], []

        def chain(a, b, k, r, c):
            for i in range(k):
                beads.append(a + (b - a) * ((i + 0.5) / k)); rad.append(r); col.append(c)
        joint = self.arm_col * 0.75
        for pnt in (P["sh"], P["el"], P["wr"]):
            beads.append(pnt); rad.append(0.026); col.append(joint)
        chain(P["sh"], P["el"], 14, 0.022, self.arm_col)          # beads closer than their size: a solid limb, not dots
        chain(P["el"], P["wr"], 14, 0.019, self.arm_col)
        chain(P["wr"], P["root"], 2, 0.018, self.arm_col)
        plate_col = torch.tensor([0.12, 0.12, 0.16], device=dev).expand(B, 3)
        chain(P["pl"] - P["hand"] * (LF / 2), P["pr"] - P["hand"] * (LF / 2), 5, PT * 1.4, plate_col)   # the palm: plates hang from it (one claw, not two floating prongs)
        for c in (P["pl"], P["pr"]):
            a_, b_ = c - P["hand"] * (LF / 2), c + P["hand"] * (LF / 2)
            chain(a_, b_, 5, PT * 1.2, plate_col)
        if LANG:
            # coloured objects; a cube is drawn as a box (its sphere bead goes under the table)
            pal = torch.tensor(OBJ_COLS, device=dev)
            hs = BALL_R * 0.85
            omn, omx, ocl = [], [], []
            for k, (bp) in enumerate((self.ball, self.ball2)):
                ck = pal[self.ocol[:, k].clamp(min=0)] * (self.ball_col / torch.tensor([1.0, 0.25, 0.12], device=dev)).clamp(0.85, 1.15)
                cube = self.oshp[:, k] == 1
                hide = torch.tensor([0.5, 0.5, -5.0], device=dev)
                beads.append(torch.where(cube[:, None], hide, bp)); rad.append(BALL_R); col.append(ck)
                ctr = torch.where(cube[:, None], bp, hide)
                omn.append(ctr - hs); omx.append(ctr + hs); ocl.append(ck)
            amin = torch.cat([amin, torch.stack(omn, 1)], 1)
            amax = torch.cat([amax, torch.stack(omx, 1)], 1)
            acol = torch.cat([acol, torch.stack(ocl, 1)], 1)
            glow = torch.zeros(B, amin.shape[1], device=dev)
        else:
            beads.append(self.ball); rad.append(BALL_R); col.append(self.ball_col)
            if N_BALLS > 1:
                beads.append(self.ball2); rad.append(BALL_R); col.append(self.ball_col)
        xyz = torch.stack(beads, 1)
        sph_r = torch.tensor(rad, device=dev).expand(B, len(rad))
        return dict(pos=self.pos, head=self.head, pitch=self.pitch, amin=amin, amax=amax, acol=acol, glow=glow,
                    sph=xyz, sph_z=xyz[..., 2], sph_r=sph_r, sph_col=torch.stack(col, 1),
                    floor_col=self.floor_col, wall_col=self.wall_col,
                    lava=torch.full((B, 1, 4), -10.0, device=dev))
