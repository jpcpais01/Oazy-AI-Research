"""Train the creature: live in many worlds at once, learn a world model from what it lived,
learn habits inside imagination.

    python3 -m survive.train --minutes 300 --res 64 --out /workspace/oazy_runs/survive/clean

Every step all B creatures act once (1 frame each); then one learning update on a batch of
remembered clips (carried memory: each clip starts from the memory the creature really had).
Saves the mind every --save-every minutes, logs to log.jsonl, and runs quick tests.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
import sys

import torch
import torch.nn.functional as F

from .model import CUR_SEN, FEAT, H_DIM, goal_of, set_drive, Z_DIM, Mind, eff_rank, gdist, gsample, kl_cat, maxcos, vicreg, wellbeing
from .render import render, set_eyes
from . import world as _world
from .world import ACT, DEATH_CAUSES, NF, SENSES, World


class Replay:
    """What the creatures lived, kept on the GPU: eyes as uint8, plus senses, muscles, memory.

    Emotion (optional): every moment carries how much it mattered to the body (the size of the
    change in wellbeing, and death) and how surprising it was (the world model's KL the last
    time it was studied; new moments start as "very surprising"). Clips are then drawn around
    moments in proportion to surprise x importance, half the time; the other half uniformly.
    Nothing about rewards or goals changes: only what the mind goes back to study.
    """

    def __init__(self, cap, B, res, dev, emotion=0.0):
        self.cap, self.B, self.n, self.ptr = cap, B, 0, 0
        self.img = torch.zeros(cap, B, 6, res, res, dtype=torch.uint8, device=dev)
        self.sen = torch.zeros(cap, B, SENSES, dtype=torch.float16, device=dev)
        self.act = torch.zeros(cap, B, ACT, dtype=torch.float16, device=dev)      # muscles that led here
        self.first = torch.zeros(cap, B, dtype=torch.bool, device=dev)
        self.cont = torch.zeros(cap, B, dtype=torch.bool, device=dev)
        self.h = torch.zeros(cap, B, H_DIM, dtype=torch.float16, device=dev)     # memory it had
        self.emotion = emotion
        self.imp = torch.zeros(cap, B, device=dev)                                # how much it mattered
        self.surp = torch.zeros(cap, B, device=dev)                               # how surprising it was
        self.surp_max = torch.ones((), device=dev)
        self.prev_wb = None
        self.dev = dev

    def add(self, img, sen, act, first, cont, h):
        i = self.ptr
        self.img[i], self.sen[i], self.act[i] = img, sen, act
        self.first[i], self.cont[i], self.h[i] = first, cont, h
        wb = wellbeing(sen.float())
        if self.prev_wb is None:
            self.prev_wb = wb
        self.imp[i] = (wb - self.prev_wb).abs() * (~first) + (~cont).float() * 0.1
        self.prev_wb = wb
        self.surp[i] = self.surp_max
        self.ptr = (self.ptr + 1) % self.cap
        self.n = min(self.n + 1, self.cap)

    def sample(self, bs, T):
        base = (self.ptr - self.n) % self.cap
        s = torch.randint(0, self.n - T + 1, (bs,), device=self.dev)
        e = torch.randint(0, self.B, (bs,), device=self.dev)
        if self.emotion > 0:
            k = int(bs * self.emotion)
            logical = (torch.arange(self.cap, device=self.dev) - base) % self.cap         # cap
            filled = (logical < self.n).float()[:, None]
            cnt = self.n * self.B
            imp = self.imp / ((self.imp * filled).sum() / cnt + 1e-6)
            surp = self.surp / ((self.surp * filled).sum() / cnt + 1e-6)
            prio = ((0.5 + surp) * (0.5 + imp) * filled).flatten()
            anchor = torch.multinomial(prio, k, replacement=True)
            at, ae = anchor // self.B, anchor % self.B
            start = (logical[at] - torch.randint(0, T, (k,), device=self.dev)).clamp(0, self.n - T)
            s = torch.cat([start, s[k:]])
            e = torch.cat([ae, e[k:]])
        t = (base + s[:, None] + torch.arange(T, device=self.dev)[None]) % self.cap      # bs,T
        ee = e[:, None].expand(bs, T)
        self.last_idx = (t, ee)
        sen_ = self.sen[t, ee].float()
        self.score_clips = (((sen_[:, 1:, 0] - sen_[:, :-1, 0]) > 0.05) & ~self.first[t[:, 1:], ee[:, 1:]]).any(1).float().mean()   # share of clips with an energy jump within a life (a ball scored)
        return dict(img=self.img[t, ee], sen=sen_, act=self.act[t, ee].float(),
                    first=self.first[t, ee], cont=self.cont[t, ee].float(), h0=self.h[t[:, 0], e].float())

    def sample_jump(self, bs, k, gamma):
        """Real (h_t, h_t+k, discounted wellbeing on the way, alive at t+k) pairs, for the jump heads.
        A life cut by the time limit inside the window is left out (it did not die, it was stopped)."""
        if self.n < k + 2:
            return None
        base = (self.ptr - self.n) % self.cap
        s = torch.randint(0, self.n - k - 1, (bs,), device=self.dev)
        e = torch.randint(0, self.B, (bs,), device=self.dev)
        t = (base + s[:, None] + torch.arange(k + 1, device=self.dev)[None]) % self.cap   # bs, k+1
        ee = e[:, None].expand(bs, k + 1)
        wb = wellbeing(self.sen[t[:, 1:], ee[:, 1:]].float())                               # arrival rewards
        c = self.cont[t[:, 1:], ee[:, 1:]].float()
        alive = torch.cumprod(c, 1)
        before = torch.cat([torch.ones_like(alive[:, :1]), alive[:, :-1]], 1)            # alive before step j
        disc = gamma ** torch.arange(k, device=self.dev, dtype=torch.float32)
        R = (wb * before * disc).sum(1) / k
        cut = (self.first[t[:, 1:], ee[:, 1:]].float() * before).sum(1) > 0               # new life while alive = time cap
        return dict(h0=self.h[t[:, 0], e].float(), h1=self.h[t[:, -1], e].float(), R=R, C=alive[:, -1],
                    ok=(~cut).float())

    def feel(self, kl):
        """After studying a batch: remember how surprising each of its moments was."""
        t, ee = self.last_idx
        self.surp[t, ee] = kl.detach().float()
        self.surp_max = torch.maximum(self.surp_max * 0.999, kl.detach().float().max())


class LongMemory:
    """Clips kept from the creature's WHOLE life, not just the last minute (reservoir sampling:
    every clip ever offered has the same chance to be here). Without it the replay holds only
    the last ~600 updates of experience, so when the creature stops finding food for a while
    the world model forgets what food was worth, foraging fades further: a slow unlearning loop.
    """

    def __init__(self, C, T, res, dev, cpu=False):
        """cpu=True: the clips live in (pinned) CPU RAM, so it can be ~10x bigger than on the GPU; batches are
        gathered by a helper thread one update ahead and copied over asynchronously."""
        self.C, self.T, self.n, self.seen, self.dev = C, T, 0, 0, dev
        self.fresh = False
        self.cpu = bool(cpu)
        sd = torch.device("cpu") if self.cpu else dev
        self.sdev = sd
        self.d = dict(img=torch.zeros(C, T, 6, res, res, dtype=torch.uint8, device=sd),
                      sen=torch.zeros(C, T, SENSES, dtype=torch.float16, device=sd),
                      act=torch.zeros(C, T, ACT, dtype=torch.float16, device=sd),
                      first=torch.zeros(C, T, dtype=torch.bool, device=sd),
                      cont=torch.zeros(C, T, dtype=torch.float16, device=sd),
                      h0=torch.zeros(C, H_DIM, dtype=torch.float16, device=sd))
        self._next = None
        self._thr = None

    def offer(self, b):
        if self.cpu:
            self._join()
            b = {k: v.to("cpu") for k, v in b.items()}
        k = b["img"].shape[0]
        if self.n < self.C:                                   # filling up
            m = min(k, self.C - self.n)
            slots = torch.arange(self.n, self.n + m, device=self.sdev)
            src = torch.arange(m, device=self.sdev)
            self.n += m
        else:
            r = (torch.rand(k, device=self.sdev) * (self.seen + torch.arange(1, k + 1, device=self.sdev))).long()
            keep = r < self.C
            slots, src = r[keep], keep.nonzero().squeeze(1)
        self.seen += k
        for key, v in self.d.items():
            v[slots] = b[key][src].to(v.dtype)

    def _gather(self, bs):
        i = torch.randint(0, self.n, (bs,), device=self.sdev)
        if not self.cpu:
            return {k: v[i] for k, v in self.d.items()}
        pin = torch.cuda.is_available() and self.dev.type == "cuda"
        return {k: (v[i].pin_memory() if pin else v[i]) for k, v in self.d.items()}

    def _join(self):
        if self._thr is not None:
            self._thr.join()
            self._thr = None

    def sample(self, bs):
        if self.cpu:
            import threading
            self._join()
            raw = self._next if (self._next is not None and self._next["img"].shape[0] == bs) else self._gather(bs)
            out = {k: v.to(self.dev, non_blocking=True) for k, v in raw.items()}
            def work():
                self._next = self._gather(bs)
            self._next = None
            self._thr = threading.Thread(target=work, daemon=True)
            self._thr.start()
        else:
            out = self._gather(bs)
        out = {k: (v if k in ("img", "first") else v.float()) for k, v in out.items()}
        if self.fresh:
            # the stored memory is from a mind that may be hours old: start the clip from an empty
            # memory instead (as at birth), not from a state today's mind never makes
            out["h0"] = torch.zeros_like(out["h0"])
            out["first"] = out["first"].clone()
            out["first"][:, 0] = True
        return out


def lambda_returns(r, c, v, gamma, lam):
    """r, c: (T, N) reward/continue for steps 1..T; v: (T+1, N) values for 0..T."""
    T = r.shape[0]
    out = [None] * T
    last = v[-1]
    for t in reversed(range(T)):
        last = r[t] + gamma * c[t] * ((1 - lam) * v[t + 1] + lam * last)
        out[t] = last
    return torch.stack(out)


_MUS = ["e_push", "e_turn", "e_jump", "e_grip", "e_gaze", "e_aim", "e_reach"] if ACT == 7 else \
    (["e_yaw", "e_shoulder", "e_elbow", "e_wrist", "e_claw"] if ACT == 5 else [f"e_m{i}" for i in range(ACT)])
METRICS = ["sen", "cont", "kl", "var", "cov", "estd", "eat", "mat", "me", "actor", "critic", "wb", "ret", "ent", "rgoal", "went", "goal", "entw", "gn",
           *_MUS, "jv", "cur", "jr2", "dis_l"]


class Learner:
    """One learning update = world model + mind's eye + actor/critic in imagination.

    Speed: the three parts are pure functions of tensors, compiled with torch.compile (the
    32-step and 15-step loops unroll into a few hundred fused kernels instead of thousands of
    tiny launches); optimizers are fused; nothing waits on the GPU (metrics stay on the GPU and
    are read every 100 updates).
    """

    def __init__(self, mind: Mind, args):
        self.m, self.a = mind, args
        dev = next(mind.parameters()).device
        fused = dict(fused=True) if dev.type == "cuda" else {}
        wm = [p for n, p in mind.named_parameters()
              if not n.startswith(("actor", "critic", "slow_critic", "minds_eye", "goal_", "will", "jump", "disag"))]
        self.wm_params = wm
        self.opt_wm = torch.optim.Adam(wm, lr=args.lr_wm, eps=1e-8, **fused)
        self.opt_actor = torch.optim.Adam(mind.actor.parameters(), lr=args.lr_ac, eps=1e-5, **fused)
        self.opt_critic = torch.optim.Adam(mind.critic.parameters(), lr=args.lr_ac, eps=1e-5, **fused)
        self.opt_me = torch.optim.Adam(mind.minds_eye.parameters(), lr=3e-4, **fused)
        self.dis_params = list(mind.disag.parameters()) if hasattr(mind, "disag") else []
        if self.dis_params:
            self.opt_dis = torch.optim.Adam(self.dis_params, lr=3e-4, **fused)
        self.jump_params = list(mind.jump.parameters())
        if self.jump_params:
            self.opt_jump = torch.optim.Adam(self.jump_params, lr=3e-4, **fused)
        if mind.intent:
            self.opt_goal = torch.optim.Adam(list(mind.goal_enc.parameters()) + list(mind.goal_dec.parameters()),
                                             lr=getattr(args, "lr_goal", 3e-4), **fused)
            self.opt_will = torch.optim.Adam(list(mind.will.parameters()) + list(mind.will_critic.parameters()),
                                             lr=getattr(args, "lr_will", 3e-4), eps=1e-5, **fused)
        et = getattr(args, "ent_target", None)
        self.ent_per = bool(getattr(args, "ent_per", 0))
        # one thermostat for the sum of all muscles (v3), or one per muscle (--ent-per 1): with a
        # single sum the cheap muscles (jump, grip, gaze) can stay random and meet the target
        # while push and turn slam to their limits
        self.ent_target = None if et is None or et != et else float(et) * (1 if self.ent_per else ACT)
        shape = (ACT,) if self.ent_per else ()
        self.log_ent = torch.full(shape, math.log(args.ent), device=dev, requires_grad=True)
        self.opt_ent = torch.optim.Adam([self.log_ent], lr=1e-2)
        # how much the world model cares to get each feeling right: the drive is read from
        # energy, health and hunger (3 of 31 numbers, changing by ~0.001 a step), so in the plain sum
        # the loud intensity/ear numbers drown them (--body-w > 1 weights those three up)
        self.sen_w = torch.ones(SENSES, device=dev)
        if SENSES == 11 + int(os.environ.get("LANG_D", "32")) and os.environ.get("LANG_WORLD", "0") == "1":
            self.sen_w[11:] = float(os.environ.get("LANG_SEN_W", "1"))   # the heard sentence: how much the memory must re-say it
            self.sen_w[[0, 1]] = float(getattr(args, "body_w", 1.0))
        else:
            self.sen_w[[0, 1, 30] if SENSES > 30 else [0, 1]] = float(getattr(args, "body_w", 1.0))   # energy, health, hunger
        self.ret_lo = torch.zeros((), device=dev)
        self.ret_hi = torch.zeros((), device=dev)
        self.first_call = True
        self.n_upd = 0
        self.amp = bool(dev.type == "cuda" and args.bf16)
        mode = getattr(args, "compile_mode", "default")
        comp = (lambda f: torch.compile(f, mode=None if mode == "default" else mode)) if getattr(args, "compile", 0) else (lambda f: f)
        self.wm_fn, self.me_fn, self.ac_fn = comp(self._wm), comp(self._me), comp(self._ac)
        self.dis_fn = comp(self._dis)
        self.goal_fn = comp(self._goal)

    def _opts(self):
        o = dict(wm=self.opt_wm, actor=self.opt_actor, critic=self.opt_critic, me=self.opt_me, ent=self.opt_ent)
        for k in ("opt_dis", "opt_jump", "opt_goal", "opt_will"):
            if hasattr(self, k):
                o[k[4:]] = getattr(self, k)
        return o

    def state(self):
        """What a continuation needs besides the mind: optimiser moments, the entropy thermostat and the
        return range. Without these every --init restarted Adam, set the thermostat back to --ent and
        re-measured the return scale: the dip after every world switch."""
        return dict(opt={k: o.state_dict() for k, o in self._opts().items()}, log_ent=self.log_ent.detach().clone(),
                    ret_lo=self.ret_lo.clone(), ret_hi=self.ret_hi.clone(), n_upd=self.n_upd)

    def load_state(self, d):
        done = []
        for k, o in self._opts().items():
            sd = d["opt"].get(k)
            if sd is None:
                continue
            ps = [p for g in o.param_groups for p in g["params"]]
            st = sd["state"]
            ok = len(ps) == sum(len(g["params"]) for g in sd["param_groups"]) and all(
                i not in st or st[i]["exp_avg"].shape == p.shape for i, p in enumerate(ps))
            if ok:                     # a changed shape (new inputs) = that part starts fresh
                o.load_state_dict(sd)
                done.append(k)
        if d["log_ent"].shape == self.log_ent.shape:
            with torch.no_grad():
                self.log_ent.copy_(d["log_ent"].to(self.log_ent.device))
            done.append("thermostat")
        self.ret_lo, self.ret_hi = d["ret_lo"].to(self.ret_lo.device), d["ret_hi"].to(self.ret_hi.device)
        self.first_call = False
        self.n_upd = int(d.get("n_upd", 0))
        return done

    def _autocast(self):
        return torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.amp)

    # ------------------------------------------------ world model
    def _wm(self, img, sen, act, first, cont, h0):
        m, a = self.m, self.a
        bs, T = first.shape
        with self._autocast():
            emb = m.eye(img.flatten(0, 1)).view(bs, T, -1)
            # the posterior's first layer, split: the part that sees eye+senses is done for all
            # moments at once; only the memory part runs inside the loop
            W, bias = m.post[0].weight, m.post[0].bias
            sen_x = m.sense_in(sen.to(emb.dtype)) if getattr(m, "sense_in", None) is not None else sen.to(emb.dtype)
            xin = F.linear(torch.cat([m.eye_in(emb), sen_x], -1), W[:, H_DIM:], bias)
        post_rest = m.post[1:]
        h = h0
        z = torch.zeros(bs, Z_DIM, device=h0.device)
        firstf = first.float()[..., None]
        gs = goal_of(sen)                                           # GOAL_IN: the sentence heard at each moment
        hs, zs, posts = [], [], []
        for t in range(T):
            if t > 0:      # (at t = 0 the stored memory is exactly what the creature had)
                keep = 1 - firstf[:, t]
                with self._autocast():
                    h = m.step_h(h * keep, z * keep, act[:, t] * keep, None if gs is None else gs[:, t])
            with self._autocast():
                q = m.dist(post_rest(F.linear(h.to(xin.dtype), W[:, :H_DIM]) + xin[:, t]))
            z = m.sample(q)
            hs.append(h); zs.append(z); posts.append(q)
        hs, zs, post = torch.stack(hs, 1), torch.stack(zs, 1), torch.stack(posts, 1)
        feat = torch.cat([hs, zs], -1)
        with self._autocast():
            prior = m.imagine_z(hs)
            sen_pred = m.sense_head(feat).float()
            cont_logit = m.cont_head(feat).float().squeeze(-1)
        l_sen = (F.mse_loss(sen_pred, sen, reduction="none") * self.sen_w).sum(-1).mean()
        l_cont = F.binary_cross_entropy_with_logits(cont_logit, cont)
        dyn = kl_cat(post.detach(), prior)
        rep = kl_cat(post, prior.detach())
        # free bits: the prior is always pulled toward the posterior above 1 nat; the posterior is
        # only squeezed toward the prior above rep_free nats. With no picture loss, nothing else
        # asks the moment to keep what the eyes saw, so a 1-nat squeeze slowly pushed vision out
        # of z (KL fell to the floor and foraging faded); rep_free 3 leaves room for it.
        l_kl = 0.5 * dyn.clamp(min=1.0).mean() + 0.1 * rep.clamp(min=a.rep_free).mean()
        e_all = emb.flatten(0, 1)
        rows = getattr(a, "vic_rows", 0)
        if rows and e_all.shape[0] > rows:          # the 4096x4096 covariance on a random subset of moments
            e_all = e_all[torch.randperm(e_all.shape[0], device=e_all.device)[:rows]]
        var, cov, estd = vicreg(e_all)
        loss = l_sen + l_cont + l_kl + a.vic_var * var + a.vic_cov * cov
        rw = getattr(a, "recon", 0.0)
        if rw > 0:
            # the inner state must be able to redraw what the left eye saw (Dreamer-style): small things
            # like a food cube barely move the eye's own summary, so without this they were dropped
            # (linear probe on v4: food direction/distance R^2 <= 0 while energy .97, predator .90).
            # The decoder itself is the mind's eye (trained on its own below); here only the gradient
            # into memory, moment and eye is used. Summed over pixels, every 2nd moment.
            k = max(1, int(getattr(a, "recon_stride", 2)))
            with self._autocast():
                pic = m.minds_eye(feat[:, ::k].flatten(0, 1)).float()
            tgt = img[:, ::k, :3].flatten(0, 1).float() / 255.0
            l_rec = ((pic - tgt).pow(2) * self._focus(tgt)).sum((-1, -2, -3)).mean()
            loss = loss + rw * l_rec
        l_mat_log = torch.zeros((), device=h0.device)
        if getattr(m, "matter", None) is not None:
            # the eye alone guesses what its body will feel within the next second: food eaten
            # (energy rises only by eating) and harm (health falls). Its own feelings are the
            # teacher; nothing is named. Pulls food and danger into the eye's features.
            K = 10
            e0, e1 = sen[:, :-K, 0], sen[:, K:, 0]
            h0_, h1 = sen[:, :-K, 1], sen[:, K:, 1]
            cf = torch.cumsum(first.float(), 1)
            ok = (cf[:, K:] == cf[:, :-K]).float()                       # same life all the way
            tgt = torch.stack([(e1 - e0).clamp(min=0) * 3, (h0_ - h1).clamp(min=0) * 3], -1)
            with self._autocast():
                mx = emb[:, :-K] if gs is None else torch.cat([emb[:, :-K], gs[:, :-K].to(emb.dtype)], -1)
                pm = m.matter(mx).float()
            l_mat = ((pm - tgt) ** 2).sum(-1).mul(ok).sum() / ok.sum().clamp(min=1)
            loss = loss + getattr(a, "matter", 0.1) * l_mat
            l_mat_log = l_mat
        l_eat = torch.zeros((), device=h0.device)
        if getattr(m, "eat", None) is not None:
            K = 15
            cf = torch.cumsum(first.float(), 1)
            ok = (cf[:, K:] == cf[:, :-K]).float()                       # same life all the way
            tgt = (sen[:, K:, 0] - sen[:, :-K, 0]).clamp(min=0) * 3        # energy gained within K steps (eating only)
            with self._autocast():
                pe = m.eat(feat[:, :-K]).float().squeeze(-1)
            l_eat = ((pe - tgt) ** 2 * ok).sum() / ok.sum().clamp(min=1)
            loss = loss + float(os.environ.get("EAT_W", "1")) * l_eat
        met = torch.stack([l_sen, l_cont, dyn.mean(), var, cov, estd, l_eat, l_mat_log]).detach()
        return loss, hs.detach(), zs.detach(), met, emb.detach(), dyn.detach()

    # ------------------------------------------------ curiosity: the guessers learn what really came next
    def _dis(self, hs, zs, act, first, emb, sen):
        m = self.m
        feat = torch.cat([hs[:, :-1], zs[:, :-1]], -1).flatten(0, 1)
        a_ = act[:, 1:].flatten(0, 1)                       # act[:, t+1] is what was done at moment t
        with torch.no_grad(), self._autocast():
            tgt = m.eye_in(emb[:, 1:].flatten(0, 1)).float()    # what the eyes will see next (not the noisy z sample)
        tgt = torch.cat([tgt, sen[:, 1:].flatten(0, 1).float()], -1)  # ... and what the body will feel next
        ok = (~first[:, 1:]).flatten().float()             # same life
        x = torch.cat([feat, a_.to(feat.dtype)], -1)
        with self._autocast():
            l = sum((lambda e: e[:, :512].mean(-1) + e[:, 512:512 + CUR_SEN].mean(-1))((g(x).float() - tgt) ** 2) for g in m.disag)
        return (l * ok).sum() / ok.sum().clamp(min=1)

    # ------------------------------------------------ mind's eye (detached, page only)
    def _focus(self, tgt):
        """Pixel weights for redrawing: where this picture differs from the batch's mean picture (the ball,
        the arm) counts up to 1 + recon_focus times more. On the table nearly every pixel is the same beige,
        so a plain mean error let the mind's eye settle on one constant picture with no ball and no arm."""
        f = float(getattr(self.a, "recon_focus", 0.0))
        if f <= 0:
            return 1.0
        d = (tgt - tgt.mean(0, keepdim=True)).abs().sum(1, keepdim=True)
        return 1 + f * d / d.mean().clamp(min=1e-6)

    def _me(self, feat, img):
        with self._autocast():
            pic = self.m.minds_eye(feat).float()
        tgt = img[:, :3].float() / 255.0
        return ((pic - tgt).pow(2) * self._focus(tgt)).mean()

    # ------------------------------------------------ intentions: the code of real memories
    def _goal(self, h):
        """Squeeze real memories through the 8x8 intention code and back (an autoencoder), so
        every intention the will can pick decodes to a memory the creature has really had."""
        m = self.m
        with self._autocast():
            q = gdist(m.goal_enc(h), m.g_cls)
            rec = m.goal_dec(gsample(q).to(h.dtype)).float()
        hf = h.float()
        l_rec = (rec - hf).pow(2).sum(-1).mean()
        l_kl = (q * torch.log(q * m.g_cls)).sum((-1, -2)).mean()            # toward using every option
        unexpl = l_rec.detach() / hf.var(0).sum().clamp(min=1e-6)          # logged: share of memory the code misses
        return l_rec + l_kl, unexpl

    # ------------------------------------------------ imagination: actor and critic
    def _ac(self, hs, zs, cont0, ret_lo, ret_hi, init, ent_w, jw, g=None):
        m, a = self.m, self.a
        st = max(1, int(getattr(a, "start_stride", 1)))
        h, z = hs.flatten(0, 1)[::st], zs.flatten(0, 1)[::st]
        K = m.intent
        if g is not None:
            g = g.flatten(0, 1)[::st]          # the sentence stays the same through the 1.5 s dream
        code = None

        def ext(f):                            # actor/critic input: moment (+ intention) (+ sentence)
            parts = [f] + ([code.to(f.dtype)] if K else []) + ([g.to(f.dtype)] if g is not None else [])
            return torch.cat(parts, -1) if len(parts) > 1 else f
        fts, ents, xs = [torch.cat([h, z], -1)], [], []
        cw = float(getattr(a, "cur_w", 0.0)) if hasattr(m, "disag") else 0.0
        dis = []
        goals, rgoal, logps, wents, dec_at = [], [], [], [], []
        code = None
        for k in range(a.horizon):
            if K and k % K == 0:                       # the will picks an intention (not differentiated)
                with self._autocast():
                    q = gdist(m.will(fts[-1].detach()), m.g_cls)
                hard = gsample(q.detach()).detach()
                logps.append((hard.view_as(q) * torch.log(q)).sum((-1, -2)))
                wents.append(-(q * torch.log(q)).sum((-1, -2)))
                dec_at.append(k)
                code = hard
                with torch.no_grad(), self._autocast():
                    goal = m.goal_dec(code).float()
            x = ext(fts[-1])
            xs.append(x)
            with self._autocast():
                act, ent = m.act(x, per=True)                             # N, ACT
                if cw > 0:
                    dis.append(m.disagree(fts[-1], act))
                h = m.step_h(h, z, act, g)
                z = m.sample(m.imagine_z(h))
            fts.append(torch.cat([h, z], -1))
            ents.append(ent)
            if K:
                rgoal.append(maxcos(h.float(), goal))
        if K or g is not None:
            xs.append(ext(fts[-1]))
        ft = torch.stack(fts)                                              # H+1, N, FEAT
        x = torch.stack(xs) if (K or g is not None) else ft
        with self._autocast():
            sen = m.sense_head(ft).float()
            cont = torch.sigmoid(m.cont_head(ft).float().squeeze(-1))
            v_slow = m.slow_critic(x).float().squeeze(-1)
        r_ext = wellbeing(sen[1:])                                         # reward on arrival
        r = r_ext + getattr(a, "intent_w", 0.3) * torch.stack(rgoal) if K else r_ext
        cur = torch.zeros((), device=r.device)
        r_cur = None
        if cw > 0:
            # curiosity: paid for going where its guessers disagree (scaled by this batch's mean, so only
            # "more unknown than usual" matters; nothing about balls or baskets)
            # standardised: only "more unknown than usual" pays (a mean-scaled bonus was a flat +cw a step)
            d_ = torch.stack(dis)
            cur = d_.detach().mean()
            r_cur = ((d_ - cur) / d_.detach().std().clamp(min=1e-8)).detach()
            r = r + cw * r_cur
        c = cont[1:]
        scale = 1.0 / (1 - a.gamma)
        vb = v_slow * scale
        jv = torch.zeros((), device=vb.device)
        if m.jump_chain and float(getattr(a, "jump_w", 0.0)) > 0:
            # look past the dream in a few big jumps (e.g. +1.5, +2, +2, +8 s): the value at the dream's
            # end is blended with what the jumps forecast (wellbeing on the way, survival, then the
            # gut feeling at the far end). Gradient flows through the jumps back into the dream.
            hj = h if getattr(a, "jump_grad", 1) else h.detach()
            g_disc, alive, acc = 1.0, torch.ones_like(vb[-1]), torch.zeros_like(vb[-1])
            for k in m.jump_chain:
                with self._autocast():
                    hj, Rk, Ck = m.jump_step(hj, k)
                acc = acc + g_disc * alive * Rk * k
                alive = alive * torch.sigmoid(Ck)
                g_disc = g_disc * a.gamma ** k
            with self._autocast():
                zj = m.sample(m.imagine_z(hj.to(z.dtype)))
                xj = ext(torch.cat([hj.to(zj.dtype), zj], -1))
                vj = m.slow_critic(xj).float().squeeze(-1) * scale
            G = acc + g_disc * alive * vj
            vb = torch.cat([vb[:-1], ((1 - jw) * vb[-1] + jw * G)[None]], 0)
            jv = (G - v_slow[-1] * scale).detach().mean() / scale          # logged: how the jumps change the end value
        ret = lambda_returns(r, c, vb, a.gamma, a.lam)                     # H, N
        start_alive = cont0.flatten()[::st][None]                          # don't imagine from a dead moment
        w = (torch.cumprod(torch.cat([torch.ones_like(c[:1]), c[:-1]], 0), 0) * start_alive).detach()
        # return normalisation (Dreamer v3): divide by the 5-95% range, at least 1
        flat = ret.detach().flatten()
        flat = flat[:: max(1, flat.numel() // 65536)]                    # every imagined step, evenly
        qs = torch.quantile(flat[:65536], torch.tensor([0.05, 0.95], device=ret.device))
        lo = torch.where(init, qs[0], 0.99 * ret_lo + 0.01 * qs[0])
        hi = torch.where(init, qs[1], 0.99 * ret_hi + 0.01 * qs[1])
        S = torch.clamp(hi - lo, min=1.0)
        ent_m = torch.stack(ents)                                          # H, N, ACT
        ent = ent_m.sum(-1)
        l_actor = -(w * ret / S).mean() - (w[..., None] * ent_m * ent_w).sum(-1).mean()
        with self._autocast():
            v = m.critic(x[:-1].detach()).float().squeeze(-1)
        target = ret.detach() / scale
        l_critic = (w * ((v - target) ** 2 + (v - v_slow[:-1].detach()) ** 2)).mean()
        zero = torch.zeros((), device=ret.device)
        rg, went = zero, zero
        if K:
            # the will: paid the wellbeing that follows its choice; its critic looks past the dream
            ftd = ft.detach()
            with self._autocast():
                vw_slow = m.will_slow(ftd).float().squeeze(-1)
                vw = m.will_critic(ftd[:-1]).float().squeeze(-1)
            # PLAY (--will-play P): the will is also paid for picking intentions that lead where the mind
            # can't yet predict (its guessers disagree), so it keeps choosing new things to make happen,
            # and the muscles practise reaching whatever it picked. Hunger still pays it as before.
            r_will = r_ext.detach()
            wp = float(getattr(a, "will_play", 0.0))
            if wp > 0 and r_cur is not None:
                r_will = r_will + wp * r_cur
            ret_w = lambda_returns(r_will, c.detach(), vw_slow * scale, a.gamma, a.lam)
            l_wcrit = (w * ((vw - ret_w / scale) ** 2 + (vw - vw_slow[:-1]) ** 2)).mean()
            adv = torch.stack([(ret_w[d] - vw[d].detach() * scale) for d in dec_at])
            wd = torch.stack([w[d] for d in dec_at])
            if getattr(a, "will_norm", 1):
                # standardise the advantage: which intention was better is a small difference in a
                # long return, and divided by the return range it was too weak to teach the will
                # (it stayed fully random in will_s1)
                m_ = (wd * adv).sum() / wd.sum().clamp(min=1)
                sd = torch.sqrt((wd * (adv - m_) ** 2).sum() / wd.sum().clamp(min=1) + 1e-8)
                adv = (adv - m_) / sd
            else:
                adv = adv / S
            lp, we = torch.stack(logps), torch.stack(wents)
            l_will = -(wd * lp * adv.detach()).mean() - getattr(a, "will_ent", 1e-3) * (wd * we).mean()
            l_actor = l_actor + l_will
            l_critic = l_critic + l_wcrit
            rg, went = torch.stack(rgoal).mean(), we.mean()
        met = torch.cat([torch.stack([l_actor, l_critic, r_ext.mean(), ret.mean() / scale, ent.mean(), rg, went]),
                         ent_m.mean((0, 1)), jv[None], cur[None]]).detach()
        return l_actor, l_critic, lo.detach(), hi.detach(), met

    # ------------------------------------------------ jumps: learned from real memories
    def _jump(self, jb):
        m = self.m
        loss = torch.zeros((), device=next(m.parameters()).device)
        mets = []
        for k in m.jump_sizes:
            b = jb[k]
            with self._autocast():
                h1, R, Cl = m.jump_step(b["h0"], k)
            ok = b["ok"]
            n = ok.sum().clamp(min=1)
            l_h = ((h1 - b["h1"]).pow(2).sum(-1) * ok * b["C"]).sum() / (ok * b["C"]).sum().clamp(min=1)
            l_r = ((R - b["R"]).pow(2) * ok).sum() / n * 100.0
            l_c = (F.binary_cross_entropy_with_logits(Cl, b["C"], reduction="none") * ok).sum() / n
            # logged: share of the memory's change the jump explains (1 = perfect, 0 = "nothing moves")
            d_true = ((b["h1"] - b["h0"]).pow(2).sum(-1) * ok * b["C"]).sum()
            r2 = 1 - (l_h.detach() * (ok * b["C"]).sum().clamp(min=1)) / d_true.clamp(min=1e-6)
            loss = loss + l_h + l_r + l_c
            mets.append(r2)
        return loss, torch.stack(mets).mean()

    def update(self, batch, jb=None):
        m, a = self.m, self.a
        jr2 = torch.zeros((), device=batch["first"].device)
        if self.jump_params and jb is not None:
            l_j, jr2 = self._jump(jb)
            self.opt_jump.zero_grad(set_to_none=True)
            l_j.backward()
            torch.nn.utils.clip_grad_norm_(self.jump_params, 100.0, foreach=True)
            self.opt_jump.step()
        T = batch["first"].shape[1]
        loss, hs, zs, met_wm, emb, kl = self.wm_fn(batch["img"], batch["sen"], batch["act"], batch["first"],
                                               batch["cont"], batch["h0"])
        self.opt_wm.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(self.wm_params, 1000.0, foreach=True)
        self.opt_wm.step()

        l_dis = torch.zeros((), device=hs.device)
        if self.dis_params:
            l_dis = self.dis_fn(hs, zs, batch["act"], batch["first"], emb, batch["sen"])
            self.opt_dis.zero_grad(set_to_none=True)
            l_dis.backward()
            self.opt_dis.step()

        k = max(1, T // 4)
        l_me = self.me_fn(torch.cat([hs, zs], -1)[:, ::k].flatten(0, 1), batch["img"][:, ::k].flatten(0, 1))
        self.opt_me.zero_grad(set_to_none=True)
        l_me.backward()
        self.opt_me.step()

        for p_ in self.wm_params + self.jump_params + self.dis_params:
            p_.requires_grad_(False)
        l_goal = g_un = torch.zeros((), device=hs.device)
        if m.intent:
            hh = hs.flatten(0, 1)
            l_goal, g_un = self.goal_fn(hh[:: max(1, hh.shape[0] // 4096)])
            self.opt_goal.zero_grad(set_to_none=True)
            l_goal.backward()
            self.opt_goal.step()
        self.run_upd = getattr(self, "run_upd", 0) + 1
        if self.run_upd <= int(getattr(a, "ac_warm", 0)):
            # AC WARM: after a world switch only the world model learns at first, so the muscles don't
            # follow a model that is still shocked by the new world (t31b: senses loss 9.2 vs .08)
            for p_ in self.wm_params + self.jump_params + self.dis_params:
                p_.requires_grad_(True)
            met_ac = torch.zeros(7 + ACT + 2, device=hs.device)
            ent_w = self.log_ent.exp().detach() if self.ent_target is not None else torch.tensor(a.ent, device=hs.device)
            return torch.cat([met_wm, l_me.detach()[None], met_ac[:7], g_un[None], ent_w.float().mean().reshape(1),
                              gn.detach().float()[None], met_ac[7:], jr2.detach()[None], l_dis.detach()[None]]), emb, kl
        init = torch.tensor(self.first_call, device=hs.device)
        ent_w = self.log_ent.exp().detach() if self.ent_target is not None else torch.tensor(a.ent, device=hs.device)
        # the jump forecast is trusted gradually: off while the jump heads learn (--jump-warm updates),
        # then ramped up to --jump-w over as many updates again
        wu = float(getattr(a, "jump_warm", 0))
        ramp = 1.0 if wu <= 0 else min(1.0, max(0.0, (self.n_upd - wu) / wu))
        jw = torch.tensor(float(getattr(a, "jump_w", 0.0)) * ramp, device=hs.device)
        self.n_upd += 1
        l_actor, l_critic, self.ret_lo, self.ret_hi, met_ac = self.ac_fn(hs, zs, batch["cont"], self.ret_lo, self.ret_hi,
                                                                         init, ent_w, jw, goal_of(batch["sen"]))
        if self.ent_target is not None:
            # a thermostat on randomness: the entropy weight rises when the muscles get too sure
            # (bang-bang habits, circling) and falls when they are too random (thrashing)
            e_now = met_ac[7:7 + ACT] if self.ent_per else met_ac[4]
            l_e = (self.log_ent * (e_now - self.ent_target)).sum()      # below target -> weight rises
            self.opt_ent.zero_grad(set_to_none=True)
            l_e.backward()
            self.opt_ent.step()
            with torch.no_grad():
                self.log_ent.clamp_(math.log(1e-5), math.log(3e-2))
        self.first_call = False
        self.opt_actor.zero_grad(set_to_none=True)
        self.opt_critic.zero_grad(set_to_none=True)
        if m.intent:
            self.opt_will.zero_grad(set_to_none=True)
        (l_actor + l_critic).backward()          # critic sees detached states; actor never touches the critic
        for p_ in self.wm_params + self.jump_params + self.dis_params:
            p_.requires_grad_(True)
        torch.nn.utils.clip_grad_norm_(m.actor.parameters(), 100.0, foreach=True)
        torch.nn.utils.clip_grad_norm_(m.critic.parameters(), 100.0, foreach=True)
        self.opt_actor.step()
        self.opt_critic.step()
        if m.intent:
            torch.nn.utils.clip_grad_norm_(list(m.will.parameters()) + list(m.will_critic.parameters()), 100.0, foreach=True)
            self.opt_will.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(m.slow_critic.parameters()), list(m.critic.parameters()), 0.02)
            if m.intent:
                torch._foreach_lerp_(list(m.will_slow.parameters()), list(m.will_critic.parameters()), 0.02)
        met = torch.cat([met_wm, l_me.detach()[None], met_ac[:7], g_un[None], ent_w.detach().float().mean().reshape(1),
                         gn.detach().float()[None], met_ac[7:], jr2.detach()[None], l_dis.detach()[None]])
        return met, emb, kl


def _policy_step(m, h, z, prev_a, first, img, sen, code, ctr, det: bool, amp: bool):
    """One moment of a creature: update memory, look, settle the moment, (every K steps pick an
    intention), choose muscles. ctr = steps since the intention was picked."""
    keep = 1 - first.float()[:, None]
    g = goal_of(sen)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        h = m.step_h(h * keep, z * keep, prev_a * keep, g)
        emb = m.eye(img)
        q = m.observe(h, emb, sen)
    z = m.sample(q)
    ft = torch.cat([h, z], -1)
    if m.intent:
        renew = first | (ctr >= m.intent)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            new = gsample(gdist(m.will(ft), m.g_cls), det).float()
        code = torch.where(renew[:, None], new, code)
        ctr = torch.where(renew, torch.ones_like(ctr), ctr + 1)
        ft = torch.cat([ft, code.to(ft.dtype)], -1)
    if g is not None:
        ft = torch.cat([ft, g.to(ft.dtype)], -1)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        a, _ = m.act(ft, deterministic=det)
    return a.float(), h.float(), z.float(), emb, code, ctr


_policy_compiled = None


class Actor:
    """Runs the B creatures in their worlds with the current mind."""

    def __init__(self, mind, world, res, dev, deterministic=False, compile=False):
        self.m, self.w, self.res, self.dev, self.det = mind, world, res, dev, deterministic
        B = world.B
        self.h, self.z = mind.initial(B, dev)
        self.prev_a = torch.zeros(B, ACT, device=dev)
        self.first = torch.ones(B, dtype=torch.bool, device=dev)
        self.cont = torch.ones(B, dtype=torch.bool, device=dev)
        self.ended = torch.zeros(B, dtype=torch.bool, device=dev)     # the life ended at the last step
        self.life_t = torch.zeros(B, dtype=torch.long, device=dev)
        self.life_food = torch.zeros(B, 4, device=dev)
        self.code = torch.zeros(B, max(1, mind.g_dim), device=dev)
        self.ctr = torch.zeros(B, dtype=torch.long, device=dev)
        global _policy_compiled
        if compile and _policy_compiled is None:
            _policy_compiled = torch.compile(_policy_step, dynamic=False)
        self.policy = _policy_compiled if compile else _policy_step
        self.compile = compile

    @torch.no_grad()
    def observe_act(self, bf16=True):
        img = render(self.w, self.res, compile=self.compile)
        sen = self.w.senses.clone()
        amp = bool(self.dev.type == "cuda" and bf16)
        a, h, z, emb, self.code, self.ctr = self.policy(self.m, self.h, self.z, self.prev_a, self.first, img, sen,
                                                        self.code, self.ctr, self.det, amp)
        rec = (img, sen, self.prev_a.clone(), self.first.clone(), self.cont.clone(), h.half())
        self.h, self.z = h, z
        return a, rec, emb

    def advance(self, a):
        """For tests that step the world themselves: remember the muscles, the life goes on."""
        self.prev_a = a
        self.first = torch.zeros_like(self.first)

    @torch.no_grad()
    def env_step(self, a):
        """Step the worlds. Creatures whose last observation was terminal get a fresh life."""
        w = self.w
        was_terminal = self.ended
        done, trunc, cause, ate = w.step(a)
        self.life_t += 1
        okf = ate >= 0
        self.life_food[okf, ate[okf]] += 1
        ended = []
        # finished lives (death -> next obs is terminal; truncation -> fresh life right away)
        newly_dead = done & ~was_terminal
        t_life = torch.where(newly_dead, self.life_t - 1 - _world.LIGHT, self.life_t)   # up to the moment of death
        stats = dict(dead=newly_dead, trunc=trunc & ~was_terminal, cause=cause, t=t_life, food=self.life_food.clone())
        reset = was_terminal | (trunc & ~was_terminal)
        idx = reset.nonzero().squeeze(-1)
        if len(idx):
            w.reset(idx)
            self.life_t[idx] = 0
            self.life_food[idx] = 0
        self.first = reset
        self.ended = done & ~was_terminal
        self.ended[idx] = False
        # death counts from the first moment of the light (the light is after the end: absorbing),
        # not from its last frame: otherwise a death lands 21 steps later, beyond every 1.5 s dream,
        # and starving costs nothing in the moment (audit, Nov 27)
        self.cont = ~(self.ended | (w.dying > 0))
        self.cont[idx] = True
        self.prev_a = torch.where(reset[:, None], torch.zeros_like(a), a)
        return stats


def quick_test(mind, res, dev, mode="test", n=64, seed=12345, bf16=True, compile=False):
    """n lives in unseen worlds, acting on habit. Returns mean steps alive and food."""
    w = World(n, dev, mode=mode, seed=seed, compile=compile)
    act = Actor(mind, w, res, dev, deterministic=True, compile=compile)
    alive = torch.ones(n, dtype=torch.bool, device=dev)
    steps = torch.zeros(n, device=dev)
    food = torch.zeros(n, device=dev)
    causes = torch.zeros(n, dtype=torch.long, device=dev)
    for _ in range(_world.MAX_STEPS + _world.LIGHT):
        a, _, _ = act.observe_act(bf16)
        act.advance(a)
        done, trunc, cause, ate = w.step(a)
        steps += (alive & (w.dying == 0)).float()
        food += (alive & (ate >= 0)).float()
        causes = torch.where(alive & done, cause, causes)
        alive &= ~(done | trunc)
        if not alive.any():
            break
    return steps.mean().item(), food.mean().item(), causes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=300)
    ap.add_argument("--res", type=int, default=64)
    ap.add_argument("--rooms", type=int, default=65536, help="fixed list of training rooms, same order in every run (0 = always new)")
    ap.add_argument("--eye-sep", type=float, default=0.08, help="distance between the two eyes (m)")
    ap.add_argument("--gaze", type=float, default=0, help="degrees the eyes can turn left/right with the 5th muscle (0 = off)")
    ap.add_argument("--light", type=int, default=0, help="steps of white light the creature sees after dying, before the life ends (0 = off; 20 = 2 s)")
    ap.add_argument("--stamina", type=int, default=0, help="1 = a fast tiredness pool (sprints/jumps drain it, rest refills it)")
    ap.add_argument("--metab", type=float, default=1.0, help="food-energy drain (0.2 = a full tank lasts 150 s standing still)")
    ap.add_argument("--life-cap", type=float, default=100, help="longest life in seconds (a time limit, not a death)")
    ap.add_argument("--heat", type=int, default=1, help="1: heat felt from far (old); 2: fades within ~1.5 m, feet burn only on lava")
    ap.add_argument("--back-speed", type=float, default=1.0, help="top speed walking backward relative to forward (v3: 0.5)")
    ap.add_argument("--drive", default="linear", help="linear (energy+health)/2, or homeo (health + 1 - hunger)/2")
    ap.add_argument("--matter", type=float, default=0, help="weight of the eye's 'will I eat / get hurt within 1 s' guess (0 = off)")
    ap.add_argument("--ent-target", type=float, default=float("nan"), help="per-muscle entropy the thermostat holds (nan = fixed --ent)")
    ap.add_argument("--ent-per", type=int, default=0, help="1 = one entropy thermostat per muscle (target per muscle)")
    ap.add_argument("--body-w", type=float, default=1.0, help="weight of energy/health/hunger in the senses loss (1 = plain sum)")
    ap.add_argument("--fovea", type=float, default=0, help="0 = plain eye; k = centre k times sharper (same pixels)")
    ap.add_argument("--envs", type=int, default=512)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--seq", type=int, default=32)
    ap.add_argument("--replay-gb", type=float, default=8.0)
    ap.add_argument("--long", type=float, default=0.5, help="share of replay memory kept as clips from the whole life (0 = off)")
    ap.add_argument("--long-cpu-gb", type=float, default=0, help="long memory in pinned CPU RAM of this size (GB; 0 = on the GPU inside --replay-gb). The GPU budget then all goes to the recent buffer")
    ap.add_argument("--recon", type=float, default=0.0, help="weight of redrawing the left eye from the inner state (0 = off; 1 = Dreamer scale)")
    ap.add_argument("--recon-focus", type=float, default=0.0, help="weight pixels that differ from the batch mean picture up to 1+F times (0 = plain)")
    ap.add_argument("--recon-stride", type=int, default=2)
    ap.add_argument("--smell", type=int, default=0, help="1 = two nostrils smell food")
    ap.add_argument("--init", default="", help="start from this saved mind (to continue a run longer)")
    ap.add_argument("--ac-warm", type=int, default=0, help="updates at the start where only the world model learns (actor/critic frozen; for world switches)")
    ap.add_argument("--init-learner", type=int, default=1, help="with --init: also restore optimisers, entropy thermostat and return range when the save has them")
    ap.add_argument("--long-fresh", type=int, default=0, help="1 = long-memory clips start from an empty memory, not the hours-old stored one")
    ap.add_argument("--arm-seen", type=int, default=1, help="0 = its own arm is invisible to its eyes (still felt)")
    ap.add_argument("--world-v", type=int, default=1, help="4 = v3 + stamina: ~15 s sprint tank, walking refills, full speed until 30%%, tired predator gives up and rests; 2 = audit fixes: crates spawn free, z-aware crate overlap, failed carry drops, "
                    "back pressure sensor, blows/stamina from the real drive, dying body stops; 3 = also the predator lunges when close, rooms half as cluttered")
    ap.add_argument("--long-offer", type=int, default=64, help="clips offered to the long memory every 10 updates")
    ap.add_argument("--every", type=int, default=1, help="env steps per learning update")
    ap.add_argument("--horizon", type=int, default=15)
    ap.add_argument("--jumps", default="", help="jumpy forecasts past the dream, in steps, chained (e.g. 15,20,20,80 = +1.5,+2,+2,+8 s; '' = off)")
    ap.add_argument("--jump-w", type=float, default=0.5, help="weight of the jump forecast in the value at the dream's end (0 = learn the jumps, don't use them)")
    ap.add_argument("--jump-warm", type=int, default=2000, help="updates with the jumps learning but unused; then ramped in over as many")
    ap.add_argument("--jump-grad", type=int, default=1, help="1 = the muscles feel the jump forecast's gradient")
    ap.add_argument("--jump-batch", type=int, default=1024)
    ap.add_argument("--intent", type=int, default=0, help="a will picks an intention every K steps (0 = off; 10 = every 1 s)")
    ap.add_argument("--intent-w", type=float, default=0.3, help="pay to the muscles for reaching the intended memory (wellbeing pays 1)")
    ap.add_argument("--lr-will", type=float, default=3e-4)
    ap.add_argument("--g-slots", type=int, default=1, help="intention code: slots x options (1 x 16 = 16 intentions; willn_s1 used 8 x 8)")
    ap.add_argument("--g-cls", type=int, default=16)
    ap.add_argument("--lr-goal", type=float, default=3e-5, help="how fast intentions change meaning (willn_s1: 3e-4, they drifted)")
    ap.add_argument("--will-norm", type=int, default=1, help="standardise the will's advantage (0 = divide by the return range, as in will_s1)")
    ap.add_argument("--will-play", type=float, default=0.0, help="PLAY: the will is also paid this x standardised curiosity for its intentions (needs --curious; 0 = off)")
    ap.add_argument("--will-ent", type=float, default=1e-3, help="how much the will is paid to keep its choices varied")
    ap.add_argument("--start-stride", type=int, default=1, help="dream from every k-th remembered moment (2 halves the dream cost)")
    ap.add_argument("--curious", type=int, default=0, help="curiosity: number of next-moment guessers (Plan2Explore; 0 = off, 5 = usual)")
    ap.add_argument("--cur-w", type=float, default=0.5, help="pay for going where the guessers disagree: cw x (disagreement - mean) / std per step")
    ap.add_argument("--demo-envs", type=float, default=0.0, help="share of worlds driven by the scripted arm (table only; data to watch, pay unchanged)")
    ap.add_argument("--demo-min", type=float, default=20.0, help="minutes the scripted arm keeps showing")
    ap.add_argument("--gamma", type=float, default=0.997, help="how far ahead it cares: 1/(1-gamma) steps (0.997 = ~33 s)")
    ap.add_argument("--lam", type=float, default=0.95)
    ap.add_argument("--lr-wm", type=float, default=3e-4)
    ap.add_argument("--lr-ac", type=float, default=8e-5)
    ap.add_argument("--ent", type=float, default=3e-4)
    ap.add_argument("--rep-free", type=float, default=3.0, help="free nats before the posterior is squeezed toward the prior (was 1)")
    ap.add_argument("--ent-squash", type=int, default=1, help="entropy of the real (tanh) muscles, not pre-tanh")
    ap.add_argument("--vic-var", type=float, default=1.0)
    ap.add_argument("--vic-cov", type=float, default=1.0)
    ap.add_argument("--vic-rows", type=int, default=2048, help="moments used for VICReg (0 = all)")
    ap.add_argument("--bf16", type=int, default=1)
    ap.add_argument("--near-goal", type=float, default=1.0, help="NEAR env (table): balls beside the basket fade out as the creature's own balls/life approach this")
    ap.add_argument("--emotion", type=float, default=0.0, help="share of clips drawn around moments that mattered (surprise x importance)")
    ap.add_argument("--compile", type=int, default=1, help="torch.compile the learner and the creatures' step")
    ap.add_argument("--compile-mode", default="default", help="default | reduce-overhead | max-autotune-no-cudagraphs")
    ap.add_argument("--prefill", type=int, default=64, help="random steps before learning")
    ap.add_argument("--save-every", type=float, default=15)
    ap.add_argument("--test-every", type=float, default=15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="/workspace/oazy_runs/survive/clean")
    a = ap.parse_args()
    dev = torch.device(a.device if torch.cuda.is_available() or a.device == "cpu" else "cpu")
    torch.manual_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(a), indent=1))
    set_eyes(vars(a))
    mind = Mind(a.res, a.intent, a.g_slots, a.g_cls, matter=a.matter > 0, jumps=a.jumps, curious=a.curious).to(dev)
    if a.init:     # carry on from a saved mind (fresh replay and optimisers; the mind keeps what it learned)
        from .model import load_mind
        load_mind(mind, torch.load(a.init, map_location=dev)["mind"])
        print("init from", a.init, flush=True)
        if float(os.environ.get("GOAL_REINIT", "0")) > 0:
            from .model import reinit_goal
            print("goal columns re-initialised:", reinit_goal(mind, float(os.environ["GOAL_REINIT"])), flush=True)
    mind.ent_squash = bool(a.ent_squash)
    print(f"mind: {sum(p.numel() for p in mind.parameters()) / 1e6:.1f}M parameters, eyes {a.res} px", flush=True)
    world = World(a.envs, dev, mode="train", seed=a.seed, compile=bool(a.compile), rooms=a.rooms)
    per = 6 * a.res * a.res + SENSES * 2 + ACT * 2 + 2 + H_DIM * 2
    gpu_short = a.replay_gb * (1 - a.long) if a.long_cpu_gb <= 0 else a.replay_gb   # with a CPU long memory the whole GPU budget is the recent buffer
    cap = max(a.seq * 4, int(gpu_short * 1e9 / (per * a.envs)))
    print(f"replay: {cap} steps per world ({cap / 10:.0f} s), {cap * a.envs / 1e6:.2f}M moments", flush=True)
    rb = Replay(cap, a.envs, a.res, dev, emotion=a.emotion)
    lm = None
    if a.long > 0:
        gb = a.long_cpu_gb if a.long_cpu_gb > 0 else a.replay_gb * a.long
        lm = LongMemory(int(gb * 1e9 / (per * a.seq)), a.seq, a.res, dev, cpu=a.long_cpu_gb > 0)
        lm.fresh = bool(a.long_fresh)
        print(f"long memory: {lm.C} clips of {a.seq} steps from the whole life", flush=True)
    learner = Learner(mind, a)
    if a.init and a.init_learner:
        ck = torch.load(a.init, map_location=dev)
        if "learner" in ck:
            print("learner state restored:", learner.load_state(ck["learner"]), flush=True)
        del ck
    actor = Actor(mind, world, a.res, dev, compile=a.compile)
    log = open(out / "log.jsonl", "a")
    t0 = time.time()
    last_save = last_test = t0
    steps = updates = 0
    def fresh_lives():
        return dict(n=torch.zeros((), device=dev), t=torch.zeros((), device=dev),
                    food=torch.zeros(4, device=dev), cause=torch.zeros(len(DEATH_CAUSES), device=dev))
    lives = fresh_lives()

    def jumps_batch():
        if not mind.jump_sizes:
            return None
        jb = {k: rb.sample_jump(a.jump_batch, k, a.gamma) for k in mind.jump_sizes}
        return None if any(v is None for v in jb.values()) else jb
    demo = demo_mask = None
    demo_lives = dict(n=torch.zeros((), device=dev), food=torch.zeros((), device=dev))
    if a.demo_envs > 0 and hasattr(_world, "Demo"):
        demo = _world.Demo(a.envs, dev)
        demo_mask = torch.arange(a.envs, device=dev) < int(a.envs * a.demo_envs)
        print(f"demo: {int(demo_mask.sum())} worlds driven by the scripted arm for {a.demo_min} min", flush=True)
    stats_acc = torch.zeros(len(METRICS), device=dev)
    t_rate = time.time()
    while True:
        el = (time.time() - t0) / 60
        a_, rec, _ = actor.observe_act(a.bf16)
        if steps < a.prefill:
            a_ = torch.rand_like(a_) * 2 - 1
        if demo is not None and el < a.demo_min:
            a_ = torch.where(demo_mask[:, None], demo.act(world), a_)
        rb.add(*rec)
        st = actor.env_step(a_)
        if demo is not None:
            demo.reset(actor.first.nonzero().squeeze(-1))
        steps += 1
        fin = (st["dead"] | st["trunc"]).float()            # all on the GPU: nothing waits here
        if demo is not None and el < a.demo_min:              # the scripted arm's lives are not the creature's: kept apart
            fd = fin * demo_mask.float()
            demo_lives["n"] += fd.sum(); demo_lives["food"] += (st["food"][:, 0] * fd).sum()
            fin = fin * (~demo_mask).float()
        lives["n"] += fin.sum()
        lives["t"] += (st["t"].float() * fin).sum()
        lives["food"] += (st["food"] * fin[:, None]).sum(0)
        cc = torch.where(st["dead"], st["cause"], torch.zeros_like(st["cause"]))
        lives["cause"] += torch.zeros(len(DEATH_CAUSES), device=dev).index_add_(0, cc.clamp(0, len(DEATH_CAUSES) - 1), fin)
        if rb.n >= a.seq + 1 and steps >= a.prefill and steps % a.every == 0:
            if lm is not None and lm.n >= a.batch:
                h = a.batch // 2
                b1, b2 = rb.sample(a.batch - h, a.seq), lm.sample(h)
                met, emb, kl = learner.update({k: torch.cat([b1[k], b2[k].to(b1[k].dtype)]) for k in b1}, jumps_batch())
                if a.emotion > 0:
                    rb.feel(kl[:a.batch - h])
            else:
                met, emb, kl = learner.update(rb.sample(a.batch, a.seq), jumps_batch())
                if a.emotion > 0:
                    rb.feel(kl)
            if lm is not None and updates % 10 == 0:
                lm.offer(rb.sample(a.long_offer, a.seq))
            updates += 1
            stats_acc += met
            if updates % 100 == 0:
                row = {k: round(v / 100, 5) for k, v in zip(METRICS, stats_acc.tolist())}
                stats_acc.zero_()
                row.update(min=round(el, 2), updates=updates, steps=steps, frames=updates * a.batch * a.seq,
                           rank=round(eff_rank(emb.flatten(0, 1)[:2048]), 1),
                           fps=round(100 * a.batch * a.seq / max(1e-3, time.time() - t_rate)),
                           score_clips=round(float(getattr(rb, "score_clips", 0.0)), 4))
                t_rate = time.time()
                n = lives["n"].item()
                if n:
                    row.update(lives=int(n), life_steps=round(lives["t"].item() / n, 1),
                               food=[round(x / n, 2) for x in lives["food"].tolist()],
                               deaths={k: int(v) for k, v in zip(["cap"] + DEATH_CAUSES[1:], lives["cause"].tolist())})
                    wmod = sys.modules.get(type(world).__module__)
                    if getattr(wmod, "HELD_GROW", 0) and getattr(wmod, "HELD_D", 0) > 0:
                        # a staircase: the basket starts right under the held ball and moves away as it scores
                        world.held_d = 0.8 * world.held_d + 0.2 * max(0.03, wmod.HELD_D * min(1.0, lives["food"][0].item() / n / a.near_goal))   # smoothed: one lucky window shouldn't move it
                        row.update(held_d=round(world.held_d, 3))
                    near0 = getattr(sys.modules.get(type(world).__module__), "NEAR", 0.0)
                    if near0 > 0:
                        # the gentle world fades as the creature succeeds on its own (world only, the pay never changes)
                        world.near = near0 * max(0.0, 1.0 - lives["food"][0].item() / n / a.near_goal)
                        row.update(near=round(world.near, 3))
                    lives = fresh_lives()
                if demo_lives["n"].item():
                    row.update(demo_lives=int(demo_lives["n"].item()), demo_balls=round(demo_lives["food"].item() / demo_lives["n"].item(), 2))
                    demo_lives = dict(n=torch.zeros((), device=dev), food=torch.zeros((), device=dev))
                log.write(json.dumps(row) + "\n"); log.flush()
                print(json.dumps(row), flush=True)
        now = time.time()
        done_time = el >= a.minutes
        if now - last_test >= a.test_every * 60 or done_time:
            mind.eval()
            s, f, _ = quick_test(mind, a.res, dev, bf16=a.bf16, compile=a.compile)
            mind.train()
            row = dict(min=round(el, 2), updates=updates, test_steps=round(s, 1), test_food=round(f, 2))
            log.write(json.dumps(row) + "\n"); log.flush()
            print(json.dumps(row), flush=True)
            last_test = now
        if now - last_save >= a.save_every * 60 or done_time:
            tag = f"mind_{int(round(el))}min.pt"
            ckpt = dict(mind=mind.state_dict(), args=vars(a), minutes=el, updates=updates,
                        frames=updates * a.batch * a.seq)
            torch.save(ckpt, out / tag)                     # periodic saves: the mind only (~60 MB)
            ckpt["learner"] = learner.state()               # the learner state (Adam moments: ~3x the mind) only in
            torch.save(ckpt, out / "mind_last.pt.tmp")      # mind_last, written atomically (t34 died on a full disk)
            os.replace(out / "mind_last.pt.tmp", out / "mind_last.pt")
            del ckpt
            print(f"saved {tag}", flush=True)
            last_save = now
        if done_time:
            break


if __name__ == "__main__":
    main()
