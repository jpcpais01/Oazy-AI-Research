"""Creature two, LANG worlds: the phrases the arm can hear, as vectors.

Run once (pod): python3 -m survive.lang_table --out /workspace/oazy_runs/lang_table.pt
A frozen CLIP text tower (openai/clip-vit-base-patch32) embeds every phrase; a PCA fitted on the
TRAIN phrases only squeezes 512 -> D dims (held-out words are projected with the same map, so
"crimson" lands where CLIP puts it relative to "red"). The world appends that vector to the senses:
the arm hears the sentence, nothing more. embed() turns any typed sentence into the same space.
"""
import argparse
import itertools

import torch

COLOURS = ["red", "green", "blue", "yellow", "purple"]
SHAPES = ["ball", "cube"]
COL_TRAIN = {0: ["red"], 1: ["green"], 2: ["blue"], 3: ["yellow"], 4: ["purple"]}
COL_NEW = {0: ["crimson", "scarlet"], 1: ["emerald", "lime"], 2: ["azure", "navy"], 3: ["golden", "lemon"], 4: ["violet", "lilac"]}
SHP_TRAIN = {0: ["ball"], 1: ["cube"]}
SHP_NEW = {0: ["sphere", "orb"], 1: ["block", "box"]}
TPL_TRAIN = ["{c} {s}", "put the {c} {s} in the basket", "the {c} {s}", "get the {c} {s}", "bring me the {c} {s}", "I want the {c} {s}"]
TPL_NEW = ["could you drop the {c} {s} into the basket", "fetch that {c} {s} for me"]
HELD_COMBOS = [(4, 1), (3, 0)]          # purple cube, yellow ball: never on the table in training
SPLITS = ["train", "words", "combo"]


def phrases():
    out = []                                   # (text, col, shape, split)
    for c in range(5):
        for s in range(2):
            held = (c, s) in HELD_COMBOS
            for t, cw, sw in itertools.product(TPL_TRAIN + TPL_NEW, COL_TRAIN[c] + COL_NEW[c], SHP_TRAIN[s] + SHP_NEW[s]):
                new_word = (cw in COL_NEW[c]) or (sw in SHP_NEW[s]) or (t in TPL_NEW)
                if held:
                    split = "combo" if not new_word else None
                else:
                    split = "words" if new_word else "train"
                if split:
                    out.append((t.format(c=cw, s=sw), c, s, split))
    return out


_enc = None


def _clip(texts, dev="cpu"):
    global _enc
    from transformers import CLIPTextModelWithProjection, CLIPTokenizer
    if _enc is None:
        name = "openai/clip-vit-base-patch32"
        _enc = (CLIPTokenizer.from_pretrained(name), CLIPTextModelWithProjection.from_pretrained(name).to(dev).eval())
    tok, mdl = _enc
    with torch.no_grad():
        x = tok(list(texts), padding=True, return_tensors="pt").to(dev)
        e = mdl(**x).text_embeds
    return torch.nn.functional.normalize(e.float(), dim=-1).cpu()


def embed(texts, table):
    """Any sentences -> the arm's D-dim hearing space (same map as training)."""
    e = _clip(texts)
    return ((e - table["mean"]) @ table["comp"]) / table["scale"]


def build(D=32):
    ph = phrases()
    E = _clip([p[0] for p in ph])
    tr = torch.tensor([p[3] == "train" for p in ph])
    mean = E[tr].mean(0)
    U, S, V = torch.linalg.svd(E[tr] - mean, full_matrices=False)
    comp = V[:D].T.contiguous()                                   # 512 x D
    proj = (E - mean) @ comp
    scale = proj[tr].std().item()
    return dict(text=[p[0] for p in ph], col=torch.tensor([p[1] for p in ph]), shape=torch.tensor([p[2] for p in ph]),
                split=torch.tensor([SPLITS.index(p[3]) for p in ph]), vec=(proj / scale).float(),
                mean=mean, comp=comp, scale=scale, D=D, colours=COLOURS, shapes=SHAPES, held=HELD_COMBOS)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="lang_table.pt")
    ap.add_argument("--dim", type=int, default=32)
    a = ap.parse_args()
    t = build(a.dim)
    torch.save(t, a.out)
    v = t["vec"]
    print(len(t["text"]), "phrases", {s: int((t["split"] == i).sum()) for i, s in enumerate(SPLITS)}, "dim", v.shape[1])
    # does a held-out word land nearest the right meaning? (nearest TRAIN phrase by cosine)
    tr = t["split"] == 0
    vn = torch.nn.functional.normalize(v, dim=-1)
    for split in (1, 2):
        m = t["split"] == split
        sim = vn[m] @ vn[tr].T
        nn_ = sim.argmax(-1)
        col_ok = (t["col"][tr][nn_] == t["col"][m]).float().mean().item()
        shp_ok = (t["shape"][tr][nn_] == t["shape"][m]).float().mean().item()
        print(SPLITS[split], "nearest train phrase: same colour", round(col_ok, 3), "same shape", round(shp_ok, 3))
