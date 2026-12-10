"""Clean retraining of one specialist, reconstructed from the checkpoint-embedded config (producer script not preserved).
usage: train_clean.py --lesion EX --seed 42 [--sanity 1] [--max-hours 10] [--resume]"""
import argparse, csv, json, random, subprocess, time, datetime
from clean_common import *
from torchvision import tv_tensors
ap = argparse.ArgumentParser(); ap.add_argument("--lesion", required=True); ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--sanity", type=int, default=0, help="run only N epochs, write to sanity_* files"); ap.add_argument("--max-hours", type=float, default=10.0)
ap.add_argument("--chunk", type=int, default=0, help="exit with code 75 after N epochs per launch (resume continues); resets memory"); ap.add_argument("--resume", action="store_true"); ap.add_argument("--tag", default="abl"); ap.add_argument("--variant", required=True, choices=["baseline","dice_only","pos_sampling","no_clahe","no_pretrain"])
ap.add_argument("--epochs", type=int, default=60); a = ap.parse_args()
AB = CP / "ablation"; V = a.variant
assert a.lesion == "EX"; L = a.lesion; E = EMB[L]["config"]; t = E["training"]; M = E["model"]; S = E["data"]["img_size"]; name = f"{L}_{V}_s{a.seed}" + ("_sanity" if a.sanity else "")
random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); dev = C.get_device(); tr_ids, va_ids, h = split()
CL = V != "no_clahe"; ST = 640 if V == "pos_sampling" else S
tr = [(i, load_pair(i, L, ST, CL)) for i in tr_ids]; va = [(i, load_pair(i, L, S, CL)) for i in va_ids]
n_tr_all, n_va_all = len(tr), len(va); tr = [(i, p) for i, p in tr if p is not None]; va = [(i, p) for i, p in va if p is not None]
print(f"split sha256 {h}\n{L}: train {len(tr)}/{n_tr_all} usable (missing masks skipped), val {len(va)}/{n_va_all}; test folder not opened", flush=True)
patch = dict(enabled=True, crop_size=512, positive_prob=0.9, min_positive_pixels=4, max_tries=16) if V == "pos_sampling" else {}; samp = t.get("sampling") or {}; crop = bool(patch.get("enabled")); ps = (t.get("presence_auxiliary") or {})
aug = get_training_augmentation(512, E["augmentation"]); B = t["batch_size"]; MB = 2
sw = None
if samp.get("enabled"):
    pos = np.array([int(m.sum() >= samp["min_positive_pixels"]) for _, (_, m) in tr]); sw = torch.tensor(np.where(pos > 0, samp["positive_weight"], samp["negative_weight"]), dtype=torch.float)
def get_sample(k):
    img, m = tr[k][1]
    if crop:
        y0 = x0 = None
        if random.random() < patch["positive_prob"]:
            for _ in range(patch["max_tries"]):
                yy = random.randint(0, ST - 512); xx = random.randint(0, ST - 512)
                if m[yy:yy + 512, xx:xx + 512].sum() >= patch["min_positive_pixels"]: y0, x0 = yy, xx; break
        if y0 is None: y0 = random.randint(0, ST - 512); x0 = random.randint(0, ST - 512)
        img = img[y0:y0 + 512, x0:x0 + 512]; m = m[y0:y0 + 512, x0:x0 + 512]
    im, mk = aug(tv_tensors.Image(torch.from_numpy(img.transpose(2, 0, 1).copy())), tv_tensors.Mask(torch.from_numpy(m[None].copy())))
    return torch.as_tensor(im), torch.as_tensor(mk).float()
model = build_model(M, pretrained=(V != "no_pretrain")).to(dev)
if V == "dice_only": t = dict(t, bce_weight=0.0, dice_weight=1.0)
loss_fn = make_loss(t); cap = a.epochs
enc = [p for n, p in model.named_parameters() if n.startswith("model.encoder")]; dec = [p for n, p in model.named_parameters() if not n.startswith("model.encoder")]
opt = torch.optim.AdamW([dict(params=enc, lr=t["encoder_lr"]), dict(params=dec, lr=t["decoder_lr"])], betas=(0.9, 0.999), eps=1e-8, weight_decay=t["weight_decay"], amsgrad=False)
sc = E["scheduler"]
sch = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=sc["T_0"], T_mult=sc["T_mult"], eta_min=sc["eta_min"]) if sc["type"] == "CosineAnnealingWarmRestarts" else torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cap, eta_min=sc["eta_min"])
freeze = M.get("freeze_encoder_epochs", 0); es = t["early_stopping"]
vx = torch.stack([norm_np(p[0]) for _, p in va]); vy = torch.from_numpy(np.stack([p[1] for _, p in va])[:, None]).float()
conf = dict(lesion=L, variant=V, epochs_budget=a.epochs, name=name, seed=a.seed, git=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=R, text=True).strip(), device=str(dev), torch=torch.__version__,
    split_sha256=h, n_train_usable=len(tr), n_train_total=n_tr_all, n_val_usable=len(va), n_val_total=n_va_all, steps_per_epoch=-(-len(tr) // B), batch_size=B, micro_batch=MB if B > MB else B,
    epoch_cap=cap, epoch_cap_note="clean EX budget (280 cap, ran 136) capped at 60 = end of 2nd warm-restart cycle (20+40)", max_hours=a.max_hours, early_stopping=es, optimizer="AdamW betas (0.9,0.999) eps 1e-8 amsgrad False (choice; stored groups show decoupled wd)", weight_decay=t["weight_decay"],
    scheduler=sc, scheduler_note="CosineAnnealingLR T_max=epoch cap (T_max not stored)", freeze_encoder_epochs=freeze, grad_clip=t["gradient_clip"], amp=False, img_size=S, patch_sampling=patch, sampling=samp, presence_aux=ps,
    model=M, loss=dict(bce_weight=t["bce_weight"], dice_weight=t["dice_weight"], **t["lesion_aware_loss"], channel_weights=t["channel_weights"]), augmentation=E["augmentation"],
    selection="best epoch by val Dice@0.5 on full non-augmented val images (img_size domain)", test_folder_accessed=False, started=datetime.datetime.now().isoformat())
(AB / "configs" / f"{name}.json").write_text(json.dumps(conf, indent=1, default=str))
log = AB / "logs" / f"{name}.csv"; ck_best = AB / "ckpt" / f"{name}.pt"; ck_last = AB / "ckpt" / f"{name}_last.pt"; start = 1; best = -1; best_ep = 0; bad = 0
if a.resume and ck_last.exists():
    s = torch.load(ck_last, map_location="cpu", weights_only=False); model.load_state_dict(s["model"]); opt.load_state_dict(s["opt"]); sch.load_state_dict(s["sch"]); start = s["epoch"] + 1; best, best_ep, bad = s["best"], s["best_ep"], s["bad"]
    print("resumed from epoch", s["epoch"], flush=True)
chunked = False; t_start = time.time(); mode = "a" if (a.resume and log.exists()) else "w"
with open(log, mode, newline="") as f:
    w = csv.writer(f)
    if mode == "w": w.writerow(["epoch", "timestamp", "train_loss", "val_loss", "train_dice", "val_dice", "lr", "seconds"])
    for ep in range(start, (a.sanity or cap) + 1):
        t0 = time.time(); model.train()
        for p in enc: p.requires_grad_(ep > freeze)
        order = torch.multinomial(sw, len(tr), replacement=True).tolist() if sw is not None else random.sample(range(len(tr)), len(tr)); tl = []; td = []
        for b in range(0, len(order), B):
            idx = order[b:b + B]; opt.zero_grad(); tot = 0.0
            for mb in range(0, len(idx), MB):
                sub = idx[mb:mb + MB]; xs, ys = zip(*[get_sample(k) for k in sub]); x = torch.stack(xs).to(dev); y = torch.stack(ys).to(dev)
                out = model(x); pres = None
                if isinstance(out, tuple): out, pres = out
                l = loss_fn(out, y)
                if ps.get("enabled") and pres is not None:
                    l = l + ps["weight"] * torch.nn.functional.binary_cross_entropy_with_logits(pres[:, 0], (y.flatten(1).amax(1) > 0).float())
                (l * len(sub) / len(idx)).backward(); tot += l.item() * len(sub) / len(idx)
                with torch.no_grad():
                    pr = (torch.sigmoid(out) >= 0.5).float(); td += [(2 * (pr[k] * y[k]).sum() / (pr[k].sum() + y[k].sum()).clamp(min=1)).item() for k in range(len(sub))]
            torch.nn.utils.clip_grad_norm_(model.parameters(), t["gradient_clip"]); opt.step(); tl.append(tot)
        lr = opt.param_groups[1]["lr"]; sch.step(); model.eval(); vl = []; vd = []
        with torch.no_grad():
            for b in range(0, len(vx), 2):
                o = model(vx[b:b + 2].to(dev)); o = o[0] if isinstance(o, tuple) else o; yb = vy[b:b + 2].to(dev); vl.append(loss_fn(o, yb).item() * len(yb))
                pr = (torch.sigmoid(o) >= 0.5).float(); vd += [(2 * (pr[k] * yb[k]).sum() / (pr[k].sum() + yb[k].sum()).clamp(min=1)).item() for k in range(len(yb))]
        v_loss = sum(vl) / len(vx); v_dice = float(np.mean(vd)); sec = time.time() - t0
        w.writerow([ep, datetime.datetime.now().isoformat(), float(np.mean(tl)), v_loss, float(np.mean(td)), v_dice, lr, sec]); f.flush()
        print(f"ep {ep} steps {len(tl)} loss {np.mean(tl):.4f} val_loss {v_loss:.4f} val_dice {v_dice:.4f} {sec:.0f}s", flush=True)
        import gc; gc.collect(); (torch.mps.empty_cache() if dev.type == "mps" else None)
        if v_dice > best + es["min_delta"]: bad = 0
        else: bad += 1
        if v_dice > best: best, best_ep = v_dice, ep; torch.save(dict(model_state_dict=model.state_dict(), epoch=ep, best_dice=v_dice, lesion=L, config=dict(model=M)), ck_best)
        if not a.sanity: torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sch=sch.state_dict(), epoch=ep, best=best, best_ep=best_ep, bad=bad), ck_last)
        if bad >= es["patience"]: print("early stopping", ep); break
        if (time.time() - t_start) / 3600 > a.max_hours: print("TIME CAP reached at epoch", ep); break
        if a.chunk and ep - start + 1 >= a.chunk and ep < (a.sanity or cap): chunked = True; print("chunk end at epoch", ep, flush=True); break
if chunked: raise SystemExit(75)
print("done best_epoch", best_ep, "best_val_dice", best, flush=True)
