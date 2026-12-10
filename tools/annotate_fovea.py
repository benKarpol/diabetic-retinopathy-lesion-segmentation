"""Click-to-annotate fovea centres. Usage:
  python tools/annotate_fovea.py --images "<dir with .jpg>" --out fovea_annotations.csv
Left click = fovea centre, 'n'/Enter = save & next, 's' = skip, 'u' = undo click, 'q' = quit (progress is saved).
Output CSV columns: image_id,x,y (pixel coords in the ORIGINAL image). Resumable."""
import argparse, csv, sys
from pathlib import Path
import cv2

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--images", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--max-display", type=int, default=1100); a = ap.parse_args()
    files = sorted(Path(a.images).glob("*.jpg")) + sorted(Path(a.images).glob("*.png"))
    out = Path(a.out); done = {}
    if out.is_file():
        for r in csv.DictReader(out.open()): done[r["image_id"]] = (float(r["x"]), float(r["y"]))
    def save():
        with out.open("w", newline="") as f:
            w = csv.writer(f); w.writerow(["image_id", "x", "y"])
            for k, (x, y) in sorted(done.items()): w.writerow([k, f"{x:.1f}", f"{y:.1f}"])
    for p in files:
        if p.stem in done: continue
        img = cv2.imread(str(p)); s = min(1.0, a.max_display / max(img.shape[:2])); show = cv2.resize(img, None, fx=s, fy=s)
        pt = []
        def cb(ev, x, y, *_):
            if ev == cv2.EVENT_LBUTTONDOWN: pt[:] = [(x, y)]
        cv2.namedWindow("fovea"); cv2.setMouseCallback("fovea", cb)
        while True:
            v = show.copy()
            if pt: cv2.drawMarker(v, pt[0], (0, 255, 0), cv2.MARKER_CROSS, 24, 2)
            cv2.putText(v, p.stem, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2); cv2.imshow("fovea", v)
            k = cv2.waitKey(30) & 0xFF
            if k in (ord("n"), 13) and pt: done[p.stem] = (pt[0][0] / s, pt[0][1] / s); save(); break
            if k == ord("s"): break
            if k == ord("u"): pt.clear()
            if k == ord("q"): save(); return
    save(); print(f"saved {len(done)} annotations to {out}")

if __name__ == "__main__": main()
