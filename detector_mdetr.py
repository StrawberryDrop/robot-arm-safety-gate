"""Text-prompted person detector: MDETR (Kamath et al., ICCV 2021) behind the same interface as the YOLO11n path.

detect(img_rgb_uint8) -> list of (x1, y1, x2, y2, conf) in pixels of the input image.
The text prompt is the multimodal part: change HRI_PROMPT (default "a person") to ground other phrases.

Setup (once):
  pip install transformers timm      (a recent transformers works; the repo's pin of 4.5.1 is too old)
  put pretrained_resnet101_checkpoint.pth in the mdetr-main folder (or set HRI_MDETR_CKPT)
Environment variables:
  HRI_MDETR_DIR   folder containing hubconf.py     (default: ../mdetr-main next to this project)
  HRI_MDETR_CKPT  path to the .pth checkpoint      (default: <HRI_MDETR_DIR>/pretrained_resnet101_checkpoint.pth)
  HRI_PROMPT      text phrase to ground            (default: "a person")
  HRI_MDETR_SIZE  short-side resize in pixels      (default: 480; the paper uses 800, smaller is faster)
"""
import os, sys, numpy as np, torch
import torchvision.transforms as T

HERE = os.path.dirname(os.path.abspath(__file__))


def _load_checkpoint(path):
    """The MDETR checkpoint was saved on Linux and pickles a PosixPath inside its stored args; on Windows that fails
    ('cannot instantiate PosixPath'). Map PosixPath to WindowsPath only while loading, then restore it."""
    import pathlib
    swap = os.name == "nt"
    if swap: saved = pathlib.PosixPath; pathlib.PosixPath = pathlib.WindowsPath
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    finally:
        if swap: pathlib.PosixPath = saved


def _dedupe(dets, iou_thr=0.5, contain_thr=0.7):
    """MDETR returns many overlapping boxes per object (whole body, head, torso...). The monitor locates a person by the
    bottom-centre of a box (foot point), so a head-only box would give a wrong floor position. Keep the highest-confidence
    box and drop any lower one that overlaps it (IoU) or lies mostly inside it (containment)."""
    kept = []
    for x1, y1, x2, y2, c in sorted(dets, key=lambda d: -d[4]):
        a = max(0.0, (x2 - x1) * (y2 - y1)); drop = False
        for k in kept:
            iw = max(0.0, min(x2, k[2]) - max(x1, k[0])); ih = max(0.0, min(y2, k[3]) - max(y1, k[1])); i = iw * ih
            ak = (k[2] - k[0]) * (k[3] - k[1])
            if i / (a + ak - i + 1e-9) > iou_thr or i / (a + 1e-9) > contain_thr: drop = True; break
        if not drop: kept.append((x1, y1, x2, y2, c))
    return kept


class MdetrDetector:
    def __init__(self, prompt=None, ckpt=None, mdetr_dir=None, size=None, device=None):
        self.prompt = prompt or os.environ.get("HRI_PROMPT", "a person")
        d = mdetr_dir or os.environ.get("HRI_MDETR_DIR") or os.path.join(HERE, "..", "mdetr-main")
        d = os.path.abspath(d)
        ckpt = ckpt or os.environ.get("HRI_MDETR_CKPT") or os.path.join(d, "pretrained_resnet101_checkpoint.pth")
        if not os.path.isfile(ckpt):
            raise FileNotFoundError(f"MDETR checkpoint not found: {ckpt}")
        if os.path.getsize(ckpt) < 1e9:
            raise RuntimeError(f"{ckpt} is only {os.path.getsize(ckpt)/1e6:.0f} MB - the download looks incomplete (expected ~3 GB)")
        if d not in sys.path: sys.path.insert(0, d)
        import hubconf                                             # from mdetr-main; builds the architecture
        if os.environ.get("HRI_THREADS"): torch.set_num_threads(int(os.environ["HRI_THREADS"]))
        self.dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = hubconf._make_detr("resnet101")
        sd = _load_checkpoint(ckpt)
        # newer transformers no longer keep the fixed 'position_ids' buffer; it is an index list, not a learned weight
        state = {k: v for k, v in sd["model"].items() if not k.endswith("embeddings.position_ids")}
        self.model.load_state_dict(state, strict=True); self.model.to(self.dev).eval()
        tok = self.model.transformer.tokenizer
        if not hasattr(tok, "batch_encode_plus"):   # removed in recent transformers; the plain call is equivalent
            tok.batch_encode_plus = lambda *a, **k: tok(*a, **k)
        self.size = int(size or os.environ.get("HRI_MDETR_SIZE", 480))
        self.tf = T.Compose([T.ToTensor(), T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

    @torch.no_grad()
    def detect(self, img, thr=0.05, prompt=None):
        """img: HxWx3 uint8 RGB. Returns [(x1,y1,x2,y2,conf)] in input pixels, conf = 1 - P(no object)."""
        H, W = img.shape[:2]
        s = self.size / min(H, W)
        x = torch.nn.functional.interpolate(self.tf(img)[None], size=(round(H * s), round(W * s)), mode="bilinear", align_corners=False).to(self.dev)
        cap = [prompt or self.prompt]
        cache = self.model(x, cap, encode_and_save=True)                              # step 1: encode image + text
        out = self.model(x, cap, encode_and_save=False, memory_cache=cache)           # step 2: decode boxes
        conf = 1 - out["pred_logits"].softmax(-1)[0, :, -1]
        cx, cy, bw, bh = out["pred_boxes"][0].unbind(-1)
        boxes = torch.stack([(cx - bw / 2) * W, (cy - bh / 2) * H, (cx + bw / 2) * W, (cy + bh / 2) * H], -1)
        keep = conf > thr
        return _dedupe([(*b.tolist(), float(c)) for b, c in zip(boxes[keep].cpu(), conf[keep].cpu())])


class DummyDetector:
    """Test double with the same interface: returns a fixed box. Lets the pipeline be exercised without weights."""
    def __init__(self, *a, **k): self.prompt = "dummy"
    def detect(self, img, thr=0.05, prompt=None):
        H, W = img.shape[:2]; return [(0.4 * W, 0.3 * H, 0.5 * W, 0.8 * H, 0.9)]
