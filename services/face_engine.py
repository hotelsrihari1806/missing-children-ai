"""Face detection + recognition using two small ONNX models (CPU only).

  * det_500m.onnx   - SCRFD face detector (finds faces + 5 landmarks)
  * w600k_mbf.onnx  - ArcFace MobileFaceNet (turns an aligned face into a 512-number embedding)

Two photos of the same person produce embeddings that point in nearly the same
direction, so we compare them with cosine similarity.
"""
import os
import threading
import cv2
import numpy as np
import onnxruntime as ort

MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "face_models")

# Standard 5-point template used by ArcFace for a 112x112 aligned crop.
_TEMPLATE = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366],
                      [41.5493, 92.3655], [70.7299, 92.2041]], dtype=np.float32)


class FaceEngine:
    DET_SIZE = 640
    STRIDES = (8, 16, 32)

    def __init__(self):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        prov = ["CPUExecutionProvider"]
        self.det = ort.InferenceSession(os.path.join(MODEL_DIR, "det_500m.onnx"), opts, providers=prov)
        self.rec = ort.InferenceSession(os.path.join(MODEL_DIR, "w600k_mbf.onnx"), opts, providers=prov)
        self._lock = threading.Lock()
        self._anchors = {}

    # ---------- detection ----------
    def _centers(self, h, w, stride):
        key = (h, w, stride)
        if key not in self._anchors:
            ys, xs = np.mgrid[:h, :w]
            c = np.stack([xs, ys], -1).reshape(-1, 2).astype(np.float32) * stride
            self._anchors[key] = np.repeat(c, 2, axis=0)  # 2 anchors per cell
        return self._anchors[key]

    def detect(self, bgr, thresh=0.5):
        """Return list of dicts {box:(x1,y1,x2,y2), kps:(5,2), score} sorted by area (largest first)."""
        h0, w0 = bgr.shape[:2]
        scale = self.DET_SIZE / max(h0, w0)
        nw, nh = int(round(w0 * scale)), int(round(h0 * scale))
        canvas = np.zeros((self.DET_SIZE, self.DET_SIZE, 3), np.uint8)
        canvas[:nh, :nw] = cv2.resize(bgr, (nw, nh))
        blob = cv2.dnn.blobFromImage(canvas, 1 / 128.0, (self.DET_SIZE, self.DET_SIZE),
                                     (127.5, 127.5, 127.5), swapRB=True)
        with self._lock:
            outs = self.det.run(None, {self.det.get_inputs()[0].name: blob})
        boxes, kpss, scores = [], [], []
        for i, stride in enumerate(self.STRIDES):
            sc, bb, kp = outs[i], outs[i + 3] * stride, outs[i + 6] * stride
            g = self.DET_SIZE // stride
            ctr = self._centers(g, g, stride)
            keep = np.where(sc[:, 0] >= thresh)[0]
            if keep.size == 0:
                continue
            c, b, k = ctr[keep], bb[keep], kp[keep]
            boxes.append(np.stack([c[:, 0] - b[:, 0], c[:, 1] - b[:, 1], c[:, 0] + b[:, 2], c[:, 1] + b[:, 3]], 1))
            kpss.append(np.stack([np.stack([c[:, 0] + k[:, 2 * j], c[:, 1] + k[:, 2 * j + 1]], 1) for j in range(5)], 1))
            scores.append(sc[keep, 0])
        if not boxes:
            return []
        boxes, kpss, scores = np.vstack(boxes) / scale, np.vstack(kpss) / scale, np.concatenate(scores)
        idx = cv2.dnn.NMSBoxes([[float(a), float(b), float(c - a), float(d - b)] for a, b, c, d in boxes],
                               scores.tolist(), thresh, 0.4)
        faces = []
        for i in np.array(idx).flatten():
            x1, y1, x2, y2 = boxes[i]
            faces.append({"box": (max(0, x1), max(0, y1), min(w0, x2), min(h0, y2)),
                          "kps": kpss[i], "score": float(scores[i])})
        faces.sort(key=lambda f: (f["box"][2] - f["box"][0]) * (f["box"][3] - f["box"][1]), reverse=True)
        return faces

    # ---------- recognition ----------
    def embed(self, bgr, face):
        M, _ = cv2.estimateAffinePartial2D(face["kps"].astype(np.float32), _TEMPLATE, method=cv2.LMEDS)
        if M is None:
            return None
        crop = cv2.warpAffine(bgr, M, (112, 112), borderValue=0.0)
        blob = cv2.dnn.blobFromImage(crop, 1 / 127.5, (112, 112), (127.5, 127.5, 127.5), swapRB=True)
        with self._lock:
            e = self.rec.run(None, {self.rec.get_inputs()[0].name: blob})[0][0]
        return (e / (np.linalg.norm(e) + 1e-9)).astype(np.float32)

    def analyze(self, bgr):
        """Return (embedding, info) for the largest face, or (None, reason)."""
        faces = self.detect(bgr)
        if not faces:
            return None, {"ok": False, "reason": "No face found. Use a clear, front-facing photo with good light."}
        f = faces[0]
        x1, y1, x2, y2 = f["box"]
        fw = x2 - x1
        info = {"ok": True, "faces": len(faces), "det_score": round(f["score"], 3), "face_px": int(fw), "box": [int(v) for v in f["box"]]}
        if fw < 60:
            info.update(ok=False, reason="The face is too small. Use a closer photo (face at least 60 px wide).")
            return None, info
        emb = self.embed(bgr, f)
        if emb is None:
            info.update(ok=False, reason="Could not align the face. Try another photo.")
            return None, info
        if len(faces) > 1:
            info["note"] = "Several faces found; the largest one is used."
        return emb, info


def cosine(a, b):
    return float(np.dot(a, b))


_engine = None
_engine_lock = threading.Lock()


def get_engine():
    global _engine
    with _engine_lock:
        if _engine is None:
            _engine = FaceEngine()
    return _engine
