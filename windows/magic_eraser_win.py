import sys
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageFilter, ImageOps
from PySide6.QtCore import QPointF, QRectF, Qt, QThread, Signal
from PySide6.QtGui import (
    QColor,
    QImage,
    QKeySequence,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QShortcut,
)
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)


def get_resource_path(filename: str) -> str:
    candidates = []
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.append(Path(meipass) / "Resources" / filename)
    candidates.append(Path(sys.executable).resolve().parent / "Resources" / filename)
    candidates.append(Path(__file__).resolve().parent.parent / "Resources" / filename)
    candidates.append(Path(__file__).resolve().parent / "Resources" / filename)
    for path in candidates:
        if path.is_file():
            return str(path)
    raise FileNotFoundError(
        f"Không tìm thấy file {filename} trong thư mục Resources."
    )


def pil_to_qpixmap(pil_img: Image.Image) -> QPixmap:
    rgba = pil_img.convert("RGBA")
    raw = rgba.tobytes("raw", "RGBA")
    qimg = QImage(
        raw,
        rgba.width,
        rgba.height,
        rgba.width * 4,
        QImage.Format.Format_RGBA8888,
    ).copy()
    return QPixmap.fromImage(qimg)


def dilate_mask_bool(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0 or mask.size == 0:
        return mask
    h, w = mask.shape
    padded_h = np.pad(mask.astype(np.int32), ((0, 0), (radius, radius)), mode="constant")
    prefix_h = np.concatenate(
        [np.zeros((h, 1), dtype=np.int32), np.cumsum(padded_h, axis=1)],
        axis=1,
    )
    horiz = (prefix_h[:, 2 * radius + 1 :] - prefix_h[:, :w]) > 0

    padded_v = np.pad(horiz.astype(np.int32), ((radius, radius), (0, 0)), mode="constant")
    prefix_v = np.concatenate(
        [np.zeros((1, w), dtype=np.int32), np.cumsum(padded_v, axis=0)],
        axis=0,
    )
    return (prefix_v[2 * radius + 1 :, :] - prefix_v[:h, :]) > 0


@dataclass
class EraseStroke:
    points: List[Tuple[float, float]]
    line_width: float


@dataclass
class DetectedObjectMask:
    mask_pil: Image.Image
    overlay_pixmap: QPixmap
    bounds: Tuple[float, float, float, float]


class SAMObjectDetector:
    def __init__(self) -> None:
        self.decoder_session: Optional[ort.InferenceSession] = None
        self.cached_id: Optional[str] = None
        self.cached_emb: Optional[np.ndarray] = None
        self.cached_w: int = 0
        self.cached_h: int = 0

    def invalidate_cache(self) -> None:
        self.cached_id = None
        self.cached_emb = None
        self.cached_w = 0
        self.cached_h = 0

    def release_sessions(self) -> None:
        self.decoder_session = None

    def _create_session(self, model_name: str) -> ort.InferenceSession:
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        path = get_resource_path(model_name)
        return ort.InferenceSession(path, sess_options=opts, providers=["CPUExecutionProvider"])

    def _get_decoder(self) -> ort.InferenceSession:
        if self.decoder_session is None:
            self.decoder_session = self._create_session("sam_mask_decoder_single.onnx")
        return self.decoder_session

    def _ensure_embeddings(
        self, pil_img: Image.Image, image_id: str
    ) -> Tuple[np.ndarray, int, int]:
        if (
            self.cached_id == image_id
            and self.cached_emb is not None
            and self.cached_w > 0
            and self.cached_h > 0
        ):
            return self.cached_emb, self.cached_w, self.cached_h

        orig_w, orig_h = pil_img.size
        scale = 1024.0 / max(1, max(orig_w, orig_h))
        enc_w = max(1, round(orig_w * scale))
        enc_h = max(1, round(orig_h * scale))

        resized = pil_img.convert("RGB").resize((enc_w, enc_h), Image.Resampling.BILINEAR)
        arr = np.array(resized, dtype=np.float32)

        enc_sess = self._create_session("mobile_sam_image_encoder.onnx")
        in_name = enc_sess.get_inputs()[0].name
        out_name = enc_sess.get_outputs()[0].name
        emb = enc_sess.run([out_name], {in_name: arr})[0]

        self.cached_id = image_id
        self.cached_emb = emb
        self.cached_w = enc_w
        self.cached_h = enc_h
        return emb, enc_w, enc_h

    def detect_point(
        self, pil_img: Image.Image, image_id: str, nx: float, ny: float
    ) -> Optional[DetectedObjectMask]:
        emb, enc_w, enc_h = self._ensure_embeddings(pil_img, image_id)
        pt_x = float(np.clip(nx, 0.0, 1.0) * enc_w)
        pt_y = float(np.clip(ny, 0.0, 1.0) * enc_h)
        coords = np.array([[[pt_x, pt_y]]], dtype=np.float32)
        labels = np.array([[1.0]], dtype=np.float32)
        return self._decode_mask(emb, enc_w, enc_h, coords, labels)

    def detect_box(
        self,
        pil_img: Image.Image,
        image_id: str,
        box: Tuple[float, float, float, float],
    ) -> Optional[DetectedObjectMask]:
        emb, enc_w, enc_h = self._ensure_embeddings(pil_img, image_id)
        bx, by, bw, bh = box
        x1 = float(np.clip(bx * enc_w, 0.0, max(0.0, enc_w - 4.0)))
        y1 = float(np.clip(by * enc_h, 0.0, max(0.0, enc_h - 4.0)))
        x2 = float(np.clip((bx + bw) * enc_w, x1 + 4.0, float(enc_w)))
        y2 = float(np.clip((by + bh) * enc_h, y1 + 4.0, float(enc_h)))
        coords = np.array([[[x1, y1], [x2, y2]]], dtype=np.float32)
        labels = np.array([[2.0, 3.0]], dtype=np.float32)
        return self._decode_mask(emb, enc_w, enc_h, coords, labels)

    def _decode_mask(
        self,
        emb: np.ndarray,
        enc_w: int,
        enc_h: int,
        coords: np.ndarray,
        labels: np.ndarray,
    ) -> Optional[DetectedObjectMask]:
        decoder = self._get_decoder()
        inputs = {
            "image_embeddings": emb.astype(np.float32),
            "point_coords": coords,
            "point_labels": labels,
            "mask_input": np.zeros((1, 1, 256, 256), dtype=np.float32),
            "has_mask_input": np.array([0.0], dtype=np.float32),
            "orig_im_size": np.array([float(enc_h), float(enc_w)], dtype=np.float32),
        }
        masks = decoder.run(["masks"], inputs)[0]
        logits = masks.reshape(-1)[: enc_h * enc_w].reshape(enc_h, enc_w)
        fg = logits > 0.0
        if not np.any(fg):
            return None

        ys, xs = np.where(fg)
        min_x, max_x = int(xs.min()), int(xs.max())
        min_y, max_y = int(ys.min()), int(ys.max())

        white_rgba = np.zeros((enc_h, enc_w, 4), dtype=np.uint8)
        white_rgba[fg] = [255, 255, 255, 255]
        mask_pil = Image.fromarray(white_rgba, mode="RGBA")

        tint_rgba = np.zeros((enc_h, enc_w, 4), dtype=np.uint8)
        tint_rgba[fg] = [239, 68, 68, 140]
        overlay_pixmap = pil_to_qpixmap(Image.fromarray(tint_rgba, mode="RGBA"))

        bounds = (
            min_x / enc_w,
            min_y / enc_h,
            (max_x - min_x + 1) / enc_w,
            (max_y - min_y + 1) / enc_h,
        )
        return DetectedObjectMask(
            mask_pil=mask_pil,
            overlay_pixmap=overlay_pixmap,
            bounds=bounds,
        )


class InpainterEngine:
    def __init__(self) -> None:
        self.active_model: Optional[str] = None
        self.active_session: Optional[ort.InferenceSession] = None

    def _get_session(self, model_key: str) -> ort.InferenceSession:
        if self.active_session is not None and self.active_model == model_key:
            return self.active_session

        self.active_session = None
        self.active_model = None
        filename = "migan_pipeline_v2.onnx" if model_key == "migan" else "lama_fp32.onnx"

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess = ort.InferenceSession(
            get_resource_path(filename),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self.active_model = model_key
        self.active_session = sess
        return sess

    def inpaint(
        self,
        image: Image.Image,
        strokes: List[EraseStroke],
        object_masks: List[DetectedObjectMask],
        model_key: str,
    ) -> Image.Image:
        session = self._get_session(model_key)
        full_res = image.convert("RGB")
        if model_key == "migan":
            return self._run_migan(session, full_res, strokes, object_masks)
        return self._run_lama(session, full_res, strokes, object_masks)

    def _render_mask(
        self,
        size: Tuple[int, int],
        crop_rect: Tuple[int, int, int, int],
        full_size: Tuple[int, int],
        strokes: List[EraseStroke],
        object_masks: List[DetectedObjectMask],
    ) -> np.ndarray:
        out_w, out_h = size
        cx1, cy1, cx2, cy2 = crop_rect
        crop_w = max(1, cx2 - cx1)
        crop_h = max(1, cy2 - cy1)
        full_w, full_h = full_size

        scale_x = out_w / crop_w
        scale_y = out_h / crop_h
        avg_scale = (scale_x + scale_y) * 0.5

        mask_img = Image.new("L", (out_w, out_h), 0)
        mapped_w = max(1, round(full_w * scale_x))
        mapped_h = max(1, round(full_h * scale_y))
        offset_x = round(-cx1 * scale_x)
        offset_y = round(-cy1 * scale_y)

        for obj in object_masks:
            alpha = obj.mask_pil.getchannel("A").resize(
                (mapped_w, mapped_h), Image.Resampling.BILINEAR
            )
            alpha_bin = alpha.point(lambda p: 255 if p > 127 else 0)
            mask_img.paste(255, (offset_x, offset_y), alpha_bin)

        draw = ImageDraw.Draw(mask_img)
        for stroke in strokes:
            if not stroke.points:
                continue
            full_lw = max(4.0, stroke.line_width * full_w)
            lw = max(2, round(full_lw * avg_scale))
            r = lw / 2.0

            pts = [
                (
                    (px * full_w - cx1) * scale_x,
                    (py * full_h - cy1) * scale_y,
                )
                for px, py in stroke.points
            ]
            if len(pts) == 1:
                x, y = pts[0]
                draw.ellipse([x - r, y - r, x + r, y + r], fill=255)
            else:
                draw.line(pts, fill=255, width=lw)
                for x, y in pts:
                    draw.ellipse([x - r, y - r, x + r, y + r], fill=255)

        return np.array(mask_img, dtype=np.uint8) > 0

    def _composite_crop(
        self,
        ai_crop: Image.Image,
        full_res: Image.Image,
        crop_rect: Tuple[int, int, int, int],
        dilated_mask: np.ndarray,
    ) -> Image.Image:
        cx1, cy1, cx2, cy2 = crop_rect
        crop_w = max(1, cx2 - cx1)
        crop_h = max(1, cy2 - cy1)

        resized_ai = ai_crop.resize((crop_w, crop_h), Image.Resampling.BILINEAR)
        mask_u8 = (dilated_mask.astype(np.uint8) * 255)
        mask_pil = Image.fromarray(mask_u8, mode="L").resize(
            (crop_w, crop_h), Image.Resampling.BILINEAR
        )
        feather = max(3.0, min(10.0, full_res.width * 0.0025))
        soft_mask = mask_pil.filter(ImageFilter.GaussianBlur(radius=feather))

        out = full_res.copy()
        out.paste(resized_ai, (cx1, cy1), soft_mask)
        return out

    def _run_migan(
        self,
        session: ort.InferenceSession,
        full_res: Image.Image,
        strokes: List[EraseStroke],
        object_masks: List[DetectedObjectMask],
    ) -> Image.Image:
        full_w, full_h = full_res.size
        max_dim = 2048
        needs_downscale = max(full_w, full_h) > max_dim
        if needs_downscale:
            scale = max_dim / max(full_w, full_h)
            work_w = max(1, int(full_w * scale))
            work_h = max(1, int(full_h * scale))
            work_img = full_res.resize((work_w, work_h), Image.Resampling.BILINEAR)
        else:
            work_w, work_h = full_w, full_h
            work_img = full_res

        erase_bool = self._render_mask(
            (work_w, work_h),
            (0, 0, work_w, work_h),
            (work_w, work_h),
            strokes,
            object_masks,
        )
        radius = (
            max(2, round(work_w * 0.004))
            if not object_masks
            else max(6, round(work_w * 0.012))
        )
        dilated = dilate_mask_bool(erase_bool, radius)

        migan_mask = np.where(dilated, 0, 255).astype(np.uint8)[None, None, :, :]
        img_nchw = np.transpose(np.array(work_img, dtype=np.uint8), (2, 0, 1))[None, :, :, :]

        out = session.run(["result"], {"image": img_nchw, "mask": migan_mask})[0]
        rgb = np.transpose(out[0], (1, 2, 0)).astype(np.uint8)
        ai_result = Image.fromarray(rgb, mode="RGB")

        if needs_downscale:
            return self._composite_crop(
                ai_result, full_res, (0, 0, full_w, full_h), dilated
            )
        return ai_result

    def _compute_lama_crop(
        self,
        full_size: Tuple[int, int],
        strokes: List[EraseStroke],
        object_masks: List[DetectedObjectMask],
    ) -> Tuple[int, int, int, int]:
        w, h = full_size
        min_x, max_x = float(w), 0.0
        min_y, max_y = float(h), 0.0

        for stroke in strokes:
            half_w = max(4.0, stroke.line_width * w) * 0.7 + 16.0
            for nx, ny in stroke.points:
                px, py = nx * w, ny * h
                min_x = min(min_x, px - half_w)
                max_x = max(max_x, px + half_w)
                min_y = min(min_y, py - half_w)
                max_y = max(max_y, py + half_w)

        pad = max(32.0, w * 0.03)
        for obj in object_masks:
            bx, by, bw, bh = obj.bounds
            min_x = min(min_x, bx * w - pad)
            max_x = max(max_x, (bx + bw) * w + pad)
            min_y = min(min_y, by * h - pad)
            max_y = max(max_y, (by + bh) * h + pad)

        min_x = max(0.0, min_x)
        min_y = max(0.0, min_y)
        max_x = min(float(w), max_x)
        max_y = min(float(h), max_y)

        box_w = max(1.0, max_x - min_x)
        box_h = max(1.0, max_y - min_y)
        cx = (min_x + max_x) * 0.5
        cy = (min_y + max_y) * 0.5

        side = max(512.0, max(box_w, box_h) * 2.1)
        crop_w = min(float(w), side)
        crop_h = min(float(h), side)

        ox = min(max(0.0, cx - crop_w * 0.5), w - crop_w)
        oy = min(max(0.0, cy - crop_h * 0.5), h - crop_h)
        x1 = int(ox)
        y1 = int(oy)
        x2 = x1 + max(1, int(crop_w))
        y2 = y1 + max(1, int(crop_h))
        return (x1, y1, x2, y2)

    def _run_lama(
        self,
        session: ort.InferenceSession,
        full_res: Image.Image,
        strokes: List[EraseStroke],
        object_masks: List[DetectedObjectMask],
    ) -> Image.Image:
        side = 512
        crop_rect = self._compute_lama_crop(full_res.size, strokes, object_masks)
        cropped = full_res.crop(crop_rect).resize((side, side), Image.Resampling.BILINEAR)

        erase_bool = self._render_mask(
            (side, side), crop_rect, full_res.size, strokes, object_masks
        )
        radius = 4 if not object_masks else 12
        dilated = dilate_mask_bool(erase_bool, radius)

        mask_f = dilated.astype(np.float32)[None, None, :, :]
        img_f = (
            np.transpose(np.array(cropped, dtype=np.float32), (2, 0, 1)) / 255.0
        )[None, :, :, :]

        in_names = [inp.name for inp in session.get_inputs()]
        out_name = session.get_outputs()[0].name
        img_key = "image" if "image" in in_names else in_names[0]
        mask_key = "mask" if "mask" in in_names else in_names[1]

        out = session.run([out_name], {img_key: img_f, mask_key: mask_f})[0]
        rgb = np.clip(np.transpose(out[0], (1, 2, 0)), 0.0, 255.0).astype(np.uint8)
        ai_crop = Image.fromarray(rgb, mode="RGB")
        return self._composite_crop(ai_crop, full_res, crop_rect, dilated)


class AIWorker(QThread):
    mask_ready = Signal(object)
    image_ready = Signal(object)
    failed = Signal(str)

    def __init__(self, task_fn) -> None:
        super().__init__()
        self.task_fn = task_fn

    def run(self) -> None:
        try:
            kind, result = self.task_fn()
            if kind == "mask":
                self.mask_ready.emit(result)
            else:
                self.image_ready.emit(result)
        except Exception as exc:
            self.failed.emit(str(exc))


class CanvasWidget(QWidget):
    stroke_committed = Signal(object)
    tap_detected = Signal(float, float)
    box_detected = Signal(tuple)
    zoom_changed = Signal(float)

    def __init__(self) -> None:
        super().__init__()
        self.setMouseTracking(True)
        self.image_pixmap: Optional[QPixmap] = None
        self.original_pixmap: Optional[QPixmap] = None
        self.show_original: bool = False
        self.strokes: List[EraseStroke] = []
        self.current_stroke: Optional[EraseStroke] = None
        self.detected_masks: List[DetectedObjectMask] = []
        self.lasso_points: List[Tuple[float, float]] = []

        self.mode: str = "brush"
        self.brush_ratio: float = 0.045
        self.zoom_scale: float = 1.0
        self.pan_x: float = 0.0
        self.pan_y: float = 0.0

        self.is_panning: bool = False
        self.pan_last_pos: Optional[QPointF] = None
        self.mouse_pos: Optional[QPointF] = None
        self.locked: bool = False

    def set_images(
        self, active: Optional[QPixmap], original: Optional[QPixmap]
    ) -> None:
        self.image_pixmap = active
        self.original_pixmap = original
        self.update()

    def reset_zoom(self) -> None:
        self.zoom_scale = 1.0
        self.pan_x = 0.0
        self.pan_y = 0.0
        self.zoom_changed.emit(self.zoom_scale)
        self.update()

    def _base_fitted_size(self) -> Tuple[float, float]:
        if self.image_pixmap is None or self.image_pixmap.isNull():
            return 0.0, 0.0
        iw = float(self.image_pixmap.width())
        ih = float(self.image_pixmap.height())
        cw = max(1.0, float(self.width()) - 24.0)
        ch = max(1.0, float(self.height()) - 24.0)
        ratio = min(cw / iw, ch / ih)
        return iw * ratio, ih * ratio

    def _image_rect(self) -> QRectF:
        bw, bh = self._base_fitted_size()
        if bw <= 0 or bh <= 0:
            return QRectF()
        dw = bw * self.zoom_scale
        dh = bh * self.zoom_scale
        cx = self.width() * 0.5 + self.pan_x
        cy = self.height() * 0.5 + self.pan_y
        return QRectF(cx - dw * 0.5, cy - dh * 0.5, dw, dh)

    def _to_norm(self, pos: QPointF) -> Tuple[float, float]:
        rect = self._image_rect()
        if rect.width() <= 0 or rect.height() <= 0:
            return 0.0, 0.0
        nx = min(max((pos.x() - rect.left()) / rect.width(), 0.0), 1.0)
        ny = min(max((pos.y() - rect.top()) / rect.height(), 0.0), 1.0)
        return nx, ny

    def wheelEvent(self, event) -> None:
        if self.image_pixmap is None or self.locked:
            return
        delta = event.angleDelta().y()
        if delta == 0:
            return
        factor = 1.15 if delta > 0 else (1.0 / 1.15)
        new_scale = min(max(self.zoom_scale * factor, 1.0), 8.0)
        if new_scale <= 1.02:
            self.reset_zoom()
            return
        self.zoom_scale = new_scale
        self.zoom_changed.emit(self.zoom_scale)
        self.update()

    def mousePressEvent(self, event) -> None:
        if self.image_pixmap is None or self.locked:
            return
        pos = event.position()
        self.mouse_pos = pos

        if (
            event.button() in (Qt.MouseButton.RightButton, Qt.MouseButton.MiddleButton)
            or (event.button() == Qt.MouseButton.LeftButton and self.mode == "zoom")
        ):
            self.is_panning = True
            self.pan_last_pos = pos
            return

        if event.button() == Qt.MouseButton.LeftButton:
            pt = self._to_norm(pos)
            if self.mode == "brush":
                self.current_stroke = EraseStroke([pt], self.brush_ratio)
                self.update()
            elif self.mode == "objectTap":
                self.lasso_points = [pt]
                self.update()

    def mouseMoveEvent(self, event) -> None:
        pos = event.position()
        self.mouse_pos = pos
        if self.is_panning and self.pan_last_pos is not None:
            dx = pos.x() - self.pan_last_pos.x()
            dy = pos.y() - self.pan_last_pos.y()
            self.pan_x += dx
            self.pan_y += dy
            self.pan_last_pos = pos
            self.update()
            return

        if self.locked or self.image_pixmap is None:
            self.update()
            return

        if event.buttons() & Qt.MouseButton.LeftButton:
            pt = self._to_norm(pos)
            if self.mode == "brush" and self.current_stroke is not None:
                self.current_stroke.points.append(pt)
            elif self.mode == "objectTap":
                self.lasso_points.append(pt)
        self.update()

    def mouseReleaseEvent(self, event) -> None:
        if self.is_panning:
            self.is_panning = False
            self.pan_last_pos = None
            return

        if self.locked or self.image_pixmap is None:
            self.current_stroke = None
            self.lasso_points.clear()
            return

        if event.button() == Qt.MouseButton.LeftButton:
            if self.mode == "brush" and self.current_stroke is not None:
                finished = self.current_stroke
                self.current_stroke = None
                self.stroke_committed.emit(finished)
                self.update()
            elif self.mode == "objectTap":
                pts = list(self.lasso_points)
                self.lasso_points.clear()
                self.update()
                end_x, end_y = self._to_norm(event.position())
                if not pts:
                    self.tap_detected.emit(end_x, end_y)
                    return
                xs = [p[0] for p in pts]
                ys = [p[1] for p in pts]
                min_x, max_x = min(xs), max(xs)
                min_y, max_y = min(ys), max(ys)
                rect = self._image_rect()
                box_w = (max_x - min_x) * rect.width()
                box_h = (max_y - min_y) * rect.height()
                if max(box_w, box_h) >= 18.0:
                    self.box_detected.emit(
                        (min_x, min_y, max(0.01, max_x - min_x), max(0.01, max_y - min_y))
                    )
                else:
                    self.tap_detected.emit(end_x, end_y)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.fillRect(self.rect(), QColor("#0D0F14"))

        pix = (
            self.original_pixmap
            if (self.show_original and self.original_pixmap is not None)
            else self.image_pixmap
        )
        if pix is None or pix.isNull():
            painter.setPen(QColor("#9CA3AF"))
            painter.drawText(
                self.rect(),
                Qt.AlignmentFlag.AlignCenter,
                "Bấm 'Mở ảnh' để bắt đầu xóa vật thể",
            )
            return

        rect = self._image_rect()
        painter.drawPixmap(rect.toRect(), pix)

        if not self.show_original:
            for item in self.detected_masks:
                painter.drawPixmap(rect.toRect(), item.overlay_pixmap)

            all_strokes = list(self.strokes)
            if self.current_stroke is not None:
                all_strokes.append(self.current_stroke)

            stroke_color = QColor(239, 68, 68, 145)
            for stroke in all_strokes:
                if not stroke.points:
                    continue
                lw = max(4.0, stroke.line_width * rect.width())
                if len(stroke.points) == 1:
                    nx, ny = stroke.points[0]
                    cx = rect.left() + nx * rect.width()
                    cy = rect.top() + ny * rect.height()
                    painter.setPen(Qt.PenStyle.NoPen)
                    painter.setBrush(stroke_color)
                    painter.drawEllipse(QPointF(cx, cy), lw * 0.5, lw * 0.5)
                else:
                    path = QPainterPath()
                    x0 = rect.left() + stroke.points[0][0] * rect.width()
                    y0 = rect.top() + stroke.points[0][1] * rect.height()
                    path.moveTo(x0, y0)
                    for nx, ny in stroke.points[1:]:
                        path.lineTo(
                            rect.left() + nx * rect.width(),
                            rect.top() + ny * rect.height(),
                        )
                    pen = QPen(
                        stroke_color,
                        lw,
                        Qt.PenStyle.SolidLine,
                        Qt.PenCapStyle.RoundCap,
                        Qt.PenJoinStyle.RoundJoin,
                    )
                    painter.setBrush(Qt.BrushStyle.NoBrush)
                    painter.setPen(pen)
                    painter.drawPath(path)

            if len(self.lasso_points) > 1:
                lpath = QPainterPath()
                lpath.moveTo(
                    rect.left() + self.lasso_points[0][0] * rect.width(),
                    rect.top() + self.lasso_points[0][1] * rect.height(),
                )
                for nx, ny in self.lasso_points[1:]:
                    lpath.lineTo(
                        rect.left() + nx * rect.width(),
                        rect.top() + ny * rect.height(),
                    )
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.setPen(
                    QPen(
                        QColor(34, 211, 238, 120),
                        8.0,
                        Qt.PenStyle.SolidLine,
                        Qt.PenCapStyle.RoundCap,
                        Qt.PenJoinStyle.RoundJoin,
                    )
                )
                painter.drawPath(lpath)
                painter.setPen(
                    QPen(
                        QColor(255, 255, 255, 240),
                        2.5,
                        Qt.PenStyle.SolidLine,
                        Qt.PenCapStyle.RoundCap,
                        Qt.PenJoinStyle.RoundJoin,
                    )
                )
                painter.drawPath(lpath)

        if (
            self.mode == "brush"
            and not self.locked
            and self.mouse_pos is not None
            and rect.contains(self.mouse_pos)
        ):
            diameter = max(4.0, self.brush_ratio * rect.width())
            painter.setBrush(QColor(239, 68, 68, 35))
            painter.setPen(QPen(QColor(255, 255, 255, 220), 1.5))
            painter.drawEllipse(self.mouse_pos, diameter * 0.5, diameter * 0.5)


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Magic Eraser - Windows 11")
        self.resize(1180, 780)

        self.sam = SAMObjectDetector()
        self.inpainter = InpainterEngine()
        self.worker: Optional[AIWorker] = None

        self.original_pil: Optional[Image.Image] = None
        self.original_pix: Optional[QPixmap] = None
        self.source_ext: str = ".jpg"
        self.history: List[Tuple[Image.Image, QPixmap]] = []
        self.history_idx: int = -1
        self.image_token: str = ""
        self.max_history = 10

        self.strokes: List[EraseStroke] = []
        self.redo_strokes: List[EraseStroke] = []
        self.masks: List[DetectedObjectMask] = []
        self.redo_masks: List[DetectedObjectMask] = []
        self.undo_stack: List[str] = []
        self.redo_stack: List[str] = []

        self._build_ui()
        self._apply_dark_theme()

        QShortcut(QKeySequence("Ctrl+Z"), self).activated.connect(self.undo_action)
        QShortcut(QKeySequence("Ctrl+Y"), self).activated.connect(self.redo_action)

    def _build_ui(self) -> None:
        root = QWidget()
        self.setCentralWidget(root)
        main_layout = QVBoxLayout(root)
        main_layout.setContentsMargins(10, 10, 10, 10)
        main_layout.setSpacing(8)

        # Thanh công cụ trên
        top_bar = QHBoxLayout()
        self.btn_open = QPushButton("Mở ảnh")
        self.btn_open.clicked.connect(self.open_image)
        self.btn_save = QPushButton("Lưu ảnh")
        self.btn_save.clicked.connect(self.save_image)
        self.btn_compare = QPushButton("Giữ để xem ảnh gốc")
        self.btn_compare.pressed.connect(lambda: self._toggle_compare(True))
        self.btn_compare.released.connect(lambda: self._toggle_compare(False))
        self.btn_reset_zoom = QPushButton("Thu gọn (100%)")
        self.btn_reset_zoom.clicked.connect(self.reset_zoom)
        self.status_lbl = QLabel("Sẵn sàng")

        top_bar.addWidget(self.btn_open)
        top_bar.addWidget(self.btn_save)
        top_bar.addStretch()
        top_bar.addWidget(self.status_lbl)
        top_bar.addStretch()
        top_bar.addWidget(self.btn_reset_zoom)
        top_bar.addWidget(self.btn_compare)
        main_layout.addLayout(top_bar)

        # Khung ảnh
        self.canvas = CanvasWidget()
        self.canvas.stroke_committed.connect(self.on_stroke_committed)
        self.canvas.tap_detected.connect(self.on_tap_detect)
        self.canvas.box_detected.connect(self.on_box_detect)
        self.canvas.zoom_changed.connect(self.on_zoom_changed)
        main_layout.addWidget(self.canvas, stretch=1)

        # Bảng điều khiển dưới
        panel = QFrame()
        panel.setObjectName("ControlPanel")
        p_layout = QVBoxLayout(panel)
        p_layout.setContentsMargins(12, 10, 12, 10)
        p_layout.setSpacing(8)

        row1 = QHBoxLayout()
        row1.addWidget(QLabel("Mô hình AI:"))
        self.rb_migan = QRadioButton("MI-GAN (Nhanh)")
        self.rb_lama = QRadioButton("LaMa (Nền khó)")
        self.rb_migan.setChecked(True)
        model_grp = QButtonGroup(self)
        model_grp.addButton(self.rb_migan)
        model_grp.addButton(self.rb_lama)
        row1.addWidget(self.rb_migan)
        row1.addWidget(self.rb_lama)

        row1.addSpacing(24)
        row1.addWidget(QLabel("Chế độ:"))
        self.rb_brush = QRadioButton("Tô nét")
        self.rb_sam = QRadioButton("Khoanh / Chạm")
        self.rb_zoom = QRadioButton("Zoom")
        self.rb_brush.setChecked(True)
        mode_grp = QButtonGroup(self)
        mode_grp.addButton(self.rb_brush)
        mode_grp.addButton(self.rb_sam)
        mode_grp.addButton(self.rb_zoom)
        self.rb_brush.toggled.connect(lambda on: on and self._set_mode("brush"))
        self.rb_sam.toggled.connect(lambda on: on and self._set_mode("objectTap"))
        self.rb_zoom.toggled.connect(lambda on: on and self._set_mode("zoom"))
        row1.addWidget(self.rb_brush)
        row1.addWidget(self.rb_sam)
        row1.addWidget(self.rb_zoom)
        row1.addStretch()
        p_layout.addLayout(row1)

        row2 = QHBoxLayout()
        row2.addWidget(QLabel("Cỡ nét:"))
        self.slider_brush = QSlider(Qt.Orientation.Horizontal)
        self.slider_brush.setRange(10, 120)
        self.slider_brush.setValue(45)
        self.slider_brush.valueChanged.connect(self._on_brush_slider)
        self.slider_brush.setMaximumWidth(260)
        row2.addWidget(self.slider_brush)

        self.hint_lbl = QLabel("Cuộn chuột để Zoom • Chuột phải để kéo")
        self.hint_lbl.setStyleSheet("color: #9CA3AF; font-size: 12px;")
        row2.addWidget(self.hint_lbl)
        row2.addStretch()

        self.btn_undo = QPushButton("Hoàn tác (Ctrl+Z)")
        self.btn_undo.clicked.connect(self.undo_action)
        self.btn_redo = QPushButton("Làm lại (Ctrl+Y)")
        self.btn_redo.clicked.connect(self.redo_action)
        self.btn_clear = QPushButton("Xóa vùng")
        self.btn_clear.clicked.connect(self.clear_selections)
        self.btn_erase = QPushButton("Xóa ngay")
        self.btn_erase.setObjectName("PrimaryBtn")
        self.btn_erase.clicked.connect(self.run_erase)

        row2.addWidget(self.btn_undo)
        row2.addWidget(self.btn_redo)
        row2.addWidget(self.btn_clear)
        row2.addWidget(self.btn_erase)
        p_layout.addLayout(row2)

        main_layout.addWidget(panel)
        self._refresh_buttons()

    def _apply_dark_theme(self) -> None:
        self.setStyleSheet(
            """
            QMainWindow, QWidget { background: #111318; color: #F3F4F6; font-family: "Segoe UI"; }
            QFrame#ControlPanel { background: #181B22; border-radius: 10px; }
            QPushButton {
                background: #262A34; border: 1px solid #353B48;
                border-radius: 8px; padding: 7px 14px; font-weight: 600;
            }
            QPushButton:hover { background: #313644; }
            QPushButton:disabled { color: #6B7280; background: #1C1F26; }
            QPushButton#PrimaryBtn {
                background: #2563EB; border: none; color: white; padding: 8px 20px;
            }
            QPushButton#PrimaryBtn:hover { background: #1D4ED8; }
            QPushButton#PrimaryBtn:disabled { background: #374151; color: #9CA3AF; }
            """
        )

    def _refresh_buttons(self) -> None:
        has_img = 0 <= self.history_idx < len(self.history)
        has_mask = bool(self.strokes or self.masks)
        busy = self.worker is not None and self.worker.isRunning()

        self.btn_open.setEnabled(not busy)
        self.btn_save.setEnabled(has_img and not busy)
        self.btn_compare.setEnabled(self.history_idx > 0 and not busy)
        self.btn_reset_zoom.setVisible(self.canvas.zoom_scale > 1.02)
        self.btn_undo.setEnabled(
            (bool(self.undo_stack) or self.history_idx > 0) and not busy
        )
        self.btn_redo.setEnabled(
            (bool(self.redo_stack) or self.history_idx < len(self.history) - 1)
            and not busy
        )
        self.btn_clear.setEnabled(has_mask and not busy)
        self.btn_erase.setEnabled(has_img and has_mask and not busy)

    def _set_busy(self, busy: bool, msg: str = "Sẵn sàng") -> None:
        self.canvas.locked = busy
        self.status_lbl.setText(msg)
        self._refresh_buttons()

    def _set_mode(self, mode: str) -> None:
        self.canvas.mode = mode
        self.canvas.current_stroke = None
        self.canvas.lasso_points.clear()
        self.canvas.update()

    def _on_brush_slider(self, val: int) -> None:
        self.canvas.brush_ratio = val / 1000.0
        self.canvas.update()

    def _toggle_compare(self, show: bool) -> None:
        self.canvas.show_original = show
        self.canvas.update()

    def reset_zoom(self) -> None:
        self.canvas.reset_zoom()

    def on_zoom_changed(self, scale: float) -> None:
        self._refresh_buttons()

    def open_image(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Chọn ảnh",
            "",
            "Ảnh (*.png *.jpg *.jpeg *.webp *.bmp)",
        )
        if not path:
            return
        try:
            pil_img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        except Exception as exc:
            QMessageBox.warning(self, "Lỗi", f"Không đọc được ảnh: {exc}")
            return

        self.sam.invalidate_cache()
        self.original_pil = pil_img
        self.original_pix = pil_to_qpixmap(pil_img)
        self.source_ext = Path(path).suffix.lower()
        self.history = [(pil_img, self.original_pix)]
        self.history_idx = 0
        self.image_token = str(uuid.uuid4())
        self.clear_selections()
        self.canvas.set_images(self.original_pix, self.original_pix)
        self.canvas.reset_zoom()
        self.status_lbl.setText(f"Đã mở ảnh ({pil_img.width}x{pil_img.height})")
        self._refresh_buttons()

    def save_image(self) -> None:
        if not (0 <= self.history_idx < len(self.history)):
            return
        active_pil = self.history[self.history_idx][0]
        default_ext = "png" if self.source_ext == ".png" else "jpg"
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Lưu ảnh",
            f"MagicEraser_edited.{default_ext}",
            "PNG (*.png);;JPEG (*.jpg *.jpeg);;WebP (*.webp)",
        )
        if not path:
            return
        try:
            ext = Path(path).suffix.lower()
            if ext in (".jpg", ".jpeg"):
                active_pil.save(path, quality=95)
            else:
                active_pil.save(path)
            QMessageBox.information(self, "Thành công", "Đã lưu ảnh thành công!")
        except Exception as exc:
            QMessageBox.warning(self, "Lỗi", f"Không lưu được ảnh: {exc}")

    def _clear_redo(self) -> None:
        self.redo_strokes.clear()
        self.redo_masks.clear()
        self.redo_stack.clear()

    def clear_selections(self) -> None:
        self.strokes.clear()
        self.masks.clear()
        self.undo_stack.clear()
        self._clear_redo()
        self._sync_canvas_masks()

    def _sync_canvas_masks(self) -> None:
        self.canvas.strokes = list(self.strokes)
        self.canvas.detected_masks = list(self.masks)
        self.canvas.update()
        self._refresh_buttons()

    def on_stroke_committed(self, stroke: EraseStroke) -> None:
        self.strokes.append(stroke)
        self.undo_stack.append("stroke")
        self._clear_redo()
        self._sync_canvas_masks()

    def undo_action(self) -> None:
        if self.worker is not None and self.worker.isRunning():
            return
        if self.undo_stack:
            kind = self.undo_stack.pop()
            if kind == "stroke" and self.strokes:
                self.redo_strokes.append(self.strokes.pop())
                self.redo_stack.append("stroke")
            elif kind == "mask" and self.masks:
                self.redo_masks.append(self.masks.pop())
                self.redo_stack.append("mask")
            self._sync_canvas_masks()
        elif self.history_idx > 0:
            self.history_idx -= 1
            self.image_token = str(uuid.uuid4())
            self.canvas.set_images(self.history[self.history_idx][1], self.original_pix)
            self._refresh_buttons()

    def redo_action(self) -> None:
        if self.worker is not None and self.worker.isRunning():
            return
        if self.redo_stack:
            kind = self.redo_stack.pop()
            if kind == "stroke" and self.redo_strokes:
                self.strokes.append(self.redo_strokes.pop())
                self.undo_stack.append("stroke")
            elif kind == "mask" and self.redo_masks:
                self.masks.append(self.redo_masks.pop())
                self.undo_stack.append("mask")
            self._sync_canvas_masks()
        elif self.history_idx < len(self.history) - 1:
            self.history_idx += 1
            self.image_token = str(uuid.uuid4())
            self.canvas.set_images(self.history[self.history_idx][1], self.original_pix)
            self._refresh_buttons()

    def on_tap_detect(self, nx: float, ny: float) -> None:
        if not (0 <= self.history_idx < len(self.history)):
            return
        img = self.history[self.history_idx][0]
        token = self.image_token
        self._set_busy(True, "MobileSAM đang nhận diện vật thể...")

        def work():
            mask = self.sam.detect_point(img, token, nx, ny)
            return "mask", (token, mask)

        self._run_worker(work)

    def on_box_detect(self, box: tuple) -> None:
        if not (0 <= self.history_idx < len(self.history)):
            return
        img = self.history[self.history_idx][0]
        token = self.image_token
        self._set_busy(True, "MobileSAM đang khoanh vùng vật thể...")

        def work():
            mask = self.sam.detect_box(img, token, box)
            return "mask", (token, mask)

        self._run_worker(work)

    def run_erase(self) -> None:
        if not (0 <= self.history_idx < len(self.history)):
            return
        if not (self.strokes or self.masks):
            return
        img = self.history[self.history_idx][0]
        strokes_copy = list(self.strokes)
        masks_copy = list(self.masks)
        model_key = "migan" if self.rb_migan.isChecked() else "lama"
        label = "MI-GAN" if model_key == "migan" else "LaMa"
        self._set_busy(True, f"{label} đang xóa vật thể...")

        def work():
            self.sam.release_sessions()
            out_pil = self.inpainter.inpaint(img, strokes_copy, masks_copy, model_key)
            return "image", out_pil

        self._run_worker(work)

    def _run_worker(self, fn) -> None:
        self.worker = AIWorker(fn)
        self.worker.mask_ready.connect(self._on_mask_ready)
        self.worker.image_ready.connect(self._on_image_ready)
        self.worker.failed.connect(self._on_worker_failed)
        self.worker.start()

    def _on_mask_ready(self, payload) -> None:
        token, mask = payload
        self._set_busy(False, "Sẵn sàng")
        if token != self.image_token:
            return
        if mask is None:
            QMessageBox.information(
                self,
                "Thông báo",
                "Không tách được vật thể tại đây. Hãy thử khoanh gọn hoặc Tô nét.",
            )
            return
        self.masks.append(mask)
        self.undo_stack.append("mask")
        self._clear_redo()
        self._sync_canvas_masks()

    def _on_image_ready(self, out_pil: Image.Image) -> None:
        pix = pil_to_qpixmap(out_pil)
        if self.history_idx < len(self.history) - 1:
            self.history = self.history[: self.history_idx + 1]
        self.history.append((out_pil, pix))
        if len(self.history) > self.max_history:
            self.history.pop(0)
        self.history_idx = len(self.history) - 1
        self.image_token = str(uuid.uuid4())
        self.canvas.set_images(pix, self.original_pix)
        self.clear_selections()
        self._set_busy(False, "Đã xóa xong!")

    def _on_worker_failed(self, err: str) -> None:
        self._set_busy(False, "Lỗi")
        QMessageBox.warning(self, "Lỗi xử lý AI", err)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = MainWindow()
    win.show()
    sys.exit(app.exec())
