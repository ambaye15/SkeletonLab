"""Adapter for the existing PRISM array and episode entry points."""

import numpy as np
import cv2
from .engine import pair, grid, norm, affine
from .video import resize


class Estimator:
    def __init__(self, settings):
        from prism.optical_flow import _choose_torch_device

        if settings.camera_correction not in ["none", "ransac_similarity"]:
            raise ValueError("Use ransac_similarity or none with labflow")
        self.settings = settings
        self.device = _choose_torch_device(settings.device)

    def masked(self, a, b, m, n, h, dt):
        from prism.optical_flow import _residual_background_rate

        wh = resize(a, self.settings.maximum_flow_dimension or max(a.shape[:2]))
        p, q = [cv2.resize(x, wh, interpolation=cv2.INTER_AREA) for x in [a, b]]
        s, t = [
            cv2.resize(x.astype("uint8"), wh, interpolation=cv2.INTER_NEAREST_EXACT) > 0
            for x in [m, n]
        ]
        if self.settings.camera_correction == "none":
            s = t = None

        def restore(x):
            return cv2.resize(x, a.shape[:2][::-1]) * np.array(
                [a.shape[1] / wh[0], a.shape[0] / wh[1]], np.float32
            )

        r = pair(
            p,
            q,
            s,
            t,
            self.device,
            register=self.settings.backend == "labflow_register",
        )
        u = restore(r["total"])
        v = restore(r["residual"])
        back = (
            restore(
                pair(
                    q,
                    p,
                    t,
                    s,
                    self.device,
                    register=self.settings.backend == "labflow_register",
                )["total"]
            )
            if self.settings.forward_backward_check
            else None
        )
        ok = r["status"] in ["static", "fitted"]
        diag = {
            "flow_camera_model_requested": self.settings.camera_correction,
            "flow_camera_model_used": r["status"],
            "flow_camera_ransac_success": ok,
            "flow_camera_fallback_used": s is not None and not ok,
            "flow_camera_motion_body_heights_per_sec": float(
                np.median(norm(u - v)) / (h * dt)
            ),
            "flow_camera_residual_background_body_heights_per_sec": _residual_background_rate(
                v, m, n, h, dt
            ),
        }
        return u, back, v, diag
