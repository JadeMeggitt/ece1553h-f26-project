"""Causal rigid motion correction for one-photon miniscope frames.

Causal means each frame is aligned using only itself and a fixed reference, and the
reference is built from the first n_cal frames of the session (calibration). The same
code runs offline in the conversion script and online, one frame at a time.

Method:
  1. High-pass filter the frame with CaImAn's 1p kernel (gSig_filt = 8, the value
     BEARMIND used for this dataset), so cells and vessels drive the match instead of
     the smooth background and vignetting.
  2. Taper with a Hann window, times the lens mask when there is one, so the static
     lens edge and the frame border don't pull the estimate toward zero shift.
  3. Cross-correlate with the reference in the Fourier domain, take the peak within
     max_shift, and refine it to sub-pixel with a parabola on each axis.
  4. Shift the raw frame back with bilinear interpolation.

Shift convention: (dy, dx) is where the frame's content sits relative to the
reference, positive = down/right. This matches MiniSim's GroundTruth.shifts.

Usage:
    reg = CausalRegistrar(shape=(600, 600), mask=lens_mask).fit(movie[:1000])
    for frame in movie:
        registered, (dy, dx) = reg.register(frame)
"""

import cv2
import numpy as np


def highpass(img, g=8):
    """CaImAn's high_pass_filter_space: a centred Gaussian minus its mean, zero outside."""
    ksize = (3 * g) // 2 * 2 + 1
    ker = cv2.getGaussianKernel(ksize, g)
    k2 = ker @ ker.T
    inside = k2 >= k2[:, 0].max()
    k2[inside] -= k2[inside].mean()
    k2[~inside] = 0
    return cv2.filter2D(np.asarray(img, np.float32), -1, k2.astype(np.float32),
                        borderType=cv2.BORDER_REFLECT)


class CausalRegistrar:
    def __init__(self, shape, mask=None, g=8, max_shift=35, mask_erode_px=20, mask_blur_px=15):
        h, w = shape
        window = cv2.createHanningWindow((w, h), cv2.CV_32F)
        if mask is not None:
            m = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=mask_erode_px)
            m = cv2.GaussianBlur(m.astype(np.float32), (0, 0), mask_blur_px)
            window = window * m
        self.window, self.g, self.max_shift = window, g, max_shift
        self.ref_spec = None
        self.reference = None

    def _spec(self, img):
        return np.fft.rfft2(highpass(img, self.g) * self.window)

    def fit(self, cal_frames, refine=1, batch=100):
        """Build the reference from calibration frames only: their mean, then re-averaged after aligning them.

        cal_frames can be an array or a memmap slice. Frames are read `batch` at a time, so memory
        stays at a few frames' worth however many calibration frames there are.
        """
        n = len(cal_frames)
        acc = np.zeros(self.window.shape, np.float64)
        for s in range(0, n, batch):
            acc += np.asarray(cal_frames[s:s + batch], np.float32).sum(0, dtype=np.float64)
        self.reference = (acc / n).astype(np.float32)
        for _ in range(refine):
            self.ref_spec = np.conj(self._spec(self.reference))
            acc[:] = 0
            for s in range(0, n, batch):
                for f in np.asarray(cal_frames[s:s + batch]):
                    acc += self.register(f)[0]
            self.reference = (acc / n).astype(np.float32)
        self.ref_spec = np.conj(self._spec(self.reference))
        return self

    def load_reference(self, reference):
        """Use a saved reference (e.g. labels.npz['reference']) instead of fitting, as the online extractor does."""
        self.reference = np.asarray(reference, np.float32)
        self.ref_spec = np.conj(self._spec(self.reference))
        return self

    def shift(self, frame):
        """(dy, dx) of this frame's content relative to the reference."""
        cc = np.fft.fftshift(np.fft.irfft2(self._spec(frame) * self.ref_spec, s=self.window.shape))
        cy, cx, s = cc.shape[0] // 2, cc.shape[1] // 2, self.max_shift
        sub = cc[cy - s:cy + s + 1, cx - s:cx + s + 1]
        py, px = np.unravel_index(np.argmax(sub), sub.shape)
        py, px = int(np.clip(py, 1, 2 * s - 1)), int(np.clip(px, 1, 2 * s - 1))

        def vertex(a, b, c):
            d = a - 2 * b + c
            return 0.0 if d == 0 else 0.5 * (a - c) / d

        dy = py - s + vertex(sub[py - 1, px], sub[py, px], sub[py + 1, px])
        dx = px - s + vertex(sub[py, px - 1], sub[py, px], sub[py, px + 1])
        return float(dy), float(dx)

    @staticmethod
    def apply(frame, dy, dx):
        """Move the frame's content back by (dy, dx)."""
        f = np.asarray(frame, np.float32)
        return cv2.warpAffine(f, np.float32([[1, 0, -dx], [0, 1, -dy]]), f.shape[::-1],
                              flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    def register(self, frame):
        dy, dx = self.shift(frame)
        return self.apply(frame, dy, dx), (dy, dx)


def cut_patches(frame, centres, k=25):
    """k x k patch around each (row, col) centre of one frame: (N, k, k). Edge pixels are repeated."""
    r = k // 2
    padded = np.pad(frame, r, mode="edge")
    offsets = np.arange(k)
    rows = centres[:, 0, None] + offsets
    cols = centres[:, 1, None] + offsets
    return padded[rows[:, :, None], cols[:, None, :]]
