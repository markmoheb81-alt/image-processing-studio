"""Image Processing Studio: a local, free and open-source Streamlit app.

Run with:  streamlit run app.py

Pipeline order (each stage can be switched on or off in the sidebar):
    1. Geometric   : crop -> resize -> rotate
    2. Color space : RGB / Grayscale / HSV
    3. Filtering   : blur (Gaussian, Median, Bilateral) -> sharpen
    4. Segmentation: threshold (Binary, Binary inv, Otsu, Adaptive mean/Gaussian)
                     or edge detection (Canny, Sobel)
    5. Morphology  : erosion, dilation, opening, closing
All sliders re-run the pipeline immediately, so the right-hand view updates live.
"""
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

SAMPLES_DIR = Path(__file__).parent / "samples"
INTERP = {
    "Nearest": cv2.INTER_NEAREST,
    "Bilinear": cv2.INTER_LINEAR,
    "Bicubic": cv2.INTER_CUBIC,
}


def odd(k: int) -> int:
    """Kernel sizes must be odd for OpenCV filters."""
    return k if k % 2 == 1 else k + 1


def to_rgb(img: np.ndarray) -> np.ndarray:
    """Make any 1- or 3-channel uint8 image displayable as RGB."""
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    return img


def to_gray(img: np.ndarray) -> np.ndarray:
    """Convert an RGB (or already gray) image to gray."""
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)


def load_image(data: bytes) -> np.ndarray:
    arr = np.frombuffer(data, np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Could not decode this file as an image.")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


# ---------------------------------------------------------------- operations
def crop(img, x0, x1, y0, y1):
    h, w = img.shape[:2]
    xa, xb = int(w * x0 / 100), int(w * x1 / 100)
    ya, yb = int(h * y0 / 100), int(h * y1 / 100)
    if xb - xa < 2 or yb - ya < 2:
        return img
    return img[ya:yb, xa:xb]  # ROI slicing


def resize(img, scale, interp):
    h, w = img.shape[:2]
    nw, nh = max(1, int(w * scale / 100)), max(1, int(h * scale / 100))
    return cv2.resize(img, (nw, nh), interpolation=INTERP[interp])


def rotate(img, angle, expand):
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)  # affine matrix
    if not expand:
        return cv2.warpAffine(img, M, (w, h))
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)
    M[0, 2] += nw / 2 - w / 2
    M[1, 2] += nh / 2 - h / 2
    return cv2.warpAffine(img, M, (nw, nh))


def convert_color(img, space):
    if space == "Grayscale":
        return to_gray(img)
    if space == "HSV":
        return cv2.cvtColor(to_rgb(img), cv2.COLOR_RGB2HSV)
    return img


def blur(img, kind, k):
    k = odd(k)
    if kind == "Gaussian":
        return cv2.GaussianBlur(img, (k, k), 0)
    if kind == "Median":
        return cv2.medianBlur(img, k)
    return cv2.bilateralFilter(img, k, 75, 75)


def sharpen(img, amount):
    # unsharp-style high-pass kernel, blended by `amount`
    kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)
    sharp = cv2.filter2D(img, -1, kernel)
    return cv2.addWeighted(img, 1 - amount, sharp, amount, 0)


def threshold(img, mode, value, block, c):
    gray = to_gray(img)
    if mode == "Binary":
        return cv2.threshold(gray, value, 255, cv2.THRESH_BINARY)[1]
    if mode == "Binary inverted":
        return cv2.threshold(gray, value, 255, cv2.THRESH_BINARY_INV)[1]
    if mode == "Otsu":
        return cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    method = (
        cv2.ADAPTIVE_THRESH_MEAN_C
        if mode == "Adaptive mean"
        else cv2.ADAPTIVE_THRESH_GAUSSIAN_C
    )
    return cv2.adaptiveThreshold(gray, 255, method, cv2.THRESH_BINARY, odd(max(block, 3)), c)


def edges(img, mode, low, high, sobel_k):
    gray = to_gray(img)
    if mode == "Canny":
        return cv2.Canny(gray, low, high)
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=odd(sobel_k))
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=odd(sobel_k))
    mag = cv2.magnitude(gx, gy)
    return cv2.convertScaleAbs(mag / max(mag.max(), 1e-6) * 255)


def morph(img, op, k, shape, iters):
    kernel = cv2.getStructuringElement(shape, (odd(k), odd(k)))
    ops = {
        "Erosion": lambda: cv2.erode(img, kernel, iterations=iters),
        "Dilation": lambda: cv2.dilate(img, kernel, iterations=iters),
        "Opening": lambda: cv2.morphologyEx(img, cv2.MORPH_OPEN, kernel, iterations=iters),
        "Closing": lambda: cv2.morphologyEx(img, cv2.MORPH_CLOSE, kernel, iterations=iters),
    }
    return ops[op]()


# ---------------------------------------------------------------------- UI
st.set_page_config(page_title="Image Processing Studio", layout="wide")
st.title("Image Processing Studio")
st.caption("OpenCV + NumPy + Streamlit. Move any slider and the processed view updates live.")

with st.sidebar:
    st.header("Input")
    upload = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg", "bmp", "webp"])
    samples = sorted(p.name for p in SAMPLES_DIR.glob("*.jpg")) if SAMPLES_DIR.exists() else []
    sample = st.selectbox("...or pick a sample", samples) if samples else None

if upload is not None:
    original = load_image(upload.getvalue())
elif sample:
    original = load_image((SAMPLES_DIR / sample).read_bytes())
else:
    st.info("Upload an image to begin.")
    st.stop()

img = original.copy()
steps = []

with st.sidebar:
    st.header("1. Geometric")
    if st.checkbox("Crop", key="crop_on"):
        x0, x1 = st.slider("Crop X range (%)", 0, 100, (0, 100))
        y0, y1 = st.slider("Crop Y range (%)", 0, 100, (0, 100))
        img = crop(img, x0, x1, y0, y1)
        steps.append(f"crop x {x0}-{x1}%, y {y0}-{y1}%")
    if st.checkbox("Resize", key="resize_on"):
        scale = st.slider("Scale (%)", 10, 300, 100)
        interp = st.selectbox("Interpolation", list(INTERP), index=1)
        img = resize(img, scale, interp)
        steps.append(f"resize {scale}% ({interp})")
    if st.checkbox("Rotate", key="rot_on"):
        angle = st.slider("Rotation angle (deg)", -180, 180, 0)
        expand = st.checkbox("Expand canvas to fit", value=True)
        img = rotate(img, angle, expand)
        steps.append(f"rotate {angle} deg")

    st.header("2. Color space")
    space = st.radio("Color space", ["RGB", "Grayscale", "HSV"], horizontal=True)
    img = convert_color(img, space)
    steps.append(space)

    st.header("3. Filtering")
    if st.checkbox("Blur", key="blur_on"):
        kind = st.selectbox("Blur type", ["Gaussian", "Median", "Bilateral"])
        k = st.slider("Blur kernel size", 1, 31, 5, step=2)
        img = blur(img, kind, k)
        steps.append(f"{kind} blur k={odd(k)}")
    if st.checkbox("Sharpen", key="sharp_on"):
        amount = st.slider("Sharpen amount", 0.0, 3.0, 1.0, 0.1)
        img = sharpen(img, amount)
        steps.append(f"sharpen {amount}")

    st.header("4. Threshold / Edges")
    stage = st.radio("Mode", ["None", "Threshold", "Canny", "Sobel"], horizontal=True)
    if stage == "Threshold":
        tmode = st.selectbox(
            "Thresholding mode",
            ["Binary", "Binary inverted", "Otsu", "Adaptive mean", "Adaptive Gaussian"],
        )
        tval = st.slider("Threshold value", 0, 255, 127, disabled=tmode != "Binary" and tmode != "Binary inverted")
        block, c = 11, 2
        if tmode.startswith("Adaptive"):
            block = st.slider("Adaptive block size", 3, 51, 11, step=2)
            c = st.slider("Adaptive constant C", -10, 20, 2)
        img = threshold(img, tmode, tval, block, c)
        steps.append(f"threshold {tmode}")
    elif stage == "Canny":
        low = st.slider("Canny low threshold", 0, 255, 80)
        high = st.slider("Canny high threshold", 0, 255, 160)
        img = edges(img, "Canny", low, high, 3)
        steps.append(f"Canny {low}/{high}")
    elif stage == "Sobel":
        sk = st.slider("Sobel kernel size", 1, 7, 3, step=2)
        img = edges(img, "Sobel", 0, 0, sk)
        steps.append(f"Sobel k={odd(sk)}")

    st.header("5. Morphology")
    if st.checkbox("Morphology", key="morph_on"):
        op = st.selectbox("Operation", ["Erosion", "Dilation", "Opening", "Closing"])
        shape_name = st.selectbox("Structuring element", ["Rectangle", "Ellipse", "Cross"])
        shape = {"Rectangle": cv2.MORPH_RECT, "Ellipse": cv2.MORPH_ELLIPSE, "Cross": cv2.MORPH_CROSS}[shape_name]
        mk = st.slider("Morphology kernel size", 1, 31, 5, step=2)
        iters = st.slider("Iterations", 1, 10, 1)
        img = morph(img, op, mk, shape, iters)
        steps.append(f"{op.lower()} k={odd(mk)} x{iters}")

left, right = st.columns(2)
with left:
    st.subheader("Original")
    st.image(original, width="stretch")
    st.caption(f"{original.shape[1]} x {original.shape[0]} px")
with right:
    st.subheader("Processed")
    # HSV is shown as its raw 3 channels (H,S,V mapped to R,G,B) so the space is visible.
    st.image(to_rgb(img), width="stretch")
    st.caption(f"{img.shape[1]} x {img.shape[0]} px | " + " > ".join(steps))

ok, buf = cv2.imencode(".png", cv2.cvtColor(to_rgb(img), cv2.COLOR_RGB2BGR))
if ok:
    st.download_button("Download processed image (PNG)", buf.tobytes(), "processed.png", "image/png")
