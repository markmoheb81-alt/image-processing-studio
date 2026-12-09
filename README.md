# Image Processing Studio

A free, local, interactive image-processing web app built with **Streamlit**, **OpenCV** and **NumPy**. Upload an image, move the sliders, and watch the processed result update live next to the original. 100% free and open-source, no paid APIs, no accounts, nothing leaves your machine.

Built for the IEEE Student Branch ML + CV track, Task 2 (Part 2: Image Processing App).

## Features

| Category | Controls |
|---|---|
| Geometric | Crop (X/Y range sliders, ROI slicing), Resize (scale slider, Nearest / Bilinear / Bicubic), Rotate (angle slider, affine matrix, optional canvas expand) |
| Color spaces | RGB, Grayscale, HSV |
| Thresholding | Binary (value slider), Binary inverted, Otsu, Adaptive mean, Adaptive Gaussian (block size + C sliders) |
| Filtering | Gaussian / Median / Bilateral blur (kernel size slider), Sharpen (amount slider) |
| Edge detection | Canny (low and high threshold sliders), Sobel (kernel size slider) |
| Morphology | Erosion, Dilation, Opening, Closing (kernel size, iterations, rectangle / ellipse / cross element) |
| View | Side-by-side Original vs Processed, pixel sizes and the pipeline applied, PNG download |

Pipeline order: crop > resize > rotate > color space > blur > sharpen > threshold or edges > morphology. Each stage can be turned on or off.

## Run it

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Then open http://localhost:8501. Use the sidebar to upload your own image (PNG, JPG, BMP, WEBP) or pick one of the bundled samples in `samples/`.

## Sample output gallery

Every screenshot below was captured from the running app with a real image (sample photos from scikit-image's public-domain test data). Left is the original, right is the processed result.

### Original vs processed view
![Side by side](screenshots/00_original_side_by_side.png)

### Geometric transforms
Crop (x 20-85%, y 5-70%), resize (50%, nearest-neighbor), rotate (30 degrees).

![Crop](screenshots/01_geometric_crop.png)
![Resize](screenshots/02_geometric_resize.png)
![Rotate](screenshots/03_geometric_rotate.png)

### Color spaces
Grayscale and HSV (H, S, V shown as the three display channels).

![Grayscale](screenshots/04_color_grayscale.png)
![HSV](screenshots/05_color_hsv.png)

### Thresholding
Binary (value 110), Otsu, Adaptive Gaussian.

![Binary](screenshots/06_threshold_binary.png)
![Otsu](screenshots/07_threshold_otsu.png)
![Adaptive](screenshots/08_threshold_adaptive.png)

### Filtering
Gaussian blur (kernel 15) and sharpen (amount 2.0).

![Gaussian blur](screenshots/09_filter_gaussian_blur.png)
![Sharpen](screenshots/10_filter_sharpen.png)

### Edge detection
Canny with thresholds 50/150, then 150/220 (fewer, stronger edges), and Sobel.

![Canny 50/150](screenshots/11_edges_canny.png)
![Canny 150/220](screenshots/12_edges_canny_high_thresholds.png)
![Sobel](screenshots/13_edges_sobel.png)

### Morphology
Applied to an Otsu mask of the coins image, kernel 7: erosion, dilation, closing.

![Erosion](screenshots/14_morph_erosion.png)
![Dilation](screenshots/15_morph_dilation.png)
![Closing](screenshots/16_morph_closing.png)

### Combined pipeline
Rotate -15 degrees, Gaussian blur, Canny, then dilation.

![Combined](screenshots/17_combined_pipeline.png)

## Project layout

```
app.py             the Streamlit app
requirements.txt   streamlit, opencv-python, numpy
samples/           bundled sample images
screenshots/       gallery images used above
scripts/capture_screenshots.py   optional Playwright script that regenerates the gallery
```

## License

MIT. Dependencies are open-source (Streamlit: Apache-2.0, OpenCV: Apache-2.0, NumPy: BSD).
