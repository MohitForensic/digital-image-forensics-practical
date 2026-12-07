# Digital Image Analysis & Forensics Practical

A clean, beginner-friendly Python project demonstrating foundational **Digital Image Analysis & Forensics** workflows using **OpenCV**, **NumPy**, and **Matplotlib**.

---

## Aim & Problem Statement

### Aim
To implement a reproducible, forensically sound Python script that inspects a digital image, extracts structural and pixel-level properties, generates derivative visual artifacts (grayscale, resized image, and intensity histogram), and documents all findings in an automated analysis report without altering the original evidence file.

### Problem Statement
In digital forensics, investigators must examine digital media while preserving strict evidence integrity. Direct edits to an original file compromise chain-of-custody and cryptographic hashes. Furthermore, analysts must understand library-specific conventions—such as OpenCV's **BGR** channel ordering versus standard **RGB**, and `(x, y)` spatial coordinates versus NumPy's `[row, col]` (`[y, x]`) array indexing—to avoid misinterpreting pixel evidence.

This practical solves that need by providing a modular script (`practical_image_analysis.py`) that:
1. Reads and displays the original image without modifying or overwriting it (verified via pre/post SHA-256 hashing).
2. Records the filename, width, height, and color channel count.
3. Converts the image to grayscale and saves `output_grayscale.png`.
4. Resizes the image using a documented scale factor (`0.5x`) and saves `output_resized.png`.
5. Reports both OpenCV **BGR** and **Grayscale** pixel values at three `(x, y)` coordinates with explicit bounds checking.
6. Generates and saves a labelled grayscale intensity histogram (`output_histogram.png`).
7. Produces a structured forensic summary report (`image_analysis_report.txt`).

---

## Project Structure

```text
digital-image-forensics-practical/
├── practical_image_analysis.py   # Main modular image analysis & forensics script
├── input.jpg                     # Sample input image for immediate testing
├── requirements.txt              # Python dependencies
├── .gitignore                    # Standard Python & OS ignore rules
├── README.md                     # Project documentation
├── output_grayscale.png          # Generated grayscale derivative (after running)
├── output_resized.png            # Generated 0.5x resized derivative (after running)
├── output_histogram.png          # Generated intensity histogram plot (after running)
└── image_analysis_report.txt     # Generated forensic summary report (after running)
```

---

## Installation & How to Run

### 1. Clone the Repository
```bash
git clone https://github.com/MohitForensic/digital-image-forensics-practical.git
cd digital-image-forensics-practical
```

### 2. Create & Activate a Virtual Environment (Recommended)
**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the Script
Run with the included sample image (`input.jpg`):
```bash
python practical_image_analysis.py
```

Or specify your own input image and scale factor:
```bash
python practical_image_analysis.py --input path/to/your_image.png --scale 0.5
```

To run in headless mode (without opening the image preview window):
```bash
python practical_image_analysis.py --no-display
```

---

## Expected Outputs

After execution, the script leaves the original input image untouched and generates four derivative files in the project directory:

| Output File | Description |
| :--- | :--- |
| `output_grayscale.png` | Single-channel (`0–255`) grayscale conversion of the input image. |
| `output_resized.png` | Image scaled by the configured scale factor (default `0.5x` using `cv2.INTER_AREA`). |
| `output_histogram.png` | Matplotlib line/area chart showing grayscale pixel intensity distribution (`0` = Black to `255` = White). |
| `image_analysis_report.txt` | Complete text report containing SHA-256 verification, dimensions, resize details, pixel coordinates, and forensic notes. |

---

## Forensic Precautions

- **Evidence Preservation (Read-Only Handling):** The original file is never overwritten or modified. All processed results are saved as separate derivative artifacts, and a pre/post **SHA-256 hash check** confirms the source file remained bit-for-bit identical.
- **OpenCV BGR vs. RGB Channel Order:** Unlike Matplotlib or Pillow (which use RGB), OpenCV reads color images in **BGR (Blue, Green, Red)** order. Pixel tuples in the console and report explicitly label BGR order to avoid channel misinterpretation.
- **Coordinate Bounds Checking:** Spatial coordinates are given as `(x, y)` (column, row), whereas NumPy arrays index as `image[y, x]`. Every coordinate is validated against `0 <= x < width` and `0 <= y < height` before inspection.
- **Interpolation Awareness:** Downscaling uses `cv2.INTER_AREA` to reduce aliasing distortion, while upscaling uses `cv2.INTER_LINEAR`.

---

## Observations

> *Fill in your practical observations after running the script on your test image(s):*
- **Image Properties Observed:** *(e.g., Width, Height, Channels, and File Format)*
- **Pixel Inspection Notes:** *(e.g., Compare the BGR tuples at the three coordinates with the visual colors at those locations and verify the grayscale conversion)*
- **Histogram Distribution:** *(e.g., Note whether pixel intensities cluster toward darker, mid-tone, or brighter values and whether any clipping at `0` or `255` occurs)*
- **Resizing Effect:** *(e.g., Observe file size and visual sharpness differences between the original and `0.5x` resized image)*

---

## Conclusion

> *Summarize your practical findings here:*
- Successfully implemented a modular digital image analysis pipeline in Python using OpenCV, NumPy, and Matplotlib.
- Verified that derivative artifacts (`output_grayscale.png`, `output_resized.png`, `output_histogram.png`, and `image_analysis_report.txt`) were generated accurately while maintaining cryptographic integrity of the original evidence image.
