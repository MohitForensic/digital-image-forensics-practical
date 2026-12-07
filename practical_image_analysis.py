"""
Digital Image Analysis & Forensics Practical
============================================

A beginner-friendly, forensically sound Python script that inspects a single
input image using OpenCV, NumPy, and Matplotlib without modifying the original
evidence file.

Tasks performed:
1. Load and display the original image (read-only; original file untouched).
2. Extract and print image filename, width, height, and color channel count.
3. Convert the image to grayscale and save as `output_grayscale.png`.
4. Resize the image using a documented scale factor and save as `output_resized.png`.
5. Inspect and report BGR & Grayscale pixel values at three (x, y) coordinates
   with explicit bounds checking.
6. Generate and save a grayscale intensity histogram as `output_histogram.png`.
7. Write a structured forensic summary report to `image_analysis_report.txt`.
"""

import argparse
import hashlib
from datetime import datetime
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np


# ---------------------------------------------------------------------------
# Configuration Defaults (easy to customize for practical experiments)
# ---------------------------------------------------------------------------
DEFAULT_INPUT_IMAGE = "input.jpg"
DEFAULT_SCALE_FACTOR = 0.5  # 0.5x = 50% of original width and height
DEFAULT_COORDINATES = [
    (50, 50),     # Top-left region
    (320, 240),   # Center region (for a 640x480 image)
    (550, 400),   # Bottom-right region
]

OUTPUT_GRAYSCALE_FILENAME = "output_grayscale.png"
OUTPUT_RESIZED_FILENAME = "output_resized.png"
OUTPUT_HISTOGRAM_FILENAME = "output_histogram.png"
OUTPUT_REPORT_FILENAME = "image_analysis_report.txt"


def compute_sha256(file_path: Path) -> str:
    """Compute the SHA-256 cryptographic hash of a file for integrity verification."""
    sha256_hash = hashlib.sha256()
    with file_path.open("rb") as file_handle:
        for chunk in iter(lambda: file_handle.read(8192), b""):
            sha256_hash.update(chunk)
    return sha256_hash.hexdigest()


def load_image_readonly(image_path: Path) -> np.ndarray:
    """
    Load an image from disk using OpenCV without modifying the source file.

    Uses `cv2.IMREAD_UNCHANGED` so the original channel count (e.g., 1 for
    grayscale, 3 for BGR color, 4 for BGRA with alpha) is preserved accurately.
    """
    if not image_path.is_file():
        raise FileNotFoundError(
            f"Input image not found at '{image_path}'. "
            "Place an image in the project folder or pass --input <path>."
        )

    image = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(
            f"Unable to decode '{image_path}'. Ensure it is a valid image file "
            "(e.g., .jpg, .jpeg, .png, .bmp, .tif)."
        )
    return image


def display_original_image(image: np.ndarray, window_title: str) -> None:
    """
    Display the original image in a window until the user presses a key.

    Note: Displaying an image only renders the in-memory NumPy array; it does
    not alter or overwrite the original file on disk.
    """
    try:
        cv2.imshow(window_title, image)
        print("[INFO] Displaying original image. Press any key in the image window to continue...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    except cv2.error as exc:
        print(f"[WARN] Could not open GUI window to display image ({exc}). Continuing...")


def get_image_metadata(image: np.ndarray, image_path: Path) -> dict:
    """
    Extract filename, width, height, and channel count from a NumPy image array.

    OpenCV stores image dimensions as (height, width) or (height, width, channels).
    """
    if image.ndim == 2:
        height, width = image.shape
        channels = 1
    elif image.ndim == 3:
        height, width, channels = image.shape
    else:
        raise ValueError(f"Unsupported image array shape: {image.shape}")

    return {
        "filename": image_path.name,
        "filepath": str(image_path.resolve()),
        "width": int(width),
        "height": int(height),
        "channels": int(channels),
        "dtype": str(image.dtype),
    }


def convert_to_grayscale(image: np.ndarray, channels: int) -> np.ndarray:
    """
    Convert the loaded OpenCV image into a single-channel grayscale image.

    Handles 1-channel (already grayscale), 3-channel (BGR), and 4-channel (BGRA)
    images safely.
    """
    if channels == 1:
        return image.copy()
    if channels == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if channels == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    raise ValueError(f"Unsupported number of color channels: {channels}")


def resize_image_by_scale(image: np.ndarray, scale_factor: float) -> tuple[np.ndarray, int, int, str]:
    """
    Resize an image using an explicit scale factor and appropriate interpolation.

    - For downscaling (scale_factor < 1.0), `cv2.INTER_AREA` is recommended to
      avoid aliasing artifacts.
    - For upscaling (scale_factor >= 1.0), `cv2.INTER_LINEAR` provides smooth
      bilinear interpolation.
    """
    if scale_factor <= 0:
        raise ValueError(f"Scale factor must be positive. Received: {scale_factor}")

    orig_height, orig_width = image.shape[:2]
    new_width = max(1, int(round(orig_width * scale_factor)))
    new_height = max(1, int(round(orig_height * scale_factor)))

    if scale_factor < 1.0:
        interpolation = cv2.INTER_AREA
        interpolation_name = "cv2.INTER_AREA (downscaling)"
    else:
        interpolation = cv2.INTER_LINEAR
        interpolation_name = "cv2.INTER_LINEAR (upscaling)"

    resized = cv2.resize(image, (new_width, new_height), interpolation=interpolation)
    return resized, new_width, new_height, interpolation_name


def inspect_pixel_coordinates(
    original_image: np.ndarray,
    gray_image: np.ndarray,
    coordinates: list[tuple[int, int]],
) -> list[dict]:
    """
    Inspect BGR (or grayscale/BGRA) and Grayscale pixel values at (x, y) coordinates.

    IMPORTANT COORDINATE CONVENTION:
    - User coordinates are written as (x, y) where x = column, y = row.
    - NumPy / OpenCV arrays are indexed as image[y, x] (row first, column second).
    - Bounds checking ensures 0 <= x < width and 0 <= y < height before indexing.
    """
    height, width = gray_image.shape
    results = []

    for x, y in coordinates:
        in_bounds = (0 <= x < width) and (0 <= y < height)
        if not in_bounds:
            results.append({
                "x": x,
                "y": y,
                "in_bounds": False,
                "bgr_value": None,
                "gray_value": None,
                "note": f"Out of bounds for image size {width}x{height} (valid x: 0..{width - 1}, y: 0..{height - 1})",
            })
            continue

        raw_pixel = original_image[y, x]
        gray_pixel = int(gray_image[y, x])

        if original_image.ndim == 2:
            # Original image is already single-channel grayscale
            bgr_repr = f"Grayscale only: {int(raw_pixel)}"
        elif original_image.shape[2] == 3:
            b, g, r = (int(raw_pixel[0]), int(raw_pixel[1]), int(raw_pixel[2]))
            bgr_repr = f"BGR=({b}, {g}, {r})"
        elif original_image.shape[2] == 4:
            b, g, r, a = (int(raw_pixel[0]), int(raw_pixel[1]), int(raw_pixel[2]), int(raw_pixel[3]))
            bgr_repr = f"BGRA=({b}, {g}, {r}, {a})"
        else:
            bgr_repr = str(raw_pixel.tolist())

        results.append({
            "x": x,
            "y": y,
            "in_bounds": True,
            "bgr_value": bgr_repr,
            "gray_value": gray_pixel,
            "note": "Valid coordinate",
        })

    return results


def save_grayscale_histogram(gray_image: np.ndarray, output_path: Path) -> None:
    """
    Compute and save a grayscale intensity histogram (0 to 255) using Matplotlib.
    """
    histogram = cv2.calcHist([gray_image], [0], None, [256], [0, 256]).flatten()
    intensities = np.arange(256)

    plt.figure(figsize=(10, 5))
    plt.plot(intensities, histogram, color="#1f77b4", linewidth=1.5, label="Pixel Count")
    plt.fill_between(intensities, histogram, color="#1f77b4", alpha=0.25)

    plt.title("Grayscale Pixel Intensity Histogram", fontsize=14, fontweight="bold")
    plt.xlabel("Pixel Intensity (0 = Black, 255 = White)", fontsize=11)
    plt.ylabel("Number of Pixels (Frequency)", fontsize=11)
    plt.xlim([0, 255])
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def generate_text_report(
    report_path: Path,
    metadata: dict,
    sha256_before: str,
    sha256_after: str,
    scale_factor: float,
    resized_width: int,
    resized_height: int,
    interpolation_name: str,
    pixel_inspections: list[dict],
    output_paths: dict[str, Path],
) -> str:
    """
    Create a clean, human-readable forensic analysis report and save it to disk.
    """
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    integrity_match = "PASS (Original file unmodified)" if sha256_before == sha256_after else "WARNING (Hash mismatch)"

    lines = [
        "=" * 70,
        "DIGITAL IMAGE ANALYSIS & FORENSICS PRACTICAL REPORT",
        "=" * 70,
        f"Generated On          : {timestamp}",
        f"Source Image Filename : {metadata['filename']}",
        f"Source Image Path     : {metadata['filepath']}",
        f"Original SHA-256 (Pre) : {sha256_before}",
        f"Original SHA-256 (Post): {sha256_after}",
        f"Integrity Verification: {integrity_match}",
        "",
        "-" * 70,
        "1. IMAGE DIMENSIONS & CHANNEL PROPERTIES",
        "-" * 70,
        f"Width (pixels)        : {metadata['width']}",
        f"Height (pixels)       : {metadata['height']}",
        f"Color Channels        : {metadata['channels']}",
        f"Pixel Data Type       : {metadata['dtype']}",
        "",
        "-" * 70,
        "2. RESIZING DETAILS",
        "-" * 70,
        f"Scale Factor          : {scale_factor}x",
        f"Original Resolution   : {metadata['width']} x {metadata['height']}",
        f"Resized Resolution    : {resized_width} x {resized_height}",
        f"Interpolation Method  : {interpolation_name}",
        "",
        "-" * 70,
        "3. PIXEL VALUE INSPECTION AT SELECTED (x, y) COORDINATES",
        "-" * 70,
    ]

    for idx, entry in enumerate(pixel_inspections, start=1):
        coord_str = f"({entry['x']}, {entry['y']})"
        if entry["in_bounds"]:
            lines.append(
                f"Point {idx} {coord_str:<12} -> {entry['bgr_value']} | Grayscale={entry['gray_value']}"
            )
        else:
            lines.append(
                f"Point {idx} {coord_str:<12} -> [OUT OF BOUNDS] {entry['note']}"
            )

    lines.extend([
        "",
        "-" * 70,
        "4. GENERATED DERIVATIVE ARTIFACTS",
        "-" * 70,
        f"Grayscale Image       : {output_paths['grayscale'].name}",
        f"Resized Image         : {output_paths['resized'].name}",
        f"Intensity Histogram   : {output_paths['histogram'].name}",
        f"Text Analysis Report  : {report_path.name}",
        "",
        "-" * 70,
        "5. FORENSIC PRECAUTIONS & METHODOLOGY NOTES",
        "-" * 70,
        "- Evidence Preservation: The original input file was opened strictly in",
        "  read-only mode and was never overwritten or modified. All processed",
        "  outputs (grayscale, resized, histogram, and report) were saved as",
        "  separate derivative files, verified via pre/post SHA-256 hashing.",
        "- Channel Order (BGR vs. RGB): OpenCV loads color images in BGR",
        "  (Blue, Green, Red) channel order rather than standard RGB",
        "  (Red, Green, Blue). Pixel values reported above explicitly preserve",
        "  OpenCV's BGR order to prevent misinterpretation during analysis.",
        "- Coordinate Indexing: Image coordinates are specified as (x, y)",
        "  (horizontal column x, vertical row y), while NumPy arrays index",
        "  pixels as image[y, x]. Bounds checking prevents invalid memory access.",
        "=" * 70,
    ])

    report_text = "\n".join(lines) + "\n"
    report_path.write_text(report_text, encoding="utf-8")
    return report_text


def parse_args() -> argparse.Namespace:
    """Parse optional command-line arguments so users can pass custom inputs."""
    parser = argparse.ArgumentParser(
        description="Digital Image Analysis & Forensics Practical Script"
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path(DEFAULT_INPUT_IMAGE),
        help=f"Path to the input image file (default: {DEFAULT_INPUT_IMAGE})",
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=DEFAULT_SCALE_FACTOR,
        help=f"Scale factor for resizing (default: {DEFAULT_SCALE_FACTOR})",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Skip opening the GUI window (useful in headless environments).",
    )
    return parser.parse_args()


def main() -> None:
    """Run the complete Digital Image Analysis & Forensics workflow."""
    args = parse_args()
    project_dir = Path(__file__).resolve().parent

    # Resolve input path relative to current working directory or script folder
    input_path = args.input if args.input.is_file() else (project_dir / args.input)

    # Define output paths as separate derivative artifacts in the project folder
    output_paths = {
        "grayscale": project_dir / OUTPUT_GRAYSCALE_FILENAME,
        "resized": project_dir / OUTPUT_RESIZED_FILENAME,
        "histogram": project_dir / OUTPUT_HISTOGRAM_FILENAME,
        "report": project_dir / OUTPUT_REPORT_FILENAME,
    }

    # Step 1: Load and hash the original image without altering it
    original_image = load_image_readonly(input_path)
    sha256_before = compute_sha256(input_path)

    if not args.no_display:
        display_original_image(original_image, f"Original Image - {input_path.name}")

    # Step 2: Print and record image dimensions and channel count
    metadata = get_image_metadata(original_image, input_path)
    print("\n--- Image Metadata ---")
    print(f"Filename : {metadata['filename']}")
    print(f"Width    : {metadata['width']} px")
    print(f"Height   : {metadata['height']} px")
    print(f"Channels : {metadata['channels']}")

    # Step 3: Convert to grayscale and save derivative image
    gray_image = convert_to_grayscale(original_image, metadata["channels"])
    cv2.imwrite(str(output_paths["grayscale"]), gray_image)
    print(f"[SAVED] Grayscale image -> {output_paths['grayscale'].name}")

    # Step 4: Resize image using documented scale factor and save derivative image
    resized_image, new_w, new_h, interp_name = resize_image_by_scale(
        original_image, args.scale
    )
    cv2.imwrite(str(output_paths["resized"]), resized_image)
    print(
        f"[SAVED] Resized image ({args.scale}x -> {new_w}x{new_h}) -> "
        f"{output_paths['resized'].name}"
    )

    # Step 5: Inspect BGR and Grayscale pixel values at 3 (x, y) coordinates
    pixel_inspections = inspect_pixel_coordinates(
        original_image, gray_image, DEFAULT_COORDINATES
    )
    print("\n--- Pixel Value Inspection ---")
    for entry in pixel_inspections:
        if entry["in_bounds"]:
            print(
                f"({entry['x']}, {entry['y']}) -> {entry['bgr_value']} | "
                f"Grayscale={entry['gray_value']}"
            )
        else:
            print(f"({entry['x']}, {entry['y']}) -> [OUT OF BOUNDS] {entry['note']}")

    # Step 6: Generate and save grayscale intensity histogram
    save_grayscale_histogram(gray_image, output_paths["histogram"])
    print(f"\n[SAVED] Intensity histogram -> {output_paths['histogram'].name}")

    # Step 7: Verify original file hash is unchanged and generate forensic report
    sha256_after = compute_sha256(input_path)
    generate_text_report(
        report_path=output_paths["report"],
        metadata=metadata,
        sha256_before=sha256_before,
        sha256_after=sha256_after,
        scale_factor=args.scale,
        resized_width=new_w,
        resized_height=new_h,
        interpolation_name=interp_name,
        pixel_inspections=pixel_inspections,
        output_paths=output_paths,
    )
    print(f"[SAVED] Forensic report -> {output_paths['report'].name}")
    print("\n[DONE] Analysis complete. Original evidence file remains untouched.")


if __name__ == "__main__":
    main()
