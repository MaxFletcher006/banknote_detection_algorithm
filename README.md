# Banknote Detection Using Computer Vision

A conventional computer vision-based banknote detection and denomination recognition system built with Python and OpenCV.

This project detects and identifies banknotes from images using feature matching, geometric verification, and color histogram comparison. It currently supports **Mongolian Tögrög (MNT)** and **United States Dollar (USD)** banknotes.

Developed as a coursework project for **Introduction to Computer Vision (ICSI265)** at the **National University of Mongolia**.

---

## Features

- **Banknote Detection** — Detects multiple banknotes in a single image.
- **Denomination Recognition** — Identifies the denomination of each detected banknote.
- **Multiple Currency Support** — Supports MNT and USD reference templates.
- **Feature Matching** — Uses SIFT descriptors and FLANN-based matching.
- **Geometric Verification** — Uses Homography estimation and RANSAC to verify detected banknotes.
- **Color Verification** — Uses HSV histograms to improve denomination classification.
- **Detection Visualization** — Draws detected banknote boundaries and denomination labels.
- **Confidence Warning** — Flags potentially ambiguous denomination predictions.

## Technologies

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| OpenCV | Image processing and computer vision |
| NumPy | Numerical operations |
| SIFT | Feature detection and description |
| FLANN | Feature matching |
| RANSAC | Geometric verification |
| Homography | Perspective transformation |
| HSV Histogram | Color similarity comparison |

## How It Works

The detection pipeline combines local visual features, geometric verification, and color information.

1. **Template Loading** — Loads reference images of banknotes and extracts their visual features.
2. **Feature Extraction** — Converts images to grayscale and extracts SIFT keypoints and descriptors.
3. **Feature Matching** — Uses FLANN to match reference descriptors with the input image.
4. **Match Filtering** — Applies Lowe's Ratio Test to remove unreliable matches.
5. **Geometric Verification** — Estimates a Homography matrix using RANSAC to verify whether the matched features belong to the same banknote.
6. **Color Verification** — Compares HSV histograms using the Bhattacharyya distance.
7. **Denomination Classification** — Selects the best matching reference template.
8. **Visualization** — Draws the detected banknote boundaries and denomination labels.

### Detection Pipeline

```text
             Input Image
                  |
                  v
          Grayscale Conversion
                  |
                  v
           SIFT Feature Extraction
                  |
                  v
          FLANN Feature Matching
                  |
                  v
            Lowe's Ratio Test
                  |
                  v
        Homography Estimation
             (RANSAC)
                  |
                  v
          Geometric Verification
                  |
                  v
          HSV Histogram Matching
                  |
                  v
        Denomination Classification
                  |
                  v
         Detection Visualization
                  |
                  v
           Annotated Output
```

## Project Structure

Organize the project directory as follows:

```text
banknote-detection/
│
├── banknote_detection.py
├── test_detection.py
├── requirements.txt
│
├── mnt_reference/
│   ├── 0.1k_front.jpg
│   ├── 0.1k_back.jpg
│   ├── 0.5k_front.jpg
│   ├── 0.5k_back.jpg
│   ├── 1k_front.jpg
│   ├── 1k_back.jpg
│   ├── 5k_front.jpg
│   ├── 5k_back.jpg
│   ├── 10k_front.jpg
│   ├── 10k_back.jpg
│   ├── 20k_front.jpg
│   └── 20k_back.jpg
│
├── usd_reference/
│   ├── 1_usd_front.jpg
│   ├── 1_usd_back.jpg
│   ├── 5_usd_front.jpg
│   ├── 5_usd_back.jpg
│   ├── 10_usd_front.jpg
│   ├── 10_usd_back.jpg
│   ├── 20_usd_front.jpg
│   ├── 20_usd_back.jpg
│   ├── 50_usd_front.jpg
│   ├── 50_usd_back.jpg
│   ├── 100_usd_front.jpg
│   └── 100_usd_back.jpg
│
├── mnt_test.jpg
├── usd_test.jpg
│
└── output/
    ├── mnt_detection.jpg
    └── usd_detection.jpg
```

*The directory and filenames above are an example. Adjust them to match your actual project files.*

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/banknote-detection.git
cd banknote-detection
```

### 2. Create a virtual environment

Linux / macOS:

```bash
python3 -m venv venv
source venv/bin/activate
```

Windows:

```powershell
python -m venv venv
venv\Scripts\activate
```

### 3. Install dependencies

Create a `requirements.txt` file:

```text
opencv-contrib-python
numpy
```

Install the required packages:

```bash
pip install -r requirements.txt
```

> Use only one OpenCV package in the environment. If you already have `opencv-python` installed, avoid installing both OpenCV distributions together.

## Usage

The project provides a `detection()` function that accepts an input image, a reference template directory, an output image path, and a currency symbol.

```python
detection(
    input_img,
    temp_img,
    output_img,
    currency
)
```

### Function Parameters

| Parameter | Description |
|---|---|
| `input_img` | Path to the image containing banknotes |
| `temp_img` | Directory containing reference banknote images |
| `output_img` | Path where the annotated result will be saved |
| `currency` | Currency symbol displayed in the terminal output |

### 1. Detect Mongolian Tögrög (MNT)

```python
from banknote_detection import detection

detection(
    input_img="mnt_test.jpg",
    temp_img="./mnt_reference",
    output_img="./output/mnt_detection.jpg",
    currency="₮"
)
```

### 2. Detect United States Dollar (USD)

```python
from banknote_detection import detection

detection(
    input_img="usd_test.jpg",
    temp_img="./usd_reference",
    output_img="./output/usd_detection.jpg",
    currency="$"
)
```

### 3. Run Both Tests

Create a `test_detection.py` file:

```python
from banknote_detection import detection

if __name__ == "__main__":

    # Mongolian Tögrög
    detection(
        input_img="mnt_test.jpg",
        temp_img="./mnt_reference",
        output_img="./output/mnt_detection.jpg",
        currency="₮"
    )

    # United States Dollar
    detection(
        input_img="usd_test.jpg",
        temp_img="./usd_reference",
        output_img="./output/usd_detection.jpg",
        currency="$"
    )
```

Run the test script:

```bash
python test_detection.py
```

The program prints the detected denominations and total value in the terminal. Annotated images are saved to the specified output paths.

## Adding Support for Another Currency

One of the main goals of this project is to make the detection system extensible. You can add reference templates for another country's currency without changing the core detection pipeline, provided the filename parser accepts the new naming convention.

### Step 1. Create a Reference Directory

For example, to add the Euro:

```text
eur_reference/
├── 5_eur_front.jpg
├── 5_eur_back.jpg
├── 10_eur_front.jpg
├── 10_eur_back.jpg
├── 20_eur_front.jpg
├── 20_eur_back.jpg
├── 50_eur_front.jpg
└── 50_eur_back.jpg
```

Use clear, high-quality images of both sides of each banknote.

### Step 2. Follow the Filename Convention

The current template parser supports the following naming patterns:

```text
0.1k_front.jpg
1k_front.jpg
1_usd_front.jpg
10_usd_back.jpg
```

The numeric part represents the banknote denomination. The `k` suffix represents multiplication by 1,000, while the optional `_usd` portion identifies the USD filename convention.

For a new currency, you can use the generic denomination format if your parser supports it:

```text
5_front.jpg
5_back.jpg
10_front.jpg
10_back.jpg
```

If you want to include a currency code in filenames, update the regular expression in `load_templates()` to accept that code.

For example, a more general filename pattern is:

```python
r"([\d.]+)(k)?(?:_[a-z]{3})?_(front|back)\.[^.]+$"
```

With this pattern, the capture groups are:

- `group(1)` — denomination number
- `group(2)` — optional `k` multiplier
- `group(3)` — optional currency code
- `group(4)` — front or back

The denomination can then be parsed as follows:

```python
value = float(m.group(1))

if m.group(2):
    value *= 1000

value = int(round(value))
```

Make sure the regular expression and the parsing code in your actual `load_templates()` function use matching capture groups.

### Step 3. Add the New Currency to Your Test Script

For example, to test the Euro:

```python
detection(
    input_img="eur_test.jpg",
    temp_img="./eur_reference",
    output_img="./output/eur_detection.jpg",
    currency="€"
)
```

That's it! The same detection pipeline can process the new currency using its own reference templates.

**Important:** The algorithm recognizes denominations by comparing banknote images with reference templates. It does not independently learn new currencies. Therefore, good reference images are essential for reliable detection.

## Configuration

The detection pipeline uses several global parameters that control matching and detection behavior.

| Parameter | Default | Description |
|---|---:|---|
| `MIN_INLIERS` | `12` | Minimum number of geometrically consistent matches required to accept a detection |
| `RATIO` | `0.75` | Lowe's Ratio Test threshold |
| `MAX_NOTES` | `30` | Maximum number of banknotes to detect |
| `AMBIGUOUS` | `1.25` | Threshold for flagging uncertain denomination predictions |

You can adjust these values in `banknote_detection.py`.

- Increasing `MIN_INLIERS` makes detection stricter.
- Decreasing `MIN_INLIERS` may detect more banknotes but can increase false positives.
- Lowering `RATIO` makes feature matching stricter.
- Increasing `MAX_NOTES` allows the system to search for more banknotes.
- Increasing `AMBIGUOUS` makes the uncertainty warning more sensitive to competing denomination matches.

These parameters may require tuning depending on image quality, lighting, perspective, and banknote condition.

## Example Results

The output image contains:

- Green quadrilaterals representing detected banknote boundaries.
- Red labels representing predicted denominations.
- Terminal output containing detected banknotes and the total value.
- A low-confidence warning when another denomination has a relatively similar matching score.

You can add your own detection screenshots here:

```markdown
![MNT Detection Result](assets/mnt_detection.png)

![USD Detection Result](assets/usd_detection.png)
```

## Limitations

- Detection accuracy depends heavily on the quality of reference templates.
- Blurry, damaged, folded, or heavily occluded banknotes may not be detected correctly.
- Poor lighting and strong reflections can affect color histogram comparison.
- Similar-looking banknote designs may produce ambiguous predictions.
- The system relies on visual reference matching rather than machine learning-based currency classification.
- The output should not be treated as a banknote authentication or counterfeit detection system.

## Future Improvements

- Add support for more international currencies.
- Improve detection under different lighting conditions.
- Improve recognition of partially occluded banknotes.
- Optimize feature matching for larger template collections.
- Introduce a more robust confidence estimation mechanism.
- Build a graphical user interface for easier interaction.

## Author

**Bayarjavkhlan Byambadorjiin**

Software Engineering Student  
National University of Mongolia

Developed for the **Introduction to Computer Vision (ICSI265)** course.

---

## License

This project is intended for educational and experimental purposes. Add a license file to the repository if you intend to distribute or reuse the project under specific licensing terms.
