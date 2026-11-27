'''
BANKNOTE DETECTION PIPELINE USING CONVENTIONAL ALGORITHMS
CREATED BY: BAYARJAVKHLAN BYAMBADORJIIN

CREATED FOR: Introduction to Computer Vision (ICSI265) class
             National University of Mongolia
'''

import argparse, glob, os, re
import cv2
import numpy as np

# glob  - Finds files matching a pattern
# re    - Extracts denomination information using regular expressions
# cv2   - OpenCV image processing and computer vision
# os    - Handles file paths and filenames 
# numpy - Numerical calculations and array manipulation

MIN_INLIERS = 4       # Minimum number of geometrically consistent feature matches required to accept a banknote
RATIO = 0.80          # Threshold for Lowe's ratio test
MAX_NOTES = 30        # Maximum number of banknotes the program can detect
AMBIGUOUS = 1.25      # Threshold used to flag uncertain denomination classifications.

'''
HOW TO USE THE GLOBAL PARAMETERS:
-------------------------------------------------
* Increasing MIN_INLIERS makes detection stricter.
* Decreasing MIN_INLIERS may detect more banknotes 
  but also increases false positives.
* Lowering RATIO makes feature matching stricter.
* Increasing MAX_NOTES allows the algorithm to 
  search for more banknotes.
 ------------------------------------------------
'''

def hsv_hist(bgr):
    '''
    This function will extract 
    HSV histogram from each image.
    '''

    h, w = bgr.shape[:2] # Obtaining HEIGHT and WEIGHT of image
    bgr = bgr[
        int(h * .1):int(h * .9), 
        int(w * .05):int(w * .95)
    ] # Removes outer regions of image
      # Vertically   10% to 90% will left
      # Horizentally 5% to 95% will left
      # Why ? -> To remove unnecessary backrounds and 
      #          shadows and other unwanted visual information
      
    
    hist = cv2.calcHist(
        [cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)], # Converts BGR to HSV
        [0, 1],          # Hue and Saturation channel
        None,            # No additional mask added
        [18, 8],         # Divide Hue into 18 bins, Saturation into 8 bins
        [0, 180, 0, 256] # Defines values of H and S
    )
    
    return cv2.normalize(
        hist, hist, 1, 0, cv2.NORM_L1
    ).astype(np.float32) # Normalizes the histogram with L1

def load_templates(folder, sift):
    '''
    This function will read template banknote 
    and extract key visual information that will
    be used in detection.
    '''

    visual_ref = []

    for p in sorted(glob.glob(os.path.join(folder, "*.*"))):

        filename = os.path.basename(p)

        # Supports both MNT and USD filename formats
        m = re.match(
            r"([\d.]+)(k)?(?:_usd)?_(front|back)\.[^.]+$",
            filename,
            re.IGNORECASE
        )

        col = cv2.imread(p)

        if not m or col is None:
            print(f"Skipping: {filename}")
            continue

        # Extract denomination
        value = float(m.group(1))

        # Multiply only when denomination has 'k' suffix
        if m.group(2):
            value *= 1000

        value = int(round(value))

        gray = cv2.cvtColor(col, cv2.COLOR_BGR2GRAY)

        keypoints, descriptors = sift.detectAndCompute(
            gray, None
        )

        '''
        SIFT: Scale-Invariant Feature Transformation
        Algorithm used to detect and describe local features (keypoints)
        in an image that remain consistent even if the image is
        scaled, rotated or partially altered in brigthness.

        keypoints    -> Locations of distinctive visual features in the image
                        For example: Corners, Text patterns, Portrait details
                        
        descriptiors -> Numercal respresentations of those keypoints
                        Each standart SIFT descriptor contains 128 numerical
                        values
        '''

        visual_ref.append(
            dict(
                name=filename,
                value=value,
                shape=gray.shape,
                kp=keypoints,
                des=descriptors,
                hist=hsv_hist(col)
            )
        )

        print(f"Loaded: {filename} -> {value}")

    print(f"\nTotal templates loaded: {len(visual_ref)}")

    return visual_ref

def find_notes(scene, tpls, sift):
    '''
    This function performs the actual banknote detection and identification. 
    It combines SIFT, FLANN, RANSAC, Homography and HSV histogram comparison.

    scene -> input image contains banknotes
    tlps  -> reference banknotes returned by load_templates()
    sift  -> SIFT feature detector
    '''
    gray = cv2.cvtColor(scene, cv2.COLOR_BGR2GRAY) # SIFT only operates on intensity information

    FLANN_INDEX_KDTREE = 1
    index_params  = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
    search_params = dict(checks=64)
    
    flann = cv2.FlannBasedMatcher(
        index_params, 
        search_params
    ) # flann implementation

    '''
    FLANN: Fast Library for Approximate Neares Neighbors
    Optimized algorithm library used for fast feature
    matching between images, especially in large datasets

    index_params  -> Search tree algorithm
    search_params -> Specifies how many times the trees
                     in the index should be recursively traversed
    '''
    # kp_s  -> Keypoints from input photograph
    # des_s -> Corresponding SIFT descriptors
    kp_s, des_s = sift.detectAndCompute(gray, None)
    
    # Tracking available keypoints
    pts = np.array(
        [k.pt for k in kp_s], # Extracts coordinates of all keypoints
        np.float32            # Each keypoints has (x, y) position
    )
    
    alive = np.ones(len(kp_s), bool) # This track which keypoints available for matching
    notes = []
    # For example: alive = [True, True, True, True, True]

    while len(notes) < MAX_NOTES:

        # Returns the indices of elements that are True
        idx = np.where(alive)[0]
        
        if len(idx) < MIN_INLIERS:
            break
            
        cands = [] # candidates for banknote
        
        for t in tpls:
        
            if t["des"] is None:
                continue
                
            matches = flann.knnMatch(
                t["des"],   # Descriptors from the reference image
                des_s[idx], # Descriptors from currently available input-image keypoints
                k=2         # Finds the two neares matching descriptors
            )
            
            good = [ # Lowe's Ratio Test 
                m[0] for m in matches 
                if len(m) == 2 and 
                m[0].distance < RATIO * m[1].distance
            ] # This filters unreliable feature matches
              # For example:
              # Best match = 30, Second-best match = 100 -> 30/100 = 0.30 
              # Therefore 30 < 75, the match will be accepted
            
            if len(good) < MIN_INLIERS:
                continue
                
            src = np.float32([
                t["kp"][m.queryIdx].pt for m in good
            ]).reshape(-1, 1, 2) # Reference image keypoints coordinates
            
            dst = np.float32(
                [kp_s[idx[m.trainIdx]].pt for m in good
            ]).reshape(-1, 1, 2) # Input image keypoints coordinates
            
            H, mask = cv2.findHomography(
                src, dst, cv2.RANSAC, 5.0
            ) # Homography operation, it uses RANSAC to reject inconsistent matches.

            '''
            Homography:
            Homography is a mathematical transformation that maps 
            points from one planar image coordinate system to another.
            It is particularly useful for banknotes because they are
            approximately planar objects.
            '''

            '''
            RANSAC: Random Sample Consensus
            RANSAC repeatedly estimates a transformation from subsets of 
            matches and checks how many other matches agree with that transformation.
            '''
            
            if H is None or int(mask.sum()) < MIN_INLIERS:
                continue

            # If Homography estimation fails, or fewer than 12
            # inliers are found, the candidate is rejected
                
            h, w = t["shape"] # Retrieves original dimension of refrence banknotes
            
            box = cv2.perspectiveTransform(
                np.float32(
                    [[0, 0], [w, 0], [w, h], [0, h]
                ]).reshape(-1, 1, 2), 
                H
            ) # This transforms the four corners of the reference image
              # into their estimated positions in the input photograph
            
            if not cv2.isContourConvex(box.astype(np.int32)) or cv2.contourArea(box) < 2000:
                continue

            # Two conditions are checked
            # 1. cv2.isContourConvex() -> Checks whether the detected quadrilateral is convex
            # 2. cv2.contourArea()     -> Calculates the area enclosed by the four corners
                
            rect = cv2.warpPerspective(
                scene, 
                np.linalg.inv(H), 
                (w, h)
            ) # It will returns perspective-corrected image.
            
            color = 1.0 - cv2.compareHist(
                hsv_hist(rect), 
                t["hist"], 
                cv2.HISTCMP_BHATTACHARYYA
            ) # This compares two HSV histograms:
              # 1. Histogram of detected banknote
              # 2. Histogram of reference banknote
              # The Bhattacharyaa distance measures the difference between
              # two probability distributions.

              # If color score close to 1 -> Very similar color distributions
              # If color score close to 0 -> Very differenct color distributions

              # In this pipeline SIFT identifies matching visual structures
              # while HSV provides additional color information

            cands.append(
                dict(
                    t=t,                               # reference template
                    inl=int(mask.sum()),               # number of RANSAC inliers
                    box=box.reshape(4, 2),             # Four detected boundary coordinates
                    score=int(mask.sum()) * color ** 4 # Combined matching score
                )   # Score = Inliers * ColorScore^4 
            )       # if Inliers = 30, ColorScore = 0.9
                    # Score = 30*0.9^4 = 19.683
            
        if not cands:
            break
            
        # location -> strongest geometric fit; 
        # identity ->  best (inliers x color) among candidates that 
        # overlap that location
        
        loc = max(cands, key=lambda c: c["inl"])["box"] 
        # select candidate with largest RANSAC inliers
        
        cx, cy = loc.mean(0) # Calculates the center of the detected quadrilateral
        
        same = [
            c for c in cands 
            if np.linalg.norm(
                c["box"].mean(0) - (cx, cy)
            ) < 0.25 * np.linalg.norm(loc[0] - loc[2])
        ] # It calculates the Euclidean distance between candidate centers
          # Condition: Distance < 0.25 * Diagonal
          # Here Diaginalis the distance between the first and thrid
          # corners of the strongest detected quadrilateral
        
        same.sort(key=lambda c: -c["score"]) # It selects denominations 
        best = same[0]                       # Candidates are sorted by descending score
        
        other = next(
            (
                c for c in same 
                if c["t"]["value"] != best["t"]["value"]
            ),
            None
        ) # Finds the first alternative candidate with a different denomination
        
        margin = (
            best["score"] / other["score"] 
            if other and other["score"] > 0 
            else 99
        ) # Margin measures how much stronger the best candidate is than
          # its best alternative denomination
          # For example: 19.68 / 15.20 = 1.29
          # If AMBIGIOUS set at 1.25, 1.29 would not be flagged
          # If Margin = 1.10, result is flagged as uncertain because
          # competing denomination has a relatively similar score.
        
        notes.append(dict(best=best, other=other, margin=margin, box=loc)) 
        # Saving detection results
        
        poly = loc.astype(np.float32)
        # Converts the detected boundary into floating-point coordinates
        
        alive &= ~np.array([
            cv2.pointPolygonTest( # Checks wheter a points inside,
                poly,             # outside or on the boundary of a polygon
                tuple(map(float, p)), 
                False
            ) >= 0 # Positive: Inside, Negative: Outside, Zero: On the boundary
            for p in pts
        ]) # Avoid detecting same banknote repeatedly
        
    return notes

def detection(input_img: str, temp_img: str, output_img: str, currency="₮"):
    '''
    This function will be calls every detection algorithm
    and return result.
    '''

    result = {}

    sift = cv2.SIFT_create()
    tpls = load_templates(temp_img, sift)
    scene = cv2.imread(input_img)

    if scene is None:
        raise FileNotFoundError(f"Image not found: {input_img}")

    notes = find_notes(scene, tpls, sift)

    notes.sort(
        key=lambda n: (
            round(n["box"][:, 1].mean() / 100),
            n["box"][:, 0].mean()
        )
    )

    total = 0

    for n in notes:

        v = n["best"]["t"]["value"]
        filename = n["best"]["t"]["name"]

        total += v

        flag = ""

        if n["margin"] < AMBIGUOUS and n["other"]:
            flag = f" low confidence, could be {n['other']['t']['value']:,}"

        print(
            f"{v:>6,} {currency} ({filename}, "
            f"inliers={n['best']['inl']}){flag}"
        )

        # Store filename and predicted denomination
        result[filename] = v

        if output_img:
            cv2.polylines(
                scene,
                [n["box"].astype(np.int32)],
                True,
                (0, 255, 0),
                3
            )

           
        # Calculate detected banknote dimensions
        width = np.linalg.norm(n["box"][0] - n["box"][1])
        height = np.linalg.norm(n["box"][0] - n["box"][3])

        # Calculate font size relative to banknote dimensions
        font_scale = max(0.5, min(width / 180, height / 60))

        # Calculate text thickness dynamically
        thickness = max(1, int(font_scale * 2))

        # Text position
        x, y = n["box"][0].astype(int)

        cv2.putText(
            scene,
            str(v) + ("?" if flag else ""),
            (x + 10, y + int(30 * font_scale)),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (0, 0, 255),
            thickness,
            cv2.LINE_AA
        )

    print(f"\nNotes: {len(notes)}   TOTAL: {total:,} {currency}")

    if output_img:
        cv2.imwrite(output_img, scene)

    return result
    
if __name__ == "__main__":
    detection()
