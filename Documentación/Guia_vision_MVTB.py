# Machine Vision Toolbox copy-paste guide: Python snippets, in paste order
# Paste only the steps you need. Numbers marked TUNE are starting values.

## ===== 0. Setup =====

## P00: Imports and settings   (needs: - | gives: IMAGE_FILE)
import numpy as np
import cv2
import matplotlib.pyplot as plt
from machinevisiontoolbox import Image

plt.ion()                        # show figures without stopping the script
IMAGE_FILE = "capture.jpg"       # image used by all later steps

## ===== 1. Take the image =====

## P01: Capture an image with OpenCV   (needs: IMAGE_FILE | gives: capture.jpg)
CAMERA = 1                       # TUNE: 0 = laptop webcam, 1 = external camera
cap = cv2.VideoCapture(CAMERA)
if not cap.isOpened():
    raise RuntimeError("Could not open camera")
for _ in range(10):              # let auto-exposure settle
    cap.read()
ret, frame = cap.read()
cap.release()
if not ret:
    raise RuntimeError("Failed to capture image")
cv2.imwrite(IMAGE_FILE, frame)
Image(frame, colororder="BGR").disp(title="Captured frame")

## ===== 2. Load the image =====

## P02: Load the image   (needs: IMAGE_FILE | gives: im, im_full, uoff, voff, sf)
im = Image.Read(IMAGE_FILE, dtype="float32")   # colour, values 0..1
im_full = im                     # full image, kept for the final overlay
uoff, voff, sf = 0, 0, 1.0       # crop offset and scale, updated in section 3
print("size:", im.width, "x", im.height)
im.disp(title="Loaded image")

## ===== 3. Steps that need the colour image (im) =====

## P03: Crop to the work area   (needs: im | gives: im, uoff, voff)
ROI = [310, 575, 20, 330]        # TUNE: [umin, umax, vmin, vmax] in pixels of im
im = im.roi(ROI)
uoff = uoff + ROI[0] / sf        # remember where the crop starts (full-image pixels)
voff = voff + ROI[2] / sf
im.disp(title="Cropped to the work area")

## P04: Scale the image   (needs: im | gives: im, sf)
SCALE = 0.5                      # TUNE: below 1 makes the image smaller and faster
im = im.scale(SCALE)
sf = sf * SCALE                  # remember the scale for converting back
im.disp(title=f"Scaled by {SCALE}")

## P05: Hue, saturation and value planes   (needs: im | gives: hsv)
hsv = im.colorspace("hsv")
hsv.plane("h").disp(title="Hue")
hsv.plane("s").disp(title="Saturation")
hsv.plane("v").disp(title="Value (brightness)")

## P06: Blue chromaticity   (needs: im | gives: b)
R, G, B = im.plane("R"), im.plane("G"), im.plane("B")
b = B / (R + G + B + 1e-6)       # share of blue in each pixel, 0..1
b.disp(title="Blue chromaticity (mat is bright)")

## P07: Colour mask: everything that is not blue   (needs: b | gives: bw)
BLUE_LIMIT = 0.28                # TUNE: the mat is above this value
bw = b < BLUE_LIMIT              # objects = True
bw.disp(title="Colour mask: not blue")

## P08: k-means colour clusters   (needs: im | gives: clusters, bw)
K = 3                            # TUNE: number of colour clusters
clusters, centroids, resid = im.kmeans_color(k=K, seed=0)
counts = [int((clusters.array == k).sum()) for k in range(K)]
print("pixels per cluster:", counts)
clusters.disp(title=f"k-means: {K} colour clusters")
C = int(np.argmin(counts))       # TUNE: number of the cluster that holds the blocks
bw = clusters == C               # objects = True
bw.disp(title=f"Cluster {C} as a mask")

## ===== 4. Convert to greyscale =====

## P09: Convert to greyscale   (needs: im | gives: gray)
gray = im.mono()
gray.disp(title="Greyscale")

## ===== 5. Steps that need the greyscale image (gray) =====

## P10: Smooth (reduce noise)   (needs: gray | gives: gray)
SIGMA = 1.5                      # TUNE: larger = more blur
gray = gray.smooth(sigma=SIGMA)
gray.disp(title=f"Smoothed, sigma = {SIGMA}")

## P11: Stretch the contrast   (needs: gray | gives: gray)
gray = gray.stretch()            # darkest pixel -> 0, brightest -> 1
gray.disp(title="Contrast stretched")

## P12: Histogram of grey levels   (needs: gray | gives: hist)
hist = gray.hist()
hist.plot(title="Histogram: choose a threshold between the peaks")

## P13: Canny edges   (needs: gray | gives: edges)
# This toolbox version ignores th0/th1 and picks thresholds from the mean pixel
# value, which only works for 8-bit images: convert to uint8 first
edges = gray.to("uint8").canny()
edges.disp(title="Canny edges")

## P14: Sobel gradient magnitude   (needs: gray | gives: gx, gy, grad)
gx, gy = gray.gradients()        # Sobel derivatives in u and v
grad = (gx * gx + gy * gy).sqrt()
grad.disp(title="Gradient magnitude")

## P15: Hough lines (needs edges from the Canny step)   (needs: gray, edges | gives: lines)
h = edges.Hough()
MINVOTES = 40                    # TUNE: fewer lines with a higher value
lines = h.lines(MINVOTES)
print(len(lines), "lines")
gray.disp(title="Hough lines")
h.plot_lines(lines, "r--")
plt.axis([0, gray.width, gray.height, 0])   # keep the view on the image

## P16: Harris corners   (needs: gray | gives: corners)
corners = gray.Harris(nfeat=20)  # TUNE: number of corners
gray.disp(title="Harris corners")
corners.plot()

## ===== 6. Convert to binary (black and white) =====

## P17: Fixed threshold   (needs: gray | gives: bw)
T = 0.30                         # TUNE: read it from the histogram
bw = gray < T                    # dark objects = True; use > for bright objects
bw.disp(title=f"Threshold at {T}")

## P18: Otsu threshold (automatic)   (needs: gray | gives: bw)
T = gray.otsu()                  # best split between dark and bright
bw = gray < T                    # dark objects = True; use > for bright objects
bw.disp(title=f"Otsu threshold = {T:.2f}")

## P19: Interactive threshold (slider)   (needs: gray | gives: -)
gray.threshold_interactive()     # move the slider, read the value, use it in T above

## P20: Adaptive threshold (uneven lighting)   (needs: gray | gives: bw)
BLOCK = 25                       # TUNE: odd window size in pixels
OFFSET = 0.03                    # TUNE: how much darker than the surroundings
local_mean = gray.smooth(h=BLOCK // 2, sigma=BLOCK / 4)
bw = gray < local_mean - OFFSET  # dark compared with the neighbourhood = True
bw.disp(title="Adaptive threshold")

## ===== 7. Steps that need the binary image (bw) =====

## P21: Opening: remove small specks   (needs: bw | gives: bw)
SE = np.ones((5, 5))             # TUNE: structuring element size
bw = bw.open(SE)
bw.disp(title="After opening")

## P22: Closing: fill small holes and gaps   (needs: bw | gives: bw)
SE = np.ones((5, 5))             # TUNE: structuring element size
bw = bw.close(SE)
bw.disp(title="After closing")

## P23: Erosion and dilation   (needs: bw | gives: eroded, dilated)
SE = np.ones((3, 3))             # TUNE
eroded = bw.erode(SE)            # objects shrink
dilated = bw.dilate(SE)          # objects grow
eroded.disp(title="Eroded")
dilated.disp(title="Dilated")

## P24: Thinning to a skeleton   (needs: bw | gives: skeleton)
skeleton = bw.thin()
skeleton.disp(title="Skeleton")

## P25: Label connected regions   (needs: bw | gives: lab, nlab)
lab, nlab = bw.labels_binary()   # every region gets its own number
print("regions (including background):", nlab)
lab.disp(colormap="jet", title=f"{nlab} labelled regions")

## ===== 8. Blob analysis (needs bw) =====

## P26: Find blobs   (needs: bw, im | gives: blobs)
blobs = bw.blobs()
print(len(blobs), "blobs found")
im.disp(title=f"All {len(blobs)} blobs")
blobs.plot_box(color="yellow")

## P27: Keep only blob-sized objects   (needs: blobs, im | gives: blobs)
AREA = [150, 5000]               # TUNE: min and max area in pixels of im
blobs = blobs.filter(area=AREA, touch=False)   # touch=False: drop blobs cut by the border
print(len(blobs), "blobs left")
im.disp(title=f"{len(blobs)} blobs after filtering")
blobs.plot_box(color="green")

## P28: Sort by size and keep the N largest   (needs: blobs, im | gives: blobs, N)
N = 3                            # TUNE: number of blocks
blobs = blobs.sort(by="area", reverse=True)[:N]
im.disp(title=f"{len(blobs)} largest blobs")
blobs.plot_box(color="green")
blobs.plot_centroid(label=True)

## P29: Centre of blob M   (needs: blobs, im | gives: M, uc, vc)
M = 0                            # TUNE: 0 = first (largest) blob
uc, vc = blobs[M].uc, blobs[M].vc
print(f"blob {M}: centre u = {uc:.1f}, v = {vc:.1f} (pixels of im)")
im.disp(title=f"Centre of blob {M}")
blobs[M].plot_box(color="red")
blobs[M].plot_centroid()

## P30: Size, shape and orientation   (needs: blobs, im | gives: -)
for k, blob in enumerate(blobs):
    print(f"{k}: area={blob.area:.0f}  bbox={blob.bbox}  "
          f"angle={np.degrees(blob.orientation):.1f} deg  circularity={blob.circularity:.2f}")
im.disp(title="Equivalent ellipses")
blobs.plot_ellipse(color="magenta")

## P31: Centres in full-image pixels   (needs: blobs, uoff, voff, sf, im_full | gives: centres)
centres = np.column_stack((blobs.uc / sf + uoff, blobs.vc / sf + voff))
print("centres (u, v) in the full image:\n", np.round(centres, 1))
im_full.disp(title="Blob centres on the full image")
plt.plot(centres[:, 0], centres[:, 1], "r+", markersize=15, markeredgewidth=2)

## ===== 9. Use the result =====

## P32: Pixels to robot millimetres   (needs: centres, im_full | gives: centres_mm)
# Calibration points: replace with your own measured values
P_pix = np.array([[548, 200], [415, 148], [444, 242], [508, 274]], dtype=np.float32)
P_mm = np.array([[55, 350], [-140, 425], [-90, 284], [-1, 243]], dtype=np.float32)
H, _ = cv2.findHomography(P_pix, P_mm)
pts = centres.reshape(-1, 1, 2).astype(np.float32)
centres_mm = cv2.perspectiveTransform(pts, H).reshape(-1, 2)
print("centres (X, Y) in mm:\n", np.round(centres_mm, 1))
im_full.disp(title="Blob positions in robot mm")
for (u, v), (x, y) in zip(centres, centres_mm):
    plt.plot(u, v, "r+", markersize=15, markeredgewidth=2)
    plt.text(u + 8, v - 8, f"({x:.0f}, {y:.0f})", color="yellow")

## P33: Keep the windows open   (needs: - | gives: -)
plt.show(block=True)             # put this at the very end of the script
