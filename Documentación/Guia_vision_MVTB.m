% Machine Vision Toolbox copy-paste guide: MATLAB snippets, in paste order
% Paste only the steps you need. Numbers marked TUNE are starting values.

%% ===== 0. Setup =====

%% M00: Clear and settings   (needs: - | gives: IMAGE_FILE)
close all; clear
IMAGE_FILE = 'capture.jpg';      % image used by all later steps
% Machine Vision Toolbox must be on the path (installed as an Add-On)

%% ===== 1. Take the image =====

%% M01: Capture an image with OpenCV (through Python)   (needs: IMAGE_FILE | gives: capture.jpg)
CAMERA = 1;                      % TUNE: 0 = laptop webcam, 1 = external camera
cmd = sprintf(['py -c "import cv2; c = cv2.VideoCapture(%d); ' ...
    '[c.read() for _ in range(10)]; ok, f = c.read(); c.release(); ' ...
    'assert ok, ''no image''; cv2.imwrite(r''%s'', f)"'], CAMERA, IMAGE_FILE);
if system(cmd) ~= 0
    error('Image capture failed')
end
figure; idisp(iread(IMAGE_FILE)); title('Captured frame')

%% ===== 2. Load the image =====

%% M02: Load the image   (needs: IMAGE_FILE | gives: im, im_full, uoff, voff, sf)
im = iread(IMAGE_FILE, 'double');   % colour, values 0..1
im_full = im;                    % full image, kept for the final overlay
uoff = 0; voff = 0; sf = 1;      % crop offset and scale, updated in section 3
fprintf('size: %d x %d\n', size(im, 2), size(im, 1));
figure; idisp(im); title('Loaded image')

%% ===== 3. Steps that need the colour image (im) =====

%% M03: Crop to the work area   (needs: im | gives: im, uoff, voff)
ROI = [311 576; 21 331];         % TUNE: [umin umax; vmin vmax] in pixels of im
im = iroi(im, ROI);
uoff = uoff + (ROI(1,1) - 1) / sf;   % where the crop starts (full-image pixels)
voff = voff + (ROI(2,1) - 1) / sf;
figure; idisp(im); title('Cropped to the work area')

%% M04: Scale the image   (needs: im | gives: im, sf)
SCALE = 0.5;                     % TUNE: below 1 makes the image smaller and faster
im = iscale(im, SCALE);
sf = sf * SCALE;                 % remember the scale for converting back
figure; idisp(im); title(sprintf('Scaled by %g', SCALE))

%% M05: Hue, saturation and value planes   (needs: im | gives: hsv)
hsv = colorspace('RGB->HSV', im);    % hue in degrees, saturation and value 0..1
figure; idisp(hsv(:,:,1)); title('Hue')
figure; idisp(hsv(:,:,2)); title('Saturation')
figure; idisp(hsv(:,:,3)); title('Value (brightness)')

%% M06: Blue chromaticity   (needs: im | gives: b)
b = im(:,:,3) ./ (sum(im, 3) + 1e-6);    % share of blue in each pixel, 0..1
figure; idisp(b); title('Blue chromaticity (mat is bright)')

%% M07: Colour mask: everything that is not blue   (needs: b | gives: bw)
BLUE_LIMIT = 0.28;               % TUNE: the mat is above this value
bw = b < BLUE_LIMIT;             % objects = 1
figure; idisp(bw); title('Colour mask: not blue')

%% M08: k-means colour clusters   (needs: im | gives: clusters, bw)
K = 3;                           % TUNE: number of colour clusters
rng(0);                          % same result every run
% Corke's kmeans is hidden by the Statistics Toolbox one, and it needs his
% compiled helpers in the mex folder: put both folders first on the path
vdir = fileparts(which('colorkmeans'));
old_path = addpath(fullfile(vdir, 'mex'), vdir, '-begin');
clusters = colorkmeans(im, K);   % labels 1 .. K
path(old_path);                  % restore the normal path
counts = arrayfun(@(k) nnz(clusters == k), 1:K);
disp('pixels per cluster:'); disp(counts)
figure; idisp(clusters); title(sprintf('k-means: %d colour clusters', K))
[~, C] = min(counts);            % TUNE: number of the cluster that holds the blocks
bw = clusters == C;              % objects = 1
figure; idisp(bw); title(sprintf('Cluster %d as a mask', C))

%% ===== 4. Convert to greyscale =====

%% M09: Convert to greyscale   (needs: im | gives: gray)
gray = imono(im);
figure; idisp(gray); title('Greyscale')

%% ===== 5. Steps that need the greyscale image (gray) =====

%% M10: Smooth (reduce noise)   (needs: gray | gives: gray)
SIGMA = 1.5;                     % TUNE: larger = more blur
gray = ismooth(gray, SIGMA);
figure; idisp(gray); title(sprintf('Smoothed, sigma = %g', SIGMA))

%% M11: Stretch the contrast   (needs: gray | gives: gray)
gray = istretch(gray);           % darkest pixel -> 0, brightest -> 1
figure; idisp(gray); title('Contrast stretched')

%% M12: Histogram of grey levels   (needs: gray | gives: -)
figure; ihist(gray); title('Histogram: choose a threshold between the peaks')

%% M13: Canny edges   (needs: gray | gives: edges)
edges = icanny(gray, 1);         % 1 = sigma of the smoothing
figure; idisp(edges); title('Canny edges')

%% M14: Sobel gradient magnitude   (needs: gray | gives: gx, gy, grad)
gx = iconvolve(gray, ksobel());  % derivative in u
gy = iconvolve(gray, ksobel()'); % derivative in v
grad = sqrt(gx.^2 + gy.^2);
figure; idisp(grad); title('Gradient magnitude')

%% M15: Hough lines (needs edges from the Canny step)   (needs: gray, edges | gives: lines)
h = Hough(edges, 'suppress', 5);
NLINES = 10;                     % TUNE: number of strongest lines to keep
lines = h.lines();
lines = lines(1:min(NLINES, numel(lines)));
figure; idisp(gray); title('Hough lines')
lines.plot('r--')

%% M16: Harris corners   (needs: gray | gives: corners)
corners = icorner(gray, 'nfeat', 20, 'edgegap', 10);   % TUNE: number of corners
figure; idisp(gray); title('Harris corners')
corners.plot('ws')

%% ===== 6. Convert to binary (black and white) =====

%% M17: Fixed threshold   (needs: gray | gives: bw)
T = 0.30;                        % TUNE: read it from the histogram
bw = gray < T;                   % dark objects = 1; use > for bright objects
figure; idisp(bw); title(sprintf('Threshold at %.2f', T))

%% M18: Otsu threshold (automatic)   (needs: gray | gives: bw)
T = otsu(gray);                  % best split between dark and bright
bw = gray < T;                   % dark objects = 1; use > for bright objects
figure; idisp(bw); title(sprintf('Otsu threshold = %.2f', T))

%% M19: Interactive threshold (slider)   (needs: gray | gives: bw)
[bw, T] = ithresh(gray);         % move the slider, close the window when done
figure; idisp(bw); title(sprintf('Interactive threshold = %.2f', T))

%% M20: Adaptive threshold, Niblack (uneven lighting)   (needs: gray | gives: bw)
KNIB = -0.2;                     % TUNE: more negative = stricter
W2 = 12;                         % TUNE: half-width of the local window (pixels)
t_local = niblack(gray, KNIB, W2);
bw = gray < t_local;             % dark compared with the neighbourhood = 1
figure; idisp(bw); title('Adaptive threshold (Niblack)')

%% ===== 7. Steps that need the binary image (bw) =====

%% M21: Opening: remove small specks   (needs: bw | gives: bw)
SE = ones(5);                    % TUNE: structuring element size
bw = iopen(bw, SE);
figure; idisp(bw); title('After opening')

%% M22: Closing: fill small holes and gaps   (needs: bw | gives: bw)
SE = ones(5);                    % TUNE: structuring element size
bw = iclose(bw, SE);
figure; idisp(bw); title('After closing')

%% M23: Erosion and dilation   (needs: bw | gives: eroded, dilated)
SE = ones(3);                    % TUNE
eroded = ierode(bw, SE);         % objects shrink
dilated = idilate(bw, SE);       % objects grow
figure; idisp(eroded); title('Eroded')
figure; idisp(dilated); title('Dilated')

%% M24: Thinning to a skeleton   (needs: bw | gives: skeleton)
skeleton = ithin(bw);
figure; idisp(skeleton); title('Skeleton')

%% M25: Label connected regions   (needs: bw | gives: lab, nlab)
[lab, nlab] = ilabel(bw);        % every region gets its own number
fprintf('regions (including background): %d\n', nlab);
figure; idisp(lab, 'colormap', 'jet'); title(sprintf('%d labelled regions', nlab))

%% ===== 8. Blob analysis (needs bw) =====

%% M26: Find blobs   (needs: bw, im | gives: blobs)
blobs = iblobs(bw, 'class', 1, 'boundary');   % class 1 = object pixels
fprintf('%d blobs found\n', numel(blobs));
figure; idisp(im); title(sprintf('All %d blobs', numel(blobs)))
blobs.plot_box('y')

%% M27: Keep only blob-sized objects   (needs: blobs, im | gives: blobs)
AREA = [150 5000];               % TUNE: min and max area in pixels of im
keep = blobs.area >= AREA(1) & blobs.area <= AREA(2) & ~blobs.touch;
blobs = blobs(keep);             % ~touch: drop blobs cut by the border
fprintf('%d blobs left\n', numel(blobs));
figure; idisp(im); title(sprintf('%d blobs after filtering', numel(blobs)))
blobs.plot_box('g')

%% M28: Sort by size and keep the N largest   (needs: blobs, im | gives: blobs, N)
N = 3;                           % TUNE: number of blocks
[~, order] = sort(blobs.area, 'descend');
blobs = blobs(order(1:min(N, numel(order))));
figure; idisp(im); title(sprintf('%d largest blobs', numel(blobs)))
blobs.plot_box('g')
blobs.plot('r+')

%% M29: Centre of blob M   (needs: blobs, im | gives: M, uc, vc)
M = 1;                           % TUNE: 1 = first (largest) blob
uc = blobs(M).uc;  vc = blobs(M).vc;
fprintf('blob %d: centre u = %.1f, v = %.1f (pixels of im)\n', M, uc, vc);
figure; idisp(im); title(sprintf('Centre of blob %d', M))
blobs(M).plot_box('r')
blobs(M).plot('r+')

%% M30: Size, shape and orientation   (needs: blobs, im | gives: -)
for k = 1:numel(blobs)
    fprintf('%d: area=%.0f  bbox=[%d %d %d %d]  angle=%.1f deg  circularity=%.2f\n', ...
        k, blobs(k).area, blobs(k).umin, blobs(k).umax, blobs(k).vmin, blobs(k).vmax, ...
        rad2deg(blobs(k).theta), blobs(k).circularity);
end
figure; idisp(im); title('Equivalent ellipses')
blobs.plot_ellipse('m')

%% M31: Centres in full-image pixels   (needs: blobs, uoff, voff, sf, im_full | gives: centres)
centres = [blobs.uc' / sf + uoff, blobs.vc' / sf + voff];
disp('centres (u, v) in the full image:'); disp(round(centres, 1))
figure; idisp(im_full); title('Blob centres on the full image')
hold on; plot(centres(:,1), centres(:,2), 'r+', 'MarkerSize', 15, 'LineWidth', 2)

%% ===== 9. Use the result =====

%% M32: Pixels to robot millimetres   (needs: centres, im_full | gives: centres_mm)
% Calibration points (measured with OpenCV, pixels start at 0): use your own values
P_pix = [548 415 444 508; 200 148 242 274];   % u; v  (one point per column)
P_mm  = [ 55 -140 -90  -1; 350 425 284 243];  % X; Y
H = homography(P_pix, P_mm);
centres_mm = homtrans(H, centres' - 1)';      % -1: MATLAB pixels start at 1
disp('centres (X, Y) in mm:'); disp(round(centres_mm, 1))
figure; idisp(im_full); title('Blob positions in robot mm')
hold on
for k = 1:size(centres, 1)
    plot(centres(k,1), centres(k,2), 'r+', 'MarkerSize', 15, 'LineWidth', 2)
    text(centres(k,1) + 8, centres(k,2) - 8, ...
        sprintf('(%.0f, %.0f)', centres_mm(k,1), centres_mm(k,2)), 'Color', 'y')
end
