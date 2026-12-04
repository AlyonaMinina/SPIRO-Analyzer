# SPIRO Analyzer

A semi-automated software combining the previously separated ImageJ macro and R scripts of SPIRO assays into a single GUI that uses OpenCV.

<details>
<summary>Experiment setup </summary>

Here you can load experiment, adjust dates and time stamps, correct for drift, set scale in cm and crop out unnecessary image area.

**Step-by-step**

**Open the time-lapse**
- Open an experiment folder or load a saved session. 
- SPIRO reads plate numbers, timestamps and day or night labels from SPIRO filenames.
- Experiment information shows the frame counts for each plate. In the same submenu you can edit experiment start time stamp, this will shifts the timestamps in the image filenames and file times by the same amount, preserving the intervals between images. this feature is useful if the experiment was ran on a SPIRO with unsynchronized clock.
<br>

**Calibrate the image scale in cm**
- the 3D printed scale bar is automatically detected
- user can scroll up and down to zoom in and out no the preview image
- the line indicating the scale bar estimate can be can be manually adjusted. The adjustment is implemented after the button "Apply" is clicked
- the same scaling is applied to all images within the opened experiment folder.
<br>

**Align frames and save edits**
- Drift correction aligns each plate’s frames to a reference. -
- User can compare the original and corrected images side by side, then use the corrected data for analysis if the alignment looks right.
- Save the edits can save a session and export corrected TIFF stacks, with optional cropping and night images in greyscale.
</details>


<details>
<summary>Seed germination </summary>
Detect seeds per group per plate and  track their germination.
<br>
<br>

  **Step-by-step**
- Select a plate to be analyzed (you can analyze all or some plates in any order)
- Draw and name test groups
- Trim the time-lapse if needed
- Run Detect seeds and review their positions and masks in the plate preview
- Use Segmentation settings to adjust sensitivity, if necessary.
  
**How germination is detected**
<br>
SPIRO compares each seed perimeter to its early baseline. It looks for a protrusion beyond the original seed contour that stays in the same direction while the perimeter exceeds the chosen threshold. Once that pattern persists for the selected number of consecutive frames, SPIRO reports the first frame in that sequence as the germination time.

**How to read the results**
<br>
The germination table reports the confirmed frame and elapsed hours. The curves show the estimated percentage germinated over time. Seeds without a detected event contribute through their last usable frame. The seed measurements CSV includes contour area in cm² and perimeter in cm when calibrated.
</details>

<details>
<summary>Root system growth</summary>

**Step-by-step**
-	Select a plate 
-	Use click and drag to draw a ROI for each test groups. Groups will be automatically loaded from the Germination assay tab, if you ran germination analysis, you can adjust the ROI size to accommodate roots.
-	If needed, adjust the frame range 
-	Select normalization approach for calculating elapsed time: it can be calculated from the germination event detected for the corresponding seed (requires germination assay being completed before the root growth assay) or allows user to pick any frame that will be used as time 0. Frames before it will be annotated as negative elapsed time.
-	Tracking can use seed positions from the germination assay or find seedling anchors in the selected groups. 
-	Preview segmentation on the current frame to compare settings such as Local median and Rolling ball before running tracking.
-	Run track root systems
<br>

**How roots are quantified**
<br>
SPIRO traces the main root from the seedling base and uses connections and previous frames to identify branches. It sums the distance along each centerline in centimeters and reports primary length, summed lateral length, summed adventitious length, and total length. The total uses the components you select. Lateral root count is the number of resolved lateral traces on each seedling. The All groups count curve sums usable seedling counts, while the bar chart shows mean count per seedling.
<br>

**Time reference**
<br>
Choose the detected germination event for each seedling or a frame to use as time zero. Use a selected frame for time-lapses that start with seedlings. Roots and shoots share the reference. A plate override changes it for that plate in both tabs. Changing the reference shifts the time axis and keeps each frame’s measurement.
<br>

**Growth curves and bar charts**
<br>
Plate chart shows individual seedlings. For length, area and colour, All groups shows group means with 95% confidence bands when at least three seedlings contribute. Bars show the group mean ± standard deviation at 24, 48, 72 hours and subsequent available intervals. Missing observations are left out. Tukey HSD compares groups within each time point. Groups sharing a letter have no statistically detected difference at that interval.
Review and save results
Use Measurements to inspect flagged values, jump to the source frame, or exclude a row or individual measurement. Tracking saves results for the plates processed so far. Use Save results after editing the time reference or exclusions to update the CSVs and charts.
</details>


<details>
<summary> Shoot system growth </summary>

  **Step-by-step**
- Select a plate
- If needed adjust the frame range
- Create or adjust ROIs for each test groups. If Germination or Root growth assays were performed, Shoot assay automatically load the ROIs from them.
- Use the shoot outline in the preview to review segmentation.
- Run tracking of the shoot systems
<br>

**Shoot area**
SPIRO counts the pixels in the shoot mask and converts them to projected area in square metric units. A change in leaf angle or overlap can change the visible area. Night area estimates can use recent daylight outlines as a guide.
<br>

**How colour is quantified**
<br>
Chlorosis (Normalize to R) is mean green intensity divided by mean red intensity inside the whole shoot mask. Normalize to B divides the same mean green intensity by mean blue intensity. These are daylight greenness ratios. If a 24-hour endpoint falls at night, SPIRO uses the closest daylight frame for the ratio and keeps the nominal endpoint label.
<br>

**Time reference**
<br>
Choose the detected germination event for each seedling or a frame to use as time zero. Use a selected frame for time-lapses that start with seedlings. Roots and shoots share the reference. A plate override changes it for that plate in both tabs. Changing the reference shifts the time axis and keeps each frame’s measurement.
<br>

**Growth curves and bar charts**
<br>
Plate chart shows individual seedlings. For length, area and colour, All groups shows group means with 95% confidence bands when at least three seedlings contribute. Bars show the group mean ± standard deviation at 24, 48, 72 hours and subsequent available intervals. Missing observations are left out. Tukey HSD compares groups within each time point. Groups sharing a letter have no statistically detected difference at that interval.
<br>

**Review and save results**
Use Measurements to review tracking status, jump to a frame, or exclude a row. Results include per-seedling data, group summaries and the available charts.
</details>

<details>
<summary> Combined analysis </summary>

**Step-by-step**
- Select the assay and add experiments with saved results.
- Choose a results folder for each experiment and review which plates and groups to include.
- Giving groups the same combined name pools them for comparison.
- For growth, choose a common time reference and optionally limit the analysis to the shortest time-lapse.
<br>

**How groups are compared**
<br>
Growth comparisons use either individual seedlings or plate averages at each time point. Choose the unit that received the treatment. If the treatment was applied to whole plates, seedlings within each plate are subsamples. The combined germination summary reports T50 as the time when the estimated germination curve reaches 50%, when it reaches that level.
<br>

**Save and repeat a comparison**
<br>
Save combined results exports data, statistics, charts as PNG and PDF, and a summary. The saved recipe records the input results and group selections so you can reopen the same comparison.

</details>
