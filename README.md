<h1>
  <img src="https://github.com/AlyonaMinina/SPIRO-Analyzer/blob/main/SPIRO%20Analyzer%20Open%20CV/spiro_preview.png?raw=true" width="64" align="center">
  SPIRO Analyzer
</h1>

<br>
A semi-automated software combining the previously separated ImageJ macro and R scripts of SPIRO assays into a single GUI that uses OpenCV.<br>
<br>
The Info tab in SPIRO Analyzer explains in more detail how each measurement is made, with links to the relevant papers.<br>
<br>
New to SPIRO Analyzer? Install it as described under "How to start SPIRO Analyzer" further down, then follow the two sections right below.<br>
<br>
<details>
<summary> Before you start: which folder to open </summary>
<br>

SPIRO Analyzer needs the experiment folder containing all SPIRO images for the selected experiment (Inside the experiment folder there is one folder per plate, named plate1, plate2 and so on, each holding that plate's images):

    My experiment            <- open this folder
    ├── plate1
    │   ├── plate1-20250301-143000-day.png
    │   ├── plate1-20250301-150000-night.png
    │   └── ...
    ├── plate2
    └── ...

- Open the folder that contains the plate folders, not a plate folder itself and not a single image.
- Keep the image names as SPIRO wrote them: the plate number, date, time and day or night are read from the names.
- SPIRO Analyzer saves its results into a new folder called Analysis inside the experiment folder, so the experiment folder must be on a drive you can write to (copy it from a read-only drive first).
</details>

<details>
<summary> Quick start: your first analysis </summary>
<br>

A ROI (region of interest) is a rectangle you draw on a plate around the seeds or seedlings of one test group, for example one genotype or one treatment. Everything inside it is analyzed as that group.

1. **Open the experiment.** In the Experiment setup tab, click "Open experiment" and choose the experiment folder. Wait until the bar at the bottom of the window is full: the images are being loaded.
2. **Check the scale.** Under Scale calibration, check that the line lies along the scale bar on the plate. If not, move its ends and click "Apply". All lengths and areas depend on this.
3. **Correct for drift (recommended).** Plates can shift slightly during a long time-lapse. Click "Run drift correction", compare the original and corrected images, and tick "Use corrected data for analysis" if the corrected images look steadier.
4. **Germination assay.** In the Seed germination tab:
   - select a plate;
   - click and drag on the plate to draw a ROI around each group's seeds; double-click a group in the list to give it a name;
   - click "Detect seeds" and check that every seed is found;
   - click "Track germination".
   
   Repeat for the other plates. The results are saved automatically.
5. **Roots or Shoots assays.** In the Root system growth or Shoot system growth tab, select a plate. The groups from the germination tab appear by themselves; enlarge the rectangles if the roots or shoots grow beyond them. Choose the time point that counts as 0 h, then click "Track root systems" or "Track shoot systems".
6. **Look at the results.** In each tab, switch the menu above the plate image from "Plate preview" to a chart, for example "All groups" or "Live chart". Or open the Analysis folder inside the experiment folder (see "Where the results are saved" below).

Tracking can take several minutes per plate. The bar at the bottom of the window shows the progress: the program has not frozen while it moves.

Your work is saved as you go. When you open the same experiment folder again, SPIRO Analyzer asks whether to continue where you left off.
</details>

<details>
<summary>Experiment setup </summary>

Here you can load an experiment, adjust dates and time stamps, correct for drift, set the scale in cm and crop out unnecessary image area.

**Step-by-step**

**Open the time-lapse**
- Open an experiment folder or load a saved session.
- SPIRO Analyzer reads plate numbers, timestamps and day or night labels from SPIRO filenames.
- Experiment information shows the frame counts for each plate. Here you can also edit the experiment start time stamp ("Edit experiment start…"). This shifts the timestamps in the image filenames and file times by the same amount, preserving the intervals between images. This is useful if the experiment was run on a SPIRO with an unsynchronized clock.
<br>

**Calibrate the image scale in cm**
- The 3D printed scale bar is detected automatically.
- Scroll up and down to zoom in and out on the preview image.
- The line indicating the scale bar estimate can be adjusted manually. The adjustment is applied after you click "Apply".
- The same scale is applied to all images in the opened experiment folder.
<br>

**Align frames and save edits**
- Drift correction aligns each plate’s frames to a reference frame.
- Compare the original and corrected images side by side, then tick "Use corrected data for analysis" if the alignment looks right.
- "Save the edits" saves a session and can export corrected TIFF stacks, with optional cropping and night images in greyscale.
</details>


<details>
<summary>Seed germination </summary>
Detect seeds per group per plate and track their germination.
<br>
<br>

**Step-by-step**
- Select a plate to be analyzed (you can analyze all or some plates, in any order).
- Draw and name test groups.
- Trim the time-lapse if needed.
- Click "Detect seeds" and review their positions and masks in the plate preview.
- Use Segmentation settings to adjust sensitivity, if necessary.
- Click "Track germination". The results are saved automatically.

**How germination is detected**
<br>
SPIRO Analyzer compares each seed perimeter to its early baseline. It looks for a protrusion beyond the original seed contour that stays in the same direction while the perimeter exceeds the chosen threshold. Once that pattern persists for the selected number of consecutive frames, SPIRO Analyzer reports the first frame in that sequence as the germination time.

**How to read the results**
<br>
The germination table reports the confirmed frame and elapsed hours. The curves show the estimated percentage germinated over time. Seeds without a detected event contribute through their last usable frame. The seed measurements CSV includes contour area in cm² and perimeter in cm when calibrated.

**Final germination and T50**
<br>
Final germination is the percentage of analyzed seeds that germinated by the end of the time-lapse. T50 is the time until half of the seeds that germinate have germinated (Coolbear et al. 1984), so it measures germination speed apart from how many seeds germinate. The T50 file gives each group's T50 with a 95% confidence interval and letters comparing the groups: groups sharing a letter have no statistically detected difference.

**Live chart**
<br>
Plays the plate time-lapse beside the germination curve. Seeds are ringed in red until they germinate and in green from the germination frame on. "Export GIF / MP4" saves the animation, optionally with night frames in greyscale.
</details>

<details>
<summary>Root system growth</summary>

**Step-by-step**
- Select a plate.
- Click and drag to draw a ROI for each test group. If you ran the germination analysis, its groups are loaded automatically; you can adjust the ROI size to fit the roots.
- If needed, adjust the frame range.
- Choose what growth is normalized to, that is, which time point counts as 0 h: the germination event detected for each seed (requires the germination analysis to be done first), or any frame you pick ("User-defined time point"). Frames before it get negative times.
- Tracking can use seed positions from the germination assay or find seedling anchors in the selected groups.
- Preview segmentation on the current frame to compare settings such as Local median and Rolling ball before running tracking.
- Click "Track root systems".
<br>

**How roots are quantified**
<br>
SPIRO Analyzer traces the main root from the seedling base and uses connections and previous frames to identify branches. It sums the distance along each centerline in centimeters and reports primary length, summed lateral length, summed adventitious length, and total length. The total uses the components you select. Lateral root count is the number of resolved lateral traces on each seedling. The All groups count curve sums usable seedling counts, while the bar chart shows mean count per seedling.
<br>

**Time reference**
<br>
Choose the detected germination event for each seedling or a frame to use as time zero. Use a selected frame for time-lapses that start with seedlings. Roots and shoots share the reference. A plate override changes it for that plate in both tabs. Changing the reference shifts the time axis and keeps each frame’s measurement.
<br>

**Growth curves and bar charts**
<br>
Plate chart shows individual seedlings. For length, area and colour, All groups shows group means with 95% confidence bands when at least three seedlings contribute. Bars show the group mean ± standard deviation at 24, 48, 72 hours and subsequent available intervals. Missing observations are left out. Tukey HSD compares groups within each time point. Groups sharing a letter have no statistically detected difference at that interval.
<br>

**Live chart**
<br>
Plays the plate time-lapse beside a growth chart of one measurement. "Export GIF / MP4" saves the animation.
<br>

**Review and save results**
<br>
Use Measurements to inspect flagged values, jump to the source frame, or exclude a row or individual measurement. Tracking saves results for the plates processed so far. Use "Save results" after editing the time reference or exclusions to update the CSVs and charts.
</details>


<details>
<summary> Shoot system growth </summary>

**Step-by-step**
- Select a plate.
- If needed, adjust the frame range.
- Create or adjust a ROI for each test group. If the germination or root analysis was done, its ROIs are loaded automatically.
- Use the shoot outline in the preview to review segmentation.
- Click "Track shoot systems".
<br>

**Shoot area**
<br>
SPIRO Analyzer counts the pixels in the shoot mask and converts them to projected area in µm². A change in leaf angle or overlap can change the visible area. Night area estimates can use recent daylight outlines as a guide.
<br>

**How colour is quantified**
<br>
Green/red ratio is the mean green intensity divided by the mean red intensity inside the whole shoot mask. Green/blue ratio divides the same mean green intensity by the mean blue intensity. Both are measured on daylight frames only. If a 24-hour endpoint falls at night, SPIRO Analyzer uses the closest daylight frame and keeps the nominal endpoint label.
<br>

**How to read the colour ratios**
<br>
A higher ratio means a greener shoot, for example from more chlorophyll. A lower ratio has several possible causes, and the two ratios together hint at which one: chlorosis (yellowing) lowers green/red while green/blue changes little; anthocyanins (purple shoots), senescence and browning usually lower both. Lighting and camera settings change the values, so compare groups within an experiment rather than absolute values between SPIROs.
<br>

**Time reference**
<br>
Choose the detected germination event for each seedling or a frame to use as time zero. Use a selected frame for time-lapses that start with seedlings. Roots and shoots share the reference. A plate override changes it for that plate in both tabs. Changing the reference shifts the time axis and keeps each frame’s measurement.
<br>

**Growth curves and bar charts**
<br>
Plate chart shows individual seedlings. For length, area and colour, All groups shows group means with 95% confidence bands when at least three seedlings contribute. Bars show the group mean ± standard deviation at 24, 48, 72 hours and subsequent available intervals. Missing observations are left out. Tukey HSD compares groups within each time point. Groups sharing a letter have no statistically detected difference at that interval.
<br>

**Live chart**
<br>
Plays the plate time-lapse beside a growth chart of one measurement. "Export GIF / MP4" saves the animation.
<br>

**Review and save results**
<br>
Use Measurements to review tracking status, jump to a frame, or exclude a row. Results include per-seedling data, group summaries and the available charts.
</details>

<details>
<summary> Combined analysis </summary>

**Step-by-step**
- Select the assay and add experiments with saved results.
- Choose a results folder for each experiment and review which plates and groups to include.
- Giving groups the same combined name pools them for comparison.
- For growth, choose a common time reference and optionally limit the analysis to the shortest time-lapse.
- Click "Build charts", then "Save combined results".
<br>

**How groups are compared**
<br>
Growth comparisons use either individual seedlings or plate averages at each time point. Choose the unit that received the treatment. If the treatment was applied to whole plates, seedlings within each plate are subsamples. Germination uses the same T50 as the Seed germination tab. Each group can also be shown per experiment, to spot differences between SPIROs.
<br>

**Save and repeat a comparison**
<br>
"Save combined results" exports data, statistics, charts as PNG and PDF, and a summary. The saved recipe records the input results and group selections, so you can reopen the same comparison with "Load recipe…".

</details>

<details>
<summary> Where the results are saved </summary>

Everything is saved inside the experiment folder, in a folder called Analysis:
- Germination, Root system and Shoot system: one folder per save, named with the date and time. Saving again creates a new folder, so earlier results are kept.
- Time-lapse stacks: the drift-corrected TIFF stacks.
- Working session: lets SPIRO Analyzer reopen the experiment where you left it.

Inside each save, the folder Session parameters holds the settings used, so the analysis can be repeated.
</details>

<br>
<br>

<h3>
  <img src="https://cdn.jsdelivr.net/gh/devicons/devicon@latest/icons/windows11/windows11-original.svg" width="22">
  How to start SPIRO Analyzer on Windows
</h3>

<details>
<summary> STEP 1. Install Python (needed only once) </summary>
<br>

1. Go to https://www.python.org/downloads/
2. Click the yellow "Download Python" button and run the file you downloaded.
3. If the installer shows a box "Add python.exe to PATH", tick it.
   This is important: without it, the commands below are not found.
4. Click "Install Now" and wait until it says the installation was successful.
   If a window asks whether to continue setting up Python, answer Yes.
</details>

<details>
<summary> STEP 2. Install the packages SPIRO Analyzer needs (needed only once)</summary>
<br>

1. Download this repository (green "Code" button at the top of this page, then "Download ZIP"),
   unzip it and open the "SPIRO Analyzer Open CV" folder in File Explorer.
2. Click once in the address bar at the top of the window (where the folder
   path is shown), type  cmd  and press Enter.
   A black Command Prompt window opens, already pointing at this folder.
3. Copy this line, paste it into the black window (right-click pastes) and
   press Enter:

       python -m pip install -r requirements.txt

4. Wait until it finishes. It downloads several packages and can take a few
   minutes. It is done when the blinking cursor appears again after a line
   starting with "Successfully installed".
</details>


<details>
<summary> STEP 3. Start SPIRO Analyzer (every time) </summary>
<br>

1. Open the "SPIRO Analyzer Open CV" folder, click in the address bar, type
   cmd  and press Enter, as in step 2.
2. Type this line and press Enter:

       python spiro_analyzer_openCV_v1.py

3. The SPIRO Analyzer window opens after a few seconds.
   Keep the black window open while you work: closing it closes the program.
</details>

<details>
<summary> Troubleshooting </summary>
<br>

- "python is not recognized as an internal or external command",
  or the Microsoft Store opens when you type python<br>
    Windows cannot find Python. Try the same commands with  py  instead of
    python  (for example  py spiro_analyzer_openCV_v1.py ). If that does not
    work either, run the Python installer again, choose "Modify" or reinstall,
    tick "Add python.exe to PATH", then close the black window and open a
    new one.

- "No module named ..." (for example "No module named cv2")<br>
    The packages are missing. Do step 2 again.

- "can't open file ... spiro_analyzer_openCV_v1.py"<br>
    The black window is not pointing at the SPIRO Analyzer folder. Open it
    from the folder's address bar as described in step 3.

- The program stops with an error<br>
    Copy the text from the black window and send it to the person who gave
    you SPIRO Analyzer.
</details>
<br>
<br>

<h3>
  <img src="https://cdn.jsdelivr.net/gh/devicons/devicon@latest/icons/apple/apple-original.svg" width="22">
  How to start SPIRO Analyzer on macOS
</h3>
<details>
<summary> STEP 1. Install Python (needed only once) </summary>
<br>

1. Go to https://www.python.org/downloads/
2. Click the yellow "Download Python" button and open the .pkg file you
   downloaded.
3. Click through the installer (Continue, Agree, Install) and enter your
   Mac password when asked.
   Use this installer from python.org, not Homebrew: Homebrew's Python
   usually cannot show the SPIRO Analyzer window.
</details>

<details>
<summary> STEP 2. Install the packages SPIRO Analyzer needs (needed only once) </summary>
<br>

1. Download this repository (green "Code" button at the top of this page, then "Download ZIP")
   and unzip it. It contains the "SPIRO Analyzer Open CV" folder.
2. Open Terminal: press Command-Space, type  Terminal  and press Return.
3. In Terminal, type  cd  followed by a space (do not press Return yet).
4. Drag the "SPIRO Analyzer Open CV" folder from Finder into the Terminal
   window. Its path appears after "cd ". Now press Return.
   Terminal now points at this folder.
5. Copy this line, paste it into Terminal (Command-V) and press Return:

       python3 -m pip install -r requirements.txt

6. Wait until it finishes. It downloads several packages and can take a few
   minutes. It is done when the prompt (ending in % or $) appears again
   after a line starting with "Successfully installed".
</details>

<details>
<summary> STEP 3. Start SPIRO Analyzer (every time) </summary>
<br>

1. Open Terminal and point it at the folder, as in step 2, points 2-4.
2. Type this line and press Return:

       python3 spiro_analyzer_openCV_v1.py

3. The SPIRO Analyzer window opens after a few seconds.
   Keep Terminal open while you work: closing it closes the program.
4. The first time you open images in Desktop, Documents or Downloads, macOS
   asks whether Terminal may access that folder. Click "Allow", otherwise
   the experiment cannot be loaded.
</details>


<details>
<summary> Troubleshooting </summary>
<br>

- "command not found: python3", or a window offers to install
  "command line developer tools"<br>
    Python from python.org is not installed. Do step 1, then close
    Terminal and open it again.

- "No module named ..." (for example "No module named cv2")<br>
    The packages are missing. Do step 2 again.

- "error: externally-managed-environment"<br>
    Terminal is using Homebrew's Python instead of the python.org one.<br>
    Install Python from python.org (step 1), then close Terminal, open it
    again and repeat step 2.

- "No module named '_tkinter'"<br>
    This Python cannot show windows. Install Python from python.org
    (step 1), then close Terminal, open it again and repeat steps 2 and 3.

- "can't open file ... spiro_analyzer_openCV_v1.py"<br>
    Terminal is not pointing at the SPIRO Analyzer folder. Repeat step 2,
    points 2-4.

- The program stops with an error<br>
    Copy the text from Terminal and send it to the person who gave you
    SPIRO Analyzer.
</details>
<br>
<br>

<h3>Updating to a new version</h3>

<details>
<summary> Windows and macOS </summary>
<br>

1. Download and unzip the repository again, as in step 2.
2. Run the "pip install" line of step 2 again, with the black window (Windows) or Terminal (macOS)
   pointing at the new "SPIRO Analyzer Open CV" folder: a new version may need new packages.
3. Start SPIRO Analyzer from the new folder (step 3). You can delete the old folder.

This will not impact your previous analyses runs with older software versions: all analyses are saved inside the corresponding experiment folder, not in the SPIRO Analyzer folder.
</details>
