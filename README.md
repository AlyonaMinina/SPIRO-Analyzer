<h1>
  <img src="https://github.com/AlyonaMinina/SPIRO-Analyzer/blob/main/SPIRO%20Analyzer%20Open%20CV/spiro_preview.png?raw=true" width="64" align="center">
  SPIRO Analyzer
</h1>

<br>
A semi-automated software combining the previously separated ImageJ macro and R scripts of SPIRO assays into a single GUI that uses OpenCV.<br>
<br>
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

<br>
<br>

<h3>
  <img src="https://cdn.jsdelivr.net/gh/devicons/devicon@latest/icons/windows11/windows11-original.svg" width="22">
  How to start SPIRO Analyzer on Windows
</h3>

<details>
<summary> STEP 1. Install Python ( is need only once) </summary>
<br>
 
1. Go to https://www.python.org/downloads/
2. Click the yellow "Download Python" button and run the file you downloaded.
3. If the installer shows a box "Add python.exe to PATH", tick it.
   This is important: without it, the commands below are not found.
4. Click "Install Now" and wait until it says the installation was successful.
   If a window asks whether to continue setting up Python, answer Yes.
</details>

<details>
<summary> STEP 2. Install the packages SPIRO Analyzer needs (is needed only once) ( is need only once) </summary>
 <br>
 
1. Open the "SPIRO Analyzer Open CV" folder in File Explorer
   (the folder that contains this text file).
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

       python spiro_gui_v2.py

3. The SPIRO Analyzer window opens after a few seconds.
   Keep the black window open while you work: closing it closes the program.
</details>

<details>
<summary> Troubleshooting </summary>
 <br>
 
- "python is not recognized as an internal or external command",
or the Microsoft Store opens when you type python<br>
    Windows cannot find Python. Try the same commands with  py  instead of
    python  (for example  py spiro_gui_v2.py ). If that does not work
    either, run the Python installer again, choose "Modify" or reinstall,
    tick "Add python.exe to PATH", then close the black window and open a
    new one.

- "No module named ..." (for example "No module named cv2")<br>
    The packages are missing. Do step 2 again.

- "can't open file ... spiro_gui_v2.py"<br>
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
<summary> STEP 1. Install Python ( is need only once) </summary>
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
<summary> STEP 2. Install the packages SPIRO Analyzer needs (is needed only once) ( is need only once) </summary>
 <br>
 
1. Open Terminal: Finder > Applications > Utilities > Terminal.
2. In Terminal, type  cd  followed by a space (do not press Return yet).
3. Drag the "SPIRO Analyzer Open CV" folder from Finder into the Terminal
   window. Its path appears after "cd ". Now press Return.
   Terminal now points at this folder.
4. Copy this line, paste it into Terminal (Command-V) and press Return:

       python3 -m pip install -r requirements.txt

5. Wait until it finishes. It downloads several packages and can take a few
   minutes. It is done when the prompt (ending in % or $) appears again
   after a line starting with "Successfully installed".
</details>

<details>
<summary> STEP 3. Start SPIRO Analyzer (every time) </summary>
<br>
 
1. Open Terminal and point it at the folder, as in step 2, points 1-3.
2. Type this line and press Return:

       python3 spiro_gui_v2.py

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
- "command line developer tools"<br>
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

- "can't open file ... spiro_gui_v2.py"<br>
    Terminal is not pointing at the SPIRO Analyzer folder. Repeat step 2,
    points 2-3.

- The program stops with an error<br>
    Copy the text from Terminal and send it to the person who gave you
    SPIRO Analyzer.
</details>
