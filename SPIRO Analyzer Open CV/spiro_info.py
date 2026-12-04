"""User-facing guide to the measurements available in SPIRO Analyzer."""


GROWTH_TIME = (
    'Time reference',
    'Choose the detected germination event for each seedling or a frame to use as time zero. '
    'Use a selected frame for time-lapses that start with seedlings. Roots and shoots share the reference. '
    'A plate override changes it for that plate in both tabs. Changing the reference shifts the time axis '
    'and keeps each frame’s measurement.',
)

GROWTH_BARS = (
    'Growth curves and bar charts',
    'Plate chart shows individual seedlings. For length, area and colour, All groups shows group means '
    'with 95% confidence bands when at least three seedlings contribute. Bars show the group mean ± '
    'standard deviation at 24, 48, 72 hours and subsequent available intervals. '
    'Missing observations are left out. Tukey HSD compares groups within each time point. Groups sharing '
    'a letter have no statistically detected difference at that interval.',
)


INFO_TOPICS = {
    'About SPIRO Analyzer': (
        ('What SPIRO Analyzer does',
         'Analyze Petri plate time-lapses recorded with SPIRO, the Smart Plate Imaging Robot. '
         'The Analyzer measures germination timing, root length and branching, and projected shoot area and colour. '
         'Use Combined analysis to compare saved results from multiple experiments.'),
        ('From images to results',
         'Open and calibrate the experiment, draw test groups around plants on a plate, and run the assay you need. '
         'Review masks, traces and flagged measurements before using the exported charts and CSV files.'),
        ('Citation',
         'Ohlsson et al. (2024), The Plant Journal, 118, 584–600. DOI 10.1111/tpj.16587.'),
    ),
    'Experiment setup': (
        ('Open the time-lapse',
         'Open an experiment folder or load a saved session. SPIRO reads plate numbers, timestamps and day or night '
         'labels from SPIRO filenames. Experiment information shows the frame counts for each plate. Edit experiment '
         'start shifts the timestamps in the image filenames and file times by the same amount, preserving the '
         'intervals between images.'),
        ('Calibrate the scale',
         'Detect the scale bar or enter a calibration in pixels per centimetre (px/cm). Divide pixel lengths by '
         'this scale to get centimetres. Divide pixel areas by the scale squared to get square centimetres.'),
        ('Align frames and save edits',
         'Drift correction aligns each plate’s frames to a reference. Compare the original and corrected images '
         'side by side, then use the corrected data for analysis if the alignment looks right. Save the edits can '
         'save a session and export corrected TIFF stacks, with optional cropping and night greyscale.'),
    ),
    'Seed germination': (
        ('Detect and review seeds',
         'Select a plate, draw and name test groups, and trim the time-lapse if needed. Run Detect seeds and '
         'review their positions and masks in the plate preview. Use Segmentation settings to adjust sensitivity, '
         'exclude moisture halos and smooth seed outlines.'),
        ('How germination is detected',
         'SPIRO compares each seed outline to its early baseline. It looks for a protrusion beyond the original '
         'seed contour that stays in the same direction while the perimeter exceeds the chosen threshold. '
         'Once that pattern persists for the selected number of consecutive frames, SPIRO reports the first '
         'frame in that sequence as the germination time.'),
        ('How to read the results',
         'The germination table reports the confirmed frame and elapsed hours. The curves show the estimated '
         'percentage germinated over time. Seeds without a detected event contribute through their last usable '
         'frame. The seed measurements CSV includes contour area in cm² and perimeter in cm when calibrated.'),
    ),
    'Root system growth': (
        ('Track roots',
         'Select a plate and frame range and set the test groups. Tracking can use seed positions from the '
         'germination assay or find seedling anchors in the selected groups. Preview segmentation on the current '
         'frame to compare settings such as Local median and Rolling ball before running tracking.'),
        ('How roots are quantified',
         'SPIRO traces the main root from the seedling base and uses connections and previous frames to identify '
         'branches. It sums the distance along each centreline in centimetres and reports primary '
         'length, summed lateral length, summed adventitious length, and total length. The total uses the components '
         'you select. Lateral root count is the number of resolved lateral traces on each seedling. The All groups '
         'count curve sums usable seedling counts, while the bar chart shows mean count per seedling.'),
        GROWTH_TIME,
        GROWTH_BARS,
        ('Review and save results',
         'Use Measurements to inspect flagged values, jump to the source frame, or exclude a row or individual '
         'measurement. Tracking saves results for the plates processed so far. Use Save results after editing '
         'the time reference or exclusions to update the CSVs and charts.'),
    ),
    'Shoot system growth': (
        ('Track the whole shoot',
         'Select a plate, frame range and test groups. Use the shoot outline in the preview to review '
         'segmentation. SPIRO counts the pixels in the shoot mask and converts them to projected area in µm². '
         'A change in leaf angle or overlap can change the visible area. Night area estimates can use recent '
         'daylight outlines as a guide.'),
        ('How colour is quantified',
         'Chlorosis (Normalize to R) is mean green intensity divided by mean red intensity inside the whole '
         'shoot mask. Normalize to B divides the same mean green intensity by mean blue intensity. These '
         'are daylight greenness ratios. If a 24-hour endpoint falls at night, SPIRO uses the closest daylight '
         'frame for the ratio and keeps the nominal endpoint label.'),
        GROWTH_TIME,
        GROWTH_BARS,
        ('Review and save results',
         'Use Measurements to review tracking status, jump to a frame, or exclude a row. Results include '
         'per-seedling data, group summaries and the available charts.'),
    ),
    'Combined analysis': (
        ('Choose results and groups',
         'Select the assay and add experiments with saved results. Choose a results folder for each experiment '
         'and review which plates and groups to include. Giving groups the same combined name pools them for '
         'comparison. For growth, choose a common time reference and optionally limit the analysis to the '
         'shortest time-lapse.'),
        ('How groups are compared',
         'Growth comparisons use either individual seedlings or plate averages at each time point. Choose the '
         'unit that received the treatment. If the treatment was applied to whole plates, seedlings within each '
         'plate are subsamples. The combined germination summary reports T50 as the time when the estimated '
         'germination curve reaches 50%, when it reaches that level.'),
        ('Save and repeat a comparison',
         'Save combined results exports data, statistics, charts as PNG and PDF, and a summary. The saved '
         'recipe records the input results and group selections so you can reopen the same comparison.'),
    ),
}
