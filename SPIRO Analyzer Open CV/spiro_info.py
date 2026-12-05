"""User-facing guide to the measurements available in SPIRO Analyzer."""


GROWTH_TIME = (
    'Time reference',
    'Choose the detected germination event for each seedling or a frame to use as time zero. '
    'Use a selected frame for time-lapses that start with seedlings. Roots and shoots share the reference. '
    'A plate override changes it for that plate in both tabs. Changing the reference shifts the time axis '
    'and keeps each frame’s measurement.',
)

GROWTH_LIVE = (
    'Live chart',
    'Plays the plate beside a growth chart of one measurement; the frame slider moves both. All groups shows '
    'group means on the plate. One group shows each seedling, with its marker on the plate in the colour of its '
    'line. The time axis counts hours since the selected frame, so one cursor marks the frame for every '
    'seedling. Image, X axis and Style choose the framing, the time range and whether curves draw over time. '
    'Export GIF / MP4 saves what the view shows.',
)

GROWTH_SAVED = (
    'Saved files',
    'Each save holds a folder for the chosen time reference, Since selected frame or Since germination. '
    'If plates use different references, every plate is saved under each of them. Each folder '
    'has the per-seedling measurements, curve and bar chart statistics as CSV files, and PNG charts for every '
    'measurement: all groups, each group’s individual seedlings across plates, and bars at 24-hour intervals. '
    'Group names are the names given to the test groups. Session parameters holds the session, the settings '
    'and the optional masks.',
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
         'Ohlsson et al. (2024), SPIRO – the automated Petri plate imaging platform designed by biologists, '
         'for biologists. The Plant Journal 118, 584–600. https://doi.org/10.1111/tpj.16587'),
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
        ('Live chart',
         'Plays the plate beside the germination curve; the frame slider moves both. Seeds are ringed in red '
         'until they germinate and in green from the germination frame on. Group, Image, X axis and Style choose '
         'the seeds, the framing, the time range and whether curves draw over time. Export GIF / MP4 saves what '
         'the view shows.'),
        ('Final germination',
         'Final germination is the percentage of analyzed seeds that germinated by the end of the time-lapse: '
         'germinated seeds divided by seeds analyzed. It measures how many seeds germinate. The T50 file lists it '
         'for each group with the number of seeds analyzed, germinated and ungerminated. Seeds count as analyzed '
         'when they were tracked and have at least one usable frame.'),
        ('T50 and group comparisons',
         'T50 follows Coolbear et al. (1984): the time until half of the seeds that germinate have germinated. '
         'It measures germination speed apart from how many seeds germinate, so read it together with final '
         'germination. It is taken from the germination curve, where the final level of the curve '
         'stands for the seeds that germinate. If seeds are still germinating when the time-lapse ends, T50 is '
         'underestimated. Groups are compared by resampling their seeds 2,000 times. This gives a 95% confidence '
         'interval for each T50 and a p-value for each pair of groups, adjusted for multiple comparisons (Holm). '
         'Groups sharing a letter have no statistically detected difference. Seeds are treated as independent, so '
         'differences between plates can make p-values too small. The time to 50% of all seeds is listed too, '
         'for studies that use that definition.'),
        ('Further reading',
         'T50: Coolbear, Francis & Grierson (1984), Journal of Experimental Botany 35, 1609–1617. '
         'https://doi.org/10.1093/jxb/35.11.1609\n'
         'Germination curves with censored seeds (Kaplan–Meier): McNair, Sunkara & Frobish (2012), Seed Science '
         'Research 22, 77–95. https://doi.org/10.1017/S0960258511000547\n'
         'Overview of germination measures: Ranal & Santana (2006), Revista Brasileira de Botânica 29(1). '
         'https://doi.org/10.1590/S0100-84042006000100002'),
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
        ('Root crossings',
         'With time-lapse constraints enabled, SPIRO can estimate a missing root length after a detected overlap. '
         'It uses recent growth rates from three reliable observations of each previously tracked root, for up to '
         'two typical frame intervals or four hours, whichever is shorter. The measurements CSV lists estimates '
         'separately, and individual seedling plots show them with a dashed line. Visible laterals and previously '
         'tracked laterals that are hidden at the crossing are reported separately. Group statistics use measured values.'),
        GROWTH_TIME,
        GROWTH_BARS,
        ('Review and save results',
         'Use Measurements to inspect flagged values, jump to the source frame, or exclude a row or individual '
         'measurement. Tracking saves results for the plates processed so far. Use Save results after editing '
         'the time reference or exclusions to update the CSVs and charts.'),
        GROWTH_LIVE,
        GROWTH_SAVED,
    ),
    'Shoot system growth': (
        ('Track the whole shoot',
         'Select a plate, frame range and test groups. Use the shoot outline in the preview to review '
         'segmentation. SPIRO counts the pixels in the shoot mask and converts them to projected area in µm². '
         'A change in leaf angle or overlap can change the visible area. Night area estimates can use recent '
         'daylight outlines as a guide.'),
        ('How colour is quantified',
         'Green/red ratio is the mean green intensity divided by the mean red intensity inside the whole shoot '
         'mask. Green/blue ratio divides the same mean green intensity by the mean blue intensity. Both are '
         'measured on daylight frames only. If a 24-hour endpoint falls at night, SPIRO uses the closest '
         'daylight frame and keeps the nominal endpoint label.'),
        ('How to read the colour ratios',
         'A higher ratio means a greener shoot, for example from more chlorophyll. A lower ratio has several '
         'possible causes, and the two ratios together hint at which one. Chlorosis (yellowing) raises red '
         'relative to green, so green/red falls while green/blue changes little. Anthocyanins absorb green '
         'light, so the shoot turns purple and both ratios fall. Senescence and browning usually lower both '
         'too. These are hints, not proof: pale shoots or background inside the mask can also shift the '
         'ratios. Lighting and camera settings change the values, so compare groups within an experiment '
         'rather than absolute values between SPIROs. Related indices in the literature include NGRDI, '
         '(G − R) / (G + R), which carries the same information as green/red, and the green chromatic '
         'coordinate, G / (R + G + B).'),
        ('Further reading',
         'NGRDI: Tucker (1979), Red and photographic infrared linear combinations for monitoring vegetation. '
         'Remote Sensing of Environment 8, 127–150. https://doi.org/10.1016/0034-4257(79)90013-0\n'
         'Colour indices from RGB images, including chromatic coordinates: Woebbecke et al. (1995), Color indices '
         'for weed identification under various soil, residue, and lighting conditions. Transactions of the '
         'ASAE 38, 259–269. https://doi.org/10.13031/2013.27838'),
        GROWTH_TIME,
        GROWTH_BARS,
        ('Review and save results',
         'Use Measurements to review tracking status, jump to a frame, or exclude a row. Results include '
         'per-seedling data, group summaries and the available charts.'),
        GROWTH_LIVE,
        GROWTH_SAVED,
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
         'plate are subsamples. Germination uses the same T50 as the germination tab (Coolbear et al. 1984: '
         'the time to half of the seeds that germinate), with its 95% confidence interval and the resampling '
         'comparison of groups; it always resamples seeds. The plate-average choice applies to the germination '
         'time bar chart. Each group can also be shown per experiment, to spot differences between SPIROs.'),
        ('Time axis',
         'For roots and shoots, choose the time reference the experiments were saved with. Saves hold only the '
         'reference chosen in the root or shoot tab, so the tab switches to the other one when no experiment '
         'has the current one. Experiments saved with a different reference are left out, with a warning.'),
        ('Save and repeat a comparison',
         'Save combined results exports data, statistics, charts as PNG and PDF, and a summary. Files and charts '
         'are named as in the germination, root and shoot tabs, with by experiment added to the per-group '
         'charts. The saved recipe records the input results and group selections so you can reopen the same '
         'comparison.'),
    ),
}
