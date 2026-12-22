# Source of these photos

- **Dataset:** sw w (2026), "Malaysian Car Plate Dataset", Mendeley Data, V2, doi: [10.17632/9795rjwxnd.2](https://data.mendeley.com/datasets/9795rjwxnd/2)
- **Licence:** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Credit the author in the report.
- **Downloaded:** 22 December 2026 (`9795rjwxnd-2.zip`, checksum matched)

## What was changed

- 235 of the 503 photos were kept: whole cars seen from the front, taken by the dataset's author (file names that start with a date).
- Left out: rear views, near-duplicates, plates too far away to read, pictures of plates only, and pictures that seem to come from websites (some carry watermarks), because the author's licence may not cover them.
- Photos were reduced to 1600 pixels wide. Location data was removed.

## labels.csv

- **plate:** read from the photos by Claude before GateLog was run on them. Check some of them yourself before you use the results.
- **condition:** covered car park, open air, night (after 19:15), two-line plate, special plate (names such as GOLD or PETRA), electric car plate.
- **difficulty:** hard = night, two-line, special or electric car plate, a damaged letter, or a plate under 100 pixels wide in GateLog's 1280-pixel picture. All others are easy.
- **use:** every fourth photo is for training, the rest for testing. A car is never in both.

## How GateLog uses them

- The 58 training photos were used to adjust the program, and 52 of them gave the 353 characters in `data/public_characters.npz`.
- The 177 test photos were only used to measure.

These are not photos from your client's gate. They cannot replace the 20 client photos the project asks for.
Plates are real, so use **Save masked copy for report** before you put a photo in the report.
