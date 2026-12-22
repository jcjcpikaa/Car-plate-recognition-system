# GateLog

Reads Malaysian car plates from gate photos and keeps the visitor log, instead of a handwritten book.
BCM2013 group project. Domain: Car Plate Recognition (ALPR) for Premise Entrance.

## Start

Double-click **Start GateLog.cmd**, or:

```
py -3 -m pip install -r requirements.txt
py -3 main.py
```

It needs Python 3.10 or newer, NumPy and Pillow. OpenCV is needed only for **Use camera** and for drawing the code on the Phone page; everything else works without it. The first start after a change to the features or the starting characters takes up to 20 seconds, because every training character is measured again.

## The five pages

| Page | What it is for |
|---|---|
| Gate | Open a photo or folder, or use the camera, check the number, press Enter to log the car and lift the barrier. Under the photo you see the black-and-white plate and what every character could be, for example 0 60%, 6 40%. Also saves a copy with the plate hidden, for the report. |
| Steps | What each of the five modules did to the current photo, with the numbers behind it. **Summary** shows the decision, the photo against target and the time of every module. |
| Results | Tests a labelled folder: measured against target, barrier check, by condition, plates read wrong (or every photo), and accuracy with and without each feature group. |
| Patch | Grey levels of a 4x4 or 5x5 patch for the manual calculation. The program's own answer stays hidden until you ask for it. **Save patch** writes the files for the report. |
| Phone | Use a phone as the camera. Shows the code to scan and the last photo from the phone. |

## Using the camera

1. On the Gate page choose **Use camera** and wait for the live picture.
2. Hold your phone with the car photo in front of the camera, sideways, so the photo fills most of the picture. Turn the brightness down if the screen glares.
3. Keep it still. GateLog reads the live pictures: it draws the border of the plate and a box around every character, and shows the number, the black-and-white plate and the percentages. Orange means not sure yet, green means sure.
4. When three pictures in a row give the same sure number, GateLog takes that picture by itself, switches the camera off and reads the picture like any other photo. You can also press Space or **Capture** at any time.

A live picture is read faster than a photo: a smaller copy first, only one way of cutting, and no second try. So the number can still change a little when the captured picture is read in full.
`gatelog/live.py` does the live reading.

Each captured picture is saved in `captures/`. A photo of a phone screen is good for trying the program. For the report, test the original photos on the Results page, because the client's photos are the evidence.
`gatelog/camera.py` uses OpenCV only to get the picture. The five modules do all the processing.

## Using a phone as the camera

The phone opens a page of GateLog in its browser, so nothing is installed on it. The phone takes the pictures, and this laptop reads them with the same five modules as every other photo. The laptop must therefore be on, with GateLog open.

1. Connect the phone and the laptop to the same Wi-Fi. Campus Wi-Fi often does not let two devices talk to each other. Then turn on the phone's hotspot and connect the laptop to it.
2. On the **Phone** page choose **Start**. The first time, Windows asks whether Python may use the network: choose **Allow**.
3. Scan the code with the phone's camera and open the link.
4. The phone warns that the connection is not private. That is expected: a phone gives its camera only to an encrypted page, and GateLog made the certificate for it by itself. Android: **Advanced**, then **Proceed**. iPhone: **Show Details**, then **visit this website**.
5. Choose **Use camera** and allow the camera. Point the phone at the plate. The border, the characters, the number and the percentages appear live. After three equal sure readings the picture is captured by itself.
6. Correct the number if needed and choose **Log and lift barrier**. The visit is written in the same visitor log.

**Take photo** uses the phone's own camera program. It gives the sharpest picture, so use it for the photos of your client. **Choose a photo** reads a photo that is already on the phone.

Every phone photo is saved in `captures/` as `phone_date_time.jpg`, without the place and phone model that phones write into a photo. It is also shown on the other pages, so **Steps** explains it straight away. To measure these photos, copy them to `dataset/` and add them to `labels.csv`.

| Problem | What to do |
|---|---|
| The page does not open on the phone | Use the phone's hotspot (step 1). If you chose Cancel when Windows asked: Windows Security, Firewall & network protection, Allow an app through firewall, and tick Python. |
| "The laptop changed its network" | Choose **Stop**, then **Start**, and scan the new code. |
| Only **Take photo** is shown | The page was opened without https. Scan the code again. |

Only someone who has the code can open the page, and every **Start** makes a new code and a new certificate. Choose **Stop** when you are finished.
`gatelog/phone.py` talks to the phone, `gatelog/phone.html` is the page on the phone, and `gatelog/power.py` asks Windows not to slow GateLog down or go to sleep meanwhile.

## Visitor log and registered cars

- **Open log** on the Gate page shows every logged car. **Open in Excel** there opens `data/visitor_log.csv`. Close it in Excel before you log the next car, because Excel locks the file. Choose a visit and press **Delete** to remove a test or a mistake.
- **Registered cars** lists the cars added with **Register this car**. Choose one and press **Delete** to remove it. Its past visits stay in the log.

- **Register this car** asks for the holder and then the unit or block. The unit can be left empty.
- **Log sure cars automatically** logs a car without a click when the number fits the standard format and the certainty is at least 0.60. It is off when the program starts. Cars that are not sure still wait for the guard.

## Learning one plate

1. Open the photo on the Gate page and correct the number in the box.
2. Choose **Learn this plate** and confirm the number. Its characters are used from the next car on.
3. **Learned plates** lists every photo that was learned. Type part of a plate number or photo name in the search box to find one. Choose it and press **Delete** to take its characters out again, for example after a typing mistake.

The number must have as many characters as the program cut out. A photo marked `test` is refused, because learning from it would make the test unfair. After learning, the next start takes a few seconds longer.

The photos in `dataset_public/` marked `train` are already part of the program (`data/public_characters.npz`). Learning them again adds nothing new.

## Trying without a module

On **Steps**, **Summary**, untick Enhancement or Colour check and choose **Read again**. Only the Steps page shows this trial; the Gate page keeps the normal reading, so a trial never ends up in the log.

## Files from Save patch

`patch.txt` has the grey levels and the position, `patch_levels.png` the enlarged patch, and `patch_plate.png` the place of the patch with the rest of the plate hidden. The working is not in the files, because the brief wants it done by hand. The program's own T and binary matrix are added only after you chose **Compare with the program**.

## Modules

| Part of the brief | File | Methods (chapter) | Evidence on the Results page |
|---|---|---|---|
| a. Enhancement | `gatelog/enhancement.py` | Median filter, histogram equalization, Laplacian sharpening (3 to 5) | Run the test with Enhancement switched off |
| b. Colour | `gatelog/colour.py` | RGB to HSV (1, 6), saturation limit, plate colour check | Run the test with Colour check switched off |
| c. Segmentation | `gatelog/segmentation.py` | Local threshold (mean and standard deviation), region growing, turning the plate level and upright, basic global threshold (7), every sensible place to cut | Plates read wrong, opened on the Steps page |
| d. Features | `gatelog/features.py` | Area, perimeter, compactness, elongation, central moments, 4x4 grid, 4x4 orientation histograms (8) | Compare features |
| e. Recognition | `gatelog/recognition.py` | Neural network with one hidden layer, backpropagation (9), the best way to cut, plate format and series as post-processing (9) | Precision, recall, accuracy; percentages on Steps, Recognition |

`pipeline.py` runs them in order, `evaluation.py` does the measuring, `logbook.py` keeps the log, `gui/` is the window.
`training.py` prepares the training characters for the neural network. `live.py` reads the camera pictures. `phone.py` lets a phone be the camera.
`checks.py` (Summary view), `learning.py` (learned plates) and `patch.py` (patch files) are functions around the modules. They do not change how a plate is read.
Each module can be read on its own, so one member can own and explain it.

## How a character is recognised

A neural network (Chapter 9) with three layers:

| Layer | Neurons | What it holds |
|---|---|---|
| Input | 157 | The features of one character: area, moments, 4x4 grid, edge directions (Chapter 8) |
| Hidden | 128 | Combinations of features that the network found by itself |
| Output | 36 | One for each class: 0-9, A-Z without I and O, a wrong cut, a piece of the car |

```
Learning, about 1 second every time the program starts:
1. Give every connection a small random weight.
2. Repeat 15 times, with all training characters in small groups:
       change the features a little at random, so the network does not learn them by heart
       output = network(features)
       error  = output - right answer
       change every weight a little so that the error gets smaller      (backpropagation)

Reading one character:
1. Measure its 157 features.
2. Every hidden neuron: sum of weight x feature; a negative sum becomes 0      (activation function)
3. Every output neuron: sum of weight x hidden neuron
4. Percentage of a class = e^output / sum of e^output of all digits and letters
```

The two extra classes hold wrong cuts and pieces of the car, so the program also knows when a piece is not a character. A row is then cut in every sensible way, and the way whose pieces read best is kept.

The plate format decides what a shape can be. Normal plates have 1 to 3 letters and never use I and O. Special series such as UITM, IIUM and LIMO have four letters and do use them: there the shape 1 is read as I, and the shape 0 as O. A fourth letter costs a few points, so it is used only when it is clearly there.
**Certainty** is high when every character is clear and no other reading comes close. Below 0.60 the guard checks the number.

### Why a neural network

Four methods were compared on 98 photos that are neither training nor test photos, always with the same features and cuts:

| Method | Plates read exactly right |
|---|---|
| k-NN, k = 9 (Chapter 9) | 68 of 98 |
| **Neural network, 1 hidden layer (Chapter 9)** | **73 to 75 of 98**, depending on the random start |
| PCA (Chapter 8) and then the neural network | 72 to 75 of 98 |
| PCA and then a Bayes classifier (not in the lecture notes) | 74 of 98 |

The neural network without PCA is used: it is as good as the others, it has one step less, and it is in the lecture notes.

## Using your client's photos

1. Put the photos in `dataset/`.
2. Fill in `dataset/labels.csv`, one row per photo:

   | Column | Write |
   |---|---|
   | file | photo name, for example `gate_001.jpg` |
   | plate | the true number, for example `WMT 313`; leave empty if there is no plate |
   | condition | for example day, night, rain, glare, angle |
   | difficulty | `easy` or `hard` (the rubric asks for at least 10 hard photos) |
   | use | `test` to measure, `train` to learn from |

   Without `labels.csv` the photo names are used instead: `WXY1234_night.jpg` is plate WXY 1234 at night, and `WXY1234_night_train.jpg` is a training photo. Normal and day count as easy, every other condition as hard.

3. Put the success criteria from your Client Needs Brief in `data/targets.json` and change `status` to `approved`.
   Fill in `client` there too: the organisation and the gate are then shown under the program's name.
   Until then the program shows example targets. `measure` can be plate accuracy, plate precision, plate recall, character precision, character recall, average time or slowest time.
4. On the Results page choose **Run test**. If characters are confused, mark some photos `train`, choose **Learn from training photos**, and test again.

Never test on photos you trained on: `train` photos are left out of the results automatically.

## Barrier check

**Run test** also asks: would the right cars be let in as registered cars? It uses the list of registered cars.

| | Read as a registered number | Not read as one |
|---|---|---|
| Car is registered | TP: recognised | FN: the guard has to help |
| Car is a visitor | FP: the dangerous mistake | TN |

Precision = TP / (TP + FP), recall = TP / (TP + FN), F1 = 2 TP / (2 TP + FP + FN). Register some of the cars in the test photos first, otherwise there is nothing to recognise. **Save results** writes all of this to the CSV file.

## Public photos

`dataset_public/` holds 235 real front-view photos of cars in Malaysia with their plate numbers, from an open dataset (credit in `dataset_public/SOURCE.md`). GateLog opens this folder until `dataset/` has photos. Use it to test and improve the program. It does not replace the client's photos.

Results on the 177 test photos, 23 December 2026:

| Measure | First version | Nearest neighbour, better segmentation | Neural network, every way to cut, four letters allowed (now) |
|---|---|---|---|
| Plates read exactly right | 58.2 % (103) | 80.8 % (143) | 87.6 % (155) |
| Easy photos (131) | 64 % | 87 % | 92 % |
| Hard photos (46) | 41 % | 63 % | 74 % |
| Plate found, at least half of the number right | | 88.1 % | 94.4 % |
| Characters read right (character recall) | | 87.2 % | 93.6 % |
| False plates (less than half of the number is right) | 24 | 7 | 3 |

159 of the 177 photos were read with certainty 0.60 or more, and 149 of those 159 were right. So "sure" is not a promise: the guard should still look at the number.

The changes were tuned on the 58 training photos and 98 other photos, never on the test photos. The test photos were only used to measure finished versions. Keep it that way: if you change the program because of a test photo, that photo is no longer a fair test. One programming mistake (a poor character was read as the first class of the list) was noticed on test photo MBX 5244; its repair holds for every plate and nothing was tuned to that photo.

The program also learned 379 characters, 664 wrong cuts and 672 pieces of cars from the training photos (`data/public_characters.npz`). `tools/learn_public.py` makes that file again.

## Simulated scenes

`dataset_simulated/` holds drawings made by `tools/make_test_scenes.py`. They are only for trying the program before you have photos. Results on them are not evidence for the report.

## Limits

- Reads white-on-black plates and black-on-white taxi plates. Coloured plates are not supported.
- Standard numbers only: 1 to 4 letters, 1 to 4 digits, sometimes one more letter. Longer words such as PERODUA are shown with a request to check them, and I and O are not read in them.
- The public photos have no plate that starts with four letters. This part was tested on 108 practice photos in which one character was repeated or moved to make a fourth letter: 103 were read exactly right (23 before this change on 23 December 2026). Test it with real four-letter plates too before you write a number about it in the report.
- Two-character plates such as X 2 are not read.
- Most plates that are still missed are blurred, very small, faded, on two lines, or special plates.
- A row that does not look enough like a plate is reported as no plate, so the guard types the number.
- The characters must be at least about 15 pixels tall after the photo is reduced to 1280 pixels wide.

## Privacy

`data/visitor_log.csv` and `data/registered.csv` hold real plate numbers once you use the program at a gate, and `captures/` holds everything the camera and the phone saw, which can include faces. Do not submit or share them without the client's permission.

## Checks

```
py -3 -m unittest discover -s tests
```

`tools/build_characters.py` rebuilds the starting training characters from Windows fonts. Run `tools/learn_public.py` after it.
