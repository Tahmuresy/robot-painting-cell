# Robot painting cell

A UR20 arm that paints with a soft brush, looks at its own strokes, and corrects the next ones.

![The finished painting, four inks on one sheet](images/painting.jpg)

A soft brush bends, so the paint never lands exactly where the robot thinks it does. Normal camera calibration can't see that, because the error is in the brush and not in the arm. So after every block of strokes, the camera measures the paint on the sheet and the robot shifts the next block to match.

**Hardware:** a UR20, a 3D-printed holder with a soft brush, an Orbbec Femto Mega color and depth camera, and an NVIDIA Jetson AGX Orin. The brush, the camera and the Jetson all ride on the arm.

<img src="images/robot.jpg" width="49%" alt="Adjusting the brush holder on the UR20"> <img src="images/tablet_app.jpg" width="49%" alt="The tablet app: a live 3D view of the robot and the sheet">

## Results

The big test was Van Gogh's *The Starry Night* on a 1,524 x 1,829 mm sheet, in November 2026.

| | |
|---|---|
| Strokes painted | 6,206 in 21.3 hours |
| Error (strokes the camera could see) | 1.27 to 1.63 mm, depending on the ink and sheet position |
| Same strokes with and without the correction | 1.45x lower error with it, better in 58 of 65 blocks |
| Standard hand-eye calibration, checked against the paint | 7.8 mm off |
| Finding the sheet again after a person moves it | 0.16 to 0.81 mm |

Before that, I painted 1,224 short strokes. I used 921 of them to train and test a U-Net in PyTorch that finds new paint from a before and an after photo. It agreed with my image-processing code at 0.978 IoU on a later session it wasn't trained on. The labels come from that code, not from people, so the number shows how well the network copies it.

![Before, after, and the new paint the camera found](images/strokes.jpg)

## What didn't work

I wrote down 35 tests before running them. 24 passed and 11 failed. Some things I learned the hard way:

- Every ink change or refill moved the paint by 1 to 3 mm.
- A network couldn't predict the leftover scatter from the photos. It did no better than guessing zero.
- A Kalman filter was only a little better than a simple running average, so I kept the simple one.
- When new strokes land on old paint, the camera can't check them. I don't count those as passes.

## What's in this repo

| File | What it does |
|---|---|
| `order.py` | Orders the strokes so the brush doesn't drag through wet paint. Needs only NumPy and SciPy. |
| `ml/data.py`, `ml/train.py` | Data loading and training for the U-Net, and for the scatter test that failed |
| `replay_estimators.py` | Replays different correction methods on the recorded strokes |

The last three need the robot code and the dataset, which aren't public yet, so they're here to read and not to run. I'm happy to walk through the rest on a call.

## How I made it

This is part of my Ph.D. at the Hi-DARS Lab, Texas Tech University, advised by Dr. Sina Mostafavi. I built the cell, planned the tests, ran the robot and checked the results. I wrote the code with Claude Code.

More photos: [tahmuresghiyasi.com](https://tahmuresghiyasi.com) | Email: tghiyasi@ttu.edu

Copyright Tahmures Ghiyasi, 2026. Please ask before reusing the code or images.
