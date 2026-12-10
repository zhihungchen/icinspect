# ICInspect

**A low-cost desktop station for IC defect inspection with programmable lighting.**
A Raspberry Pi camera on a 3D-printed macro adapter, four low-angle LEDs switched on one at a time, and a capture panel that checks every shot. About $100 in parts.

<p align="center">
  <img src="media/relight.gif" width="432" alt="The same NE555P chip lit by each of four LEDs in turn, then all four: lead shadows swing around the chip">
</p>

**Project page:** [engineering-wiki.pages.dev/projects/icinspect](https://engineering-wiki.pages.dev/projects/icinspect/) · **Interactive relighting demo:** [demo/](demo/) (also live on the project page)

## The question

A camera looking straight down cannot see height, and one photo with every light on washes out the shadows that would give it away. With four LEDs switched on one at a time, do separate lights reveal defects that one all-on photo misses?

## Results

Final round: 95 NE555P chips (75 good, 20 with defects made by hand) × 4 orientations = 380 placements, 5-fold cross-validation grouped by physical chip. CNN classifier = frozen WideResNet-50 features + logistic regression.

| | All-on photo | Separate lights |
| --- | --- | --- |
| AUROC per placement, shadow set (paired gain +0.019 [+0.005, +0.036]) | 0.958 | **0.977** |
| AUROC per placement, top set (paired gain +0.025 [+0.008, +0.048]) | 0.960 | **0.985** |
| Defective chips caught at zero false alarms (of 20), shadow / top set | 13 / 12 | **19 / 17** |
| Subtle anomalies flagged (of 10), top set; one-sided sign test p ≈ 0.03 | 1 | **6** |

**Limits.** Small numbers, defects made by hand, one station. Separate lights see a body that is not flat, but cannot tell a tilt from a careless placement: a good reference chip, placed again, crossed the body-brightness threshold 3 times out of 11. A locating fixture comes before a bigger claim. Full results, intervals and the mistakes found along the way are on the [project page](https://engineering-wiki.pages.dev/projects/icinspect/results).

## The station

<p align="center"><img src="media/station.jpg" width="640" alt="The station during capture: a black box holds the camera on a rack stand above the chip stage and four lit LEDs; the Raspberry Pi and the LED driver breadboard sit beside it; the capture panel is on the monitor"></p>

| Part | Choice |
| --- | --- |
| Camera | Raspberry Pi camera (OV5647, 5 MP) with a clip-on macro lens on a 3D-printed adapter: ≈ 10 µm per pixel |
| Lighting | 4 white LEDs at a low angle, one per corner, fully on or off (DC, no PWM flicker) |
| LED driver | Arduino Nano switching 4 × S8550 PNP high-side switches fed by the Pi's 5 V |
| Enclosure | Black darkroom box; stray light < 0.25% of the all-on frame |
| Focus | Rack-and-pinion stand |

```mermaid
flowchart LR
  subgraph Control path
    A[Laptop<br/>browser panel over SSH] --> B[Raspberry Pi<br/>picamera2 + capture server]
    B -- "USB serial: L1010 → OK 1010" --> C[Arduino Nano]
    C --> D[4 × S8550]
    D --> E[LEDs L1–L4]
  end
  subgraph Image path
    F[Pi camera<br/>OV5647 + macro] --> G[Raspberry Pi<br/>raw DNG + JPG + JSON, checks]
    G -- rsync --> H[Desktop]
    H --> I[Analysis package<br/>chip crop, 2×2 binning, linear .npz]
    I --> J[Models on Colab<br/>PCA, CNN]
  end
```

Each placement takes 12 raw frames in about 27 s: dark, L1–L4 and all-on, once at a short exposure for lead shadows (shadow set) and once at a long exposure for the body surface (top set). Every set is checked before the next chip: chip position and focus, saturation near the chip, light leak, and **linearity** (the four single-LED frames must add up to the all-on frame, Σ(Li − D) / (A − D) ≈ 1). That last check is what makes relighting in software valid, and it found a 16% error from a thin shared 5 V wire.

## Repository layout

| Path | What it is |
| --- | --- |
| [`acquire/lab_server.py`](acquire/lab_server.py) | Capture server on the Pi: web control panel, per-LED shutter calibration, guided capture plan, per-set checks, chip detection, placement guide |
| [`acquire/leds.py`](acquire/leds.py) | Serial driver for the Nano (runs a light test on its own) |
| [`acquire/chip_detect.py`](acquire/chip_detect.py) | DIP chip detection with OpenCV: body → rotated rectangle → ROI with leads |
| [`acquire/capture.py`](acquire/capture.py) | Early single-placement capture script (6 frames + linearity check) |
| [`firmware/icinspect_leds/`](firmware/icinspect_leds/icinspect_leds.ino) | Arduino Nano firmware: `L1010` → `OK 1010` |
| [`tools/make_package.py`](tools/make_package.py) | Raw DNG + JSON → compact analysis package (chip crop, 2×2 binning, linear `.npz`, `labels.csv`) |
| [`tools/ici_load.py`](tools/ici_load.py) | Loader for the package, including `relight()` from single-LED frames |
| [`tools/*.sh`](tools/) | Sync captures from the Pi; free space on the Pi only after every file has arrived |
| [`notebooks/ICInspect_S06_v5.ipynb`](notebooks/ICInspect_S06_v5.ipynb) | Final-round analysis on Colab: inputs R / S / M / P, PCA, body brightness, CNN, chip-level bootstrap, subtle anomalies |
| [`plans/`](plans/) | Step list for the subtle-anomaly block and the record of what was actually done |
| [`demo/`](demo/) | Standalone relighting demo (open `index.html` through any static server, or GitHub Pages) |

## Running it

**On the Pi** (Raspberry Pi OS with `picamera2`, plus `pip install pyserial opencv-python numpy`):

```bash
python3 acquire/leds.py                                    # light test: L1 → L2 → L3 → L4 → all → off
python3 acquire/lab_server.py --session S06 --shutter 33333
```

From the desktop, open the panel through a tunnel: `ssh -L 8001:localhost:8000 pi@raspberrypi.local`, then `http://localhost:8001`. The API and the session workflow are documented at the top of `lab_server.py`.

**Firmware:** flash `firmware/icinspect_leds/icinspect_leds.ino` to an Arduino Nano (115200 baud; LEDs on D2–D5 through S8550 high-side switches).

**Analysis:** `python3 tools/make_package.py <captures/S06> <package_dir>`, upload the package to Google Drive, then run the notebook on a Colab T4 GPU. The raw data (about 33 GB of DNG) is not in this repository.

## Team

Course project for Machine Vision, Rutgers ECE, Fall 2026.

- **Chih-Hung (Andrew) Chen**: led the project; station design, LED driver and power debugging, capture software, calibration, dataset, evaluation and analysis
- **Li-Hua (Sandra) Peng**: contributed to the model architecture
- **Haoyang Guo**: contributed to the hardware materials design

## License

[MIT](LICENSE)
