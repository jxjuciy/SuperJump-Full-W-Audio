# SuperJump

A 2D platform game controlled by your face and hand gestures, with keyboard
controls as a fallback. The player's head uses a live, face-shaped webcam
cutout. The included pixel-art background is loaded from `background.png`.

## Controls

### Webcam

- Tilt your head left or right to move.
- Open your mouth to jump; keeping it open longer makes the jump higher.
- Make a fist to trigger a **Big Punch**. The fist is edge-triggered: open
  your hand before the next punch. The detector confirms a fist over two
consecutive camera frames, then rearms after the hand opens or leaves view.

Face and hand landmarks are processed on a reduced 480×360 inference frame
while the 640×480 camera image is retained for the live face cutout. This
reduces tracking workload without changing the normalized landmark mapping.

Keep your head straight and your mouth closed during the short startup
calibration. Hold your hand clearly in view of the camera for fist tracking.

### Keyboard

- **Left/Right** or **A/D**: move
- **Space**, **W**, or **Up**: jump
- **F** or **J**: punch
- **C**: recalibrate face controls
- **P**: pause
- **F11** or **Alt+Enter**: toggle fullscreen
- **R**: restart (new random level)
- **Q**: scan a friend's challenge QR (press again to cancel)
- **Esc**: quit

The window can be resized by dragging its edges. The game keeps its original
aspect ratio and scales to fit; use **F11** or **Alt+Enter** to toggle fullscreen.
The on-screen Jump and Big Punch buttons also accept mouse input. Hold Jump
for extra height. Big Punch deals two damage, knocks enemies back, breaks
ordinary brick tiles, and can smash moving hazards. A short cooldown prevents
repeated punches from one held fist. The attack gauge shows recovery, and a
colored meter tracks the remaining time on an active power.

Question-mark blocks now have a higher chance to contain one of the five
existing power-ups. Collecting one triggers a brief transformation effect.
Seeded levels also include fair-telegraphed spike, spinner, moving-block and
falling-rock hazards. A gradual day/night cycle animates clouds, sun, moon and
stars without replacing the original background art.

## QR challenges

When a run ends (**GAME OVER** or **COURSE CLEAR**) the game shows a QR code with
your level seed and run score, and saves it as a PNG in the `challenges/` folder.
Send the PNG to a friend. They press **Q** and hold the QR up to their webcam
(or drag the PNG onto the game window). The game loads your exact level and shows
**BEAT 004200 by Player 1**; passing the score shows **NEW RECORD!**

Set `PLAYER_NAME` near the top of `hand_ar.py` to put your name on your QR.
If you lose a challenge level, restarting retries the same level.

## Run on Windows

1. Install Python 3.11 and ensure the Python Launcher (`py`) is available.
2. Double-click `run_windows.bat`. It creates a Python 3.11 virtual environment and
   installs the packages in `requirements.txt`.
3. Allow camera access if Windows asks.

The face and hand tracking models are included. The first setup uses the internet to install Python dependencies. To start the game manually from the project
folder:

```bat
py -3.11 -m venv .venv311
.venv311\Scripts\python.exe -m pip install -r requirements.txt
.venv311\Scripts\python.exe main.py
```

If your camera is not detected, check that other applications are not using
it. Keyboard controls work without a camera.

## Project files

- `main.py` starts the game.
- `hand_ar.py` contains the game, webcam tracking, and controls.
- `background.png` is the game background.
- `requirements.txt` lists the Python dependencies.
- `run_windows.bat` sets up and launches the game on Windows.
