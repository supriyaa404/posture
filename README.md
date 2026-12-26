# POSTURE

A privacy-first webcam exercise coach. MediaPipe Pose runs **inside the browser**, so video never leaves the device. The app measures joint angles, counts repetitions with a state machine, and **refuses to judge when the camera view is wrong** (body not in frame, user not sideways enough). A FastAPI backend will later store numbers only.

POSTURE is a self-guided aid. It does not diagnose and gives no medical advice.

## Status

| Area | State |
|---|---|
| Webcam feed + MediaPipe skeleton overlay | Done (Day 2) |
| Knee angle, smoothing, rep counter, unit tests | Done (Day 3-4) |
| Framing check, viewing-angle (yaw) check, counting only in a valid view | Done (Day 5) |
| Voice cues, calibration flow, recorder/replay, more exercises, data session | **Days 6-10 (Supriya), see section 8** |
| Backend | Only `GET /health` so far |

## Repo layout

| Path | What it is |
|---|---|
| `web/` | React + Vite + TypeScript app. This is the part you run and extend |
| `web/src/lib/` | Logic with no React: `geometry`, `smoothing`, `exercises`, `measure`, `repCounter`, `orientation`, `framing`, `pipeline` (per-frame processing), `setup` (guided steps), `cues`, `announcer`, `speech`, `pose`, plus tests |
| `web/src/components/PoseCamera.tsx` | Camera, drawing and on-screen readout |
| `web/api/` | FastAPI backend (uv-managed) |
| `ml/` | Model and data work (create it when needed). `ml/data/` is git-ignored: **never commit recordings** |
| `docs/` | Notes and results |

## 1. Install once (Windows)

| Tool | Check it | Get it |
|---|---|---|
| Git (includes Git Bash) | `git --version` | git-scm.com |
| Node.js 24 LTS (v22 or newer works) | `node --version` | nodejs.org |
| VS Code | | code.visualstudio.com |
| Chrome or Edge | | |
| uv (backend only, optional for now) | `uv --version` | `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`, then reopen the terminal |

In VS Code:
- Install these extensions: ESLint, Prettier, Python, Pylance, Ruff, GitLens (optional).
- Press `Ctrl+Shift+P`, choose **Terminal: Select Default Profile**, pick **Git Bash**.

Tell Git who you are (once):

```bash
git config --global user.name "Your Name"
git config --global user.email "your-github-email@example.com"
git config --global init.defaultBranch main
```

Messages like "LF will be replaced by CRLF" are normal on Windows. Ignore them.

## 2. Get the code

Pick a folder **outside OneDrive and Desktop** (for example `C:\dev` or `D:\dev`). Accept the GitHub sign-in window the first time.

```bash
mkdir -p /c/dev && cd /c/dev
git clone https://github.com/supriyaa404/posture.git
cd posture
code .
```

Then open the VS Code terminal with ``Ctrl+` ``. Your prompt should end in the branch name, for example `(main)`.

Run Git commands only inside this folder (the one that contains `web/`).

## 3. Run the web app

```bash
cd web
npm install
npm test
npm run dev
```

- `npm install` also copies MediaPipe's WASM files and downloads the pose model (about 6 MB) into `web/public/`. It needs internet once.
- `npm test` should show all tests passing.
- Open the address `npm run dev` prints (usually `http://localhost:5173`) in Chrome or Edge. The camera only works on `localhost`.
- Click **Start camera** and allow access. Stop the server with `Ctrl+C`. To run again later, `cd web` and `npm run dev`.

**What you should see:** your mirrored video with a green skeleton and red joint dots, an `FPS · detect ms` line under it, and a panel on the right showing:

```
Knee angle, State, Reps/Partial, Last depth, Yaw (world / ratio), View
```

- Facing the camera: `View: turn sideways`, a caption "Turn sideways to the camera.", and counting is paused.
- Standing side-on with legs in frame: `View: OK` and reps are counted.

## 4. Run the API (optional for now)

```bash
cd web/api
uv sync
uv run fastapi dev main.py
```

Open `http://127.0.0.1:8000/health`. You should see `{"status":"ok"}`. API docs are at `/docs`.

## 5. Troubleshooting

| Problem | Fix |
|---|---|
| `npm install` fails with a TypeScript version conflict (ERESOLVE) | `npm install -D typescript@~6.0.0`, then `npm install` |
| 404 for `/wasm/...` or the `.task` model | `cd web && npm run postinstall`, then check `ls public/wasm public/models` |
| Camera permission denied | Click the camera icon in the address bar, allow it, click Start again |
| "Camera is being used by another app" | Close Zoom, Teams and other tabs using the camera |
| Skeleton does not match your body | Hard refresh (`Ctrl+Shift+R`) |
| `uv: command not found` | Reopen the terminal or restart VS Code |
| Port 5173 is busy | `npm run dev -- --port 5174` |
| Low FPS | Plug in power, close heavy apps, add front lighting (dim rooms lower the camera frame rate) |
| `npm audit` warnings | Ignore. Never run `npm audit fix --force` |

## 6. Git workflow

1. Start from the latest main: `git switch main && git pull`.
2. One branch per day: `git switch -c feat/day6-cues`.
3. Small commits with clear messages (`feat(web): ...`, `fix(web): ...`, `docs: ...`).
4. `git push -u origin <branch>` and open a pull request. Nilesh reviews and merges. Before pushing, run `npm test`.
5. Never commit `node_modules`, `.venv`, `.env`, `web/public/wasm`, `web/public/models` or anything in `ml/data/`.

## 7. How the app works

Every video frame goes through this path:

1. MediaPipe finds 33 body landmarks.
2. The code picks the leg the camera sees best.
3. It computes the joint angle (atan2 formula) in **pixel space**, not in raw normalised coordinates, because x and y are normalised by different lengths.
4. An exponential moving average smooths the angle.
5. A four-state machine counts reps: `NEUTRAL → MOVING → AT_PEAK → RETURNING`, with a hysteresis buffer so jitter is not counted twice. Reps that never reach the target depth count as **partial**.
6. Before counting, two checks must pass: **framing** (hips, knees and ankles visible and away from the frame edge) and **view** (the body yaw is inside the exercise's allowed window).

Coding rules we follow:
- Put logic in `web/src/lib/` as plain TypeScript, and add tests for it.
- Never call React state setters on every frame. Keep per-frame data in refs and update the screen directly.
- Cues use directional words ("go a little deeper"), never exact degrees. Webcam angles carry roughly 15 to 25 percent error on some exercises.

## 8. Your first run: what to perform and record (about 40 minutes)

Before you start, set up the room:
- Laptop at about hip height, lens level, on a stable surface.
- Stand 2 to 2.5 m away so hips, knees and ankles are in frame. Use front lighting.
- Floor tape: draw a line from your standing spot toward the camera (this is 0°, facing the camera). Mark two more lines out from the spot at 45° and 90° to that line.

Create `docs/supriya-first-run.md` and fill in:

| Item | What to do | What to write down |
|---|---|---|
| Device | Note laptop model, CPU, RAM, browser | Text |
| Speed | Click Start and wait 10 seconds | FPS and detect ms. Check the browser console (F12) for "GPU delegate unavailable" and write GPU or CPU |
| Side-view squats | Stand side-on. Do 10 full squats, then 5 shallow ones | Reps and Partial shown by the app versus what you actually did |
| Front view | Face the camera and squat | Does it say "turn sideways" and stop counting? |
| Thresholds | Stand still and read the knee angle. Squat to your lowest and read it again | Standing angle and bottom angle. Set `restAngle` about 10° below your standing value and `targetAngle` about 10° above your bottom value in `web/src/lib/exercises.ts`, then repeat the count test |
| Yaw table | Click **Calibrate (face camera)** while facing the camera, then stand on each tape line for 5 seconds | The `Yaw` line (world and ratio) at 0°, 45°, 90°, and which one is steadier |
| Problems | Step half out of frame, hide one leg, dim the lights | What the app did, any flicker or wrong messages |

Commit the notes file and any threshold changes.

## 9. Days 6-10 (Supriya)

Work on one branch per day and open a pull request each day. Do not skip the tests. Keep every change small.

### Day 6: voice and caption cues

**Goal:** spoken and on-screen feedback that is helpful, not annoying.

**How:**
- Use the browser's built-in speech (the Web Speech API, `speechSynthesis`). It needs no install. Speech only works after a user click, and we already have the Start button.
- Write a small "cue manager" in `web/src/lib/` as pure logic, with tests. It decides whether a cue may be spoken, given the time since the last cue, the current state and the cue priority.
- Rules: at most one corrective cue per rep; at least 3 seconds between cues; no cues while tracking is lost or the view is invalid; a short positive cue ("good depth") on the first good rep and then every third good rep.
- Words only, never degrees: "go a little deeper", "ease off slightly".
- Captions must always show, even if the voice is missing. Add a mute toggle, and cancel any speech when the camera stops.
- Voices differ by device. Prefer an English voice when one exists, and note which one worked.

**Done when:** the cooldown has tests, and in a 20-rep session you never hear more than one correction per rep or overlapping speech.

**Output:** a note in `docs/` listing your browser and the voice that worked.

### Day 7: guided setup and calibration flow

**Goal:** replace the manual Calibrate button with a guided step-by-step flow before the live view.

**Steps (a small state machine in `web/src/lib/`, with tests, and the React component only shows the current step):**
1. Camera placement tips (height, distance, light, clothing, clear floor).
2. Framing check: all joints needed for the exercise are visible and away from the frame edge.
3. Neutral pose: face the camera and hold still for 2 seconds. Save the reference body-width ratio and torso length.
4. Orientation coaching: until the yaw is inside the exercise's allowed window for 1 second. The yaw we have gives size only, not left or right, so say "turn more sideways" or "turn back toward the camera".
5. Pain check: ask for 0-10 and keep it in memory for now.
6. Three-second countdown, then the live view.

Reuse the existing `framing` and `orientation` helpers. Keep a **setup signature** (median yaw and torso length) in memory. Later we compare it between sessions.

**Done when:** you cannot reach the live view without passing every step, each failure shows a clear message, and the step transitions have tests.

**Output:** a screenshot of each step, and a note of anything that confused a test user.

### Day 8: landmark recorder and replay (this makes the AI data)

**Goal:** record the body landmarks (numbers only, no video) for labelled sets, and replay a saved file through the same pipeline with no camera.

**How:**
- Add a **Record** panel: participant ID, exercise, label (correct or incorrect), error note, true yaw, camera height and distance. Add a consent line ("only body-point numbers are saved, no video").
- Record into memory arrays, not React state. Limit a set to about 60 seconds. Download the result as a file using the format in section 10.
- Add a **Replay** mode that loads a file and feeds its frames, with their timestamps, through the same measurement and counting code the live view uses. Do not write a second copy of the logic.
- Add one test that replays a small recorded sample and checks the rep count.

**Done when:** you record a 5-rep set, download it, reload the page, replay it, and get the same rep count as the live run.

**Output:** one sample file, and a note on its size.

### Day 9: exercises 2 and 3 through configuration

**Goal:** an exercise picker, using the same engine with new definitions in `web/src/lib/exercises.ts`. Do not copy the counter code.

| Exercise | Angle (proximal, vertex, distal) | Landmark indices | Allowed yaw (initial) |
|---|---|---|---|
| Squat (already done) | hip, knee, ankle | 23/24, 25/26, 27/28 | 50-90° |
| Standing shoulder abduction | hip, shoulder, elbow | 23/24, 11/12, 13/14 | 0-20° (frontal) |
| Standing straight leg raise | shoulder, hip, knee | 11/12, 23/24, 25/26 | 60-90° (side) |

Notes:
- The counter expects the angle to **fall** from rest to target (squat, leg raise). During abduction the angle **rises** (about 20° at rest to about 90° or more at the top). The simplest fix is to feed the counter `180 minus the angle` for that exercise, so it falls the same way.
- Each exercise needs landmark visibility checks for its own joints, its own rest and target values, and its own tests using made-up angle sequences (copy the style of the squat tests).
- Tune the numbers using recordings from Day 8.

**Done when:** each exercise counts 10 reps with 9 or more correct in its proper view, and the view gate works for each.

**Output:** a table of the final thresholds per exercise (`docs/thresholds.md`).

### Day 10: data session and results sheet

**Goal:** collect the real recordings the AI work needs, plus the numbers that show the app counts well.

**Rig:** one camera position for the whole session (hip-to-chest height, level, a distance where hips to ankles stay in frame at every angle, probably 2.5-3 m). Write the height and distance down. Tape lines at 0°, 30°, 45°, 60°, 90°. Even front lighting.

**Participants:** at least 3 healthy adults who sign a consent sheet. They may stop at any time. Stop if there is any pain. Use IDs `P01`, `P02`, `P03` only.

**Protocol per participant:** for each exercise and each angle, record one set of 5 correct reps, then one set of 5 deliberately incorrect reps:
- Squat: shallow depth, knees collapsing inward, excessive forward lean.
- Shoulder abduction: shrugging, leaning the trunk, stopping short.
- Leg raise: bent knee, leaning back, stopping short.

**Amount:**
- **Required:** squat, 3 participants × 5 angles × 10 reps = 150 reps.
- **Stretch:** all three exercises (450 reps).

Have another person count the reps by hand for every set, and enter that count as `manual_rep_count`.

**Done when:** all files are saved under `ml/data/`, the results sheet is written, and the hand-over package in section 10 is complete.

## 10. What to hand over for the AI work

**Why this matters:** Nilesh trains the model on the public UI-PRMD dataset and checks it on **your** recordings. Yours are real MediaPipe output at known angles, so they show how the model behaves on the sensor we actually use. Accurate labels and metadata matter more than the number of files.

### Recording file format (Day 8)

One file per set, named `P01_squat_correct_yaw45_set1.json`.

| Part | Contents |
|---|---|
| Header | participant, exercise, label (`correct` or `incorrect`), error note (blank when correct), true yaw in degrees, camera height (m), camera distance (m), device, browser, delegate (GPU or CPU), date, app version (the Git commit), manual rep count, consent confirmed (true) |
| Frames | for each frame: time in ms, the 33 landmarks (x, y, z, visibility), the 33 world landmarks (x, y, z), and the video width and height |
| Events | the rep events the app detected: type (rep or partial), time in ms, peak angle |

Rules:
- Store raw landmarks only. Do **not** store angles. We recompute angles offline so training features can match.
- Round numbers to 4 decimals to keep files small (a 30-second set is roughly 2 MB).
- No video, no names, no faces.

### Hand-over package

| File | Contents |
|---|---|
| `ml/data/*.json` (zipped and shared by Drive, **not** Git) | All recordings, plus `participants.csv` (ID, consent signed yes or no, dominant side, notes) |
| `docs/supriya-first-run.md` | Device, FPS, detect ms, delegate, thresholds, front versus side behaviour |
| `docs/thresholds.md` | Final rest, target and yaw window for each exercise |
| `docs/yaw-experiment.md` | The yaw table (true angle versus world versus ratio), which method is steadier, and a comparison on the recorded files |
| `docs/count-accuracy.md` | For each set: manual count, app reps, app partials |
| `docs/issues.md` | Bugs, odd behaviour, anything a user found confusing |

## 11. Ground rules

- **Privacy:** no video is ever saved or uploaded. Data files hold numbers only. Keep them off GitHub.
- **Consent:** nobody is recorded without a signed sheet. No patients, healthy adults only.
- **Claims:** the app is a self-guided aid. Do not write "diagnosis", "treatment" or "accurate to X degrees" anywhere in the app or docs.
- **Honesty:** record failures and odd results in `docs/issues.md`. A clear failure is useful. A hidden one is not.
- **Quality:** every new logic module has tests. `npm test` must pass before you open a pull request.
