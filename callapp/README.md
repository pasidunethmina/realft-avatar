# RealFT Call

A browser video call built on our model. Only **face motion** leaves each laptop. The faces you see are redrawn
from one photo by the model picked in the call's **Model** menu (default r23a, the final model since 29 Dec).

| | |
|---|---|
| sent once per person | one photo (enrolment) |
| sent per frame | **95 bytes**: 52 blendshapes (1 byte each) + head rotation (9 floats) + lip opening (2 bytes); about **19 kbps** at 25 fps |
| a normal video call | about 1,500 kbps |
| tracker | MediaPipe face landmarker, **in the browser** |
| renderer | r10 on the server GPU, 25 fps per person; faces go back as 384 px JPEG (~10 KB) |
| audio | microphone, 16 kHz PCM through the server |
| measured (self-test, 24 Dec) | 24.7 fps back for 25 sent; motion -> rendered frame back: 39 ms median, 59 ms p95 (on the server, without network) |

## Start

On the server:

```bash
"/home/pasindu/Lightweight model/callapp/run.sh"            # localhost only
"/home/pasindu/Lightweight model/callapp/run.sh" --public   # https for people on other networks (see below)
```

It picks the GPU with the most free memory and uses about 1.5 GB plus ~0.1 GB per person.

## Join

Browsers only give the camera to **https** pages or to **localhost**.

- **You, through VS Code:** PORTS panel -> Forward a Port -> `8790`, then open <http://localhost:8790>.
- **Anyone with SSH access:** `ssh -N -L 8790:127.0.0.1:8790 pasindu@<server>`, then open <http://localhost:8790>.
- **Anyone else:** start with `--public` and send them the printed `https://<server-ip>:8790/?k=...` link (it contains
  the access key). The certificate is self-signed, so the browser warns once: Advanced -> Proceed. Port 8790 must be
  reachable on the server.

Then:

1. Enter a name and a room. Everyone in the same room is in the same call.
2. Take the photo: face the camera straight on, in good light, relaxed, mouth closed. Building the 3D head takes about
   a minute the first time (other people's video pauses meanwhile). Rejoining under the same name and room can reuse it.
3. In the call: Mute, Stop video, Show my camera (your real camera, small), Mirror (on/off), Chat, Copy invite link, Leave.
   **Mirror my video** (29 Dec; also a tick box on the join screen, remembered per computer, on by default) flips only
   how you see yourself: the camera previews, your own face tile and its camera inset. It is display only: the motion
   sent and what everyone else sees are never mirrored. Before 29 Dec the camera previews were always mirrored and your
   own face tile never was.

Use headphones: audio is relayed raw, so speakers can echo.

## Model menu

In the call bar, **Model** switches the model that draws the faces, live:

| menu entry | what it is | splat |
|---|---|---|
| Ours r23a (final) | the final model (29 Dec): same 8.0 M refiner as r15, fine-tuned for mouth and full-size blinks. The sender lip fix runs live (29 Dec, below); the eye fix is on recorded video only | full GAGAvatar head |
| Ours r15 | our 8.0 M-parameter refiner, best until 28 Dec (RESULTS.md) | full GAGAvatar head |
| Ours r13 | our 3.1 M refiner, previous best | full |
| Ours r10 (light splat) | our 3.1 M refiner on the 50k-splat head | 50k |
| GAGAvatar (original, slow) | GAGAvatar's own refiner, for comparison | full |

- **Faces drawn on this computer:** the choice is yours alone, and the page remembers it. The status line shows the
  drawing time per face, so you can compare the models' speed on your own GPU.
- **Faces drawn by the server:** the server draws one version of each face, so the choice applies to the whole room,
  and everyone sees who switched it.
- Each model is prepared for each person the first time it is picked (well under a second), then kept.
- Checked 26 Dec with `localtest.py --model r15|r13|gagavatar`: server and laptop drawings of the same motion match at
  43 dB (mean difference 0.85/255) for every model.
- Checked 29 Dec for r23a (call server restarted with r23a as the default): server and laptop-side drawings match at
  0.80/255 mean difference, 43.7 dB (r15 in the same session: 0.79, 43.9 dB). localtest.py now pairs each server
  frame with the local frame nearest in sender time (within 5 ms), because the playout clock draws its own timestamps.
  r23a is the same network as r15 (identical config and tensor shapes), so its speed is r15's; the 28 ms per face seen
  in that check (r15: 14 ms, run after it) was measured while another user's jobs shared the GPU, not interleaved.

Laptop kit: `local_renderer.py` looks for `weights/r23a.pt`, `weights/r15.pt`, `weights/r13.pt` and `weights/r10.pt` next to it and leaves
any missing one out of the menu.

## Check without a browser

```bash
LD_LIBRARY_PATH=/mnt/pasindu_drive/semface_libs/gl /mnt/pasindu_drive/semface/.venv-train/bin/python -I \
    callapp/selftest.py my_video.mp4 --out /tmp/selftest.mp4
```

It enrols with the clip's first frame, sends its face motion exactly as the browser does, and saves what comes back
next to the real frames, with fps and latency.

## Limits

- The faces are drawn on the server, so the 19 kbps saving applies to what each laptop **sends**; what it receives is
  JPEG. Drawing on each laptop's own GPU (true end-to-end semantic call) is the next step.
- One GPU worker draws everyone in turn: about 3-4 people at 25 fps each.
- A new person's enrolment pauses everyone's video for up to a minute.
- Raw PCM audio, no echo cancellation of the relayed sound, no translation (that is SemFace's part).

## Files

`server.py` (websockets server + renderer), `index.html` (the whole page), `selftest.py`, `run.sh`.
The server runs in SemFace's Python environment (read-only) with `websockets` from `/home/pasindu/callapp_libs`.

## Drawing faces on your own laptop (end-to-end semantic call, 25 Dec 2026)

With `local_renderer.py` running on a computer with an NVIDIA GPU, that computer draws every face itself. The call
server sends each person's **avatar package once** (the tracking result of their enrolment photo, ~0.6 MB) and after
that **only their face motion: 95 bytes a frame, 19 kbps**. No video reaches that laptop. The server stops drawing a
face when nobody in the room needs it drawn on the server.

On the RTX 4050 laptop (inside the `kit_4050` folder, after `setup.ps1`):

    powershell -ExecutionPolicy Bypass -File .\run_local.ps1        # window 1: leave open (installs websockets once)
    ssh -N -L 8790:127.0.0.1:8790 uni2                              # window 2: tunnel to the call server
    # Chrome: http://localhost:8790 -> the join screen says "found on this computer: ..." -> keep it ticked -> Join

The page probes `ws://127.0.0.1:8791`; untick the box, or stop the renderer, and the server draws the faces as before.
Mixed rooms work: each viewer chooses for itself. One call page per local renderer.

Checked headless (`localtest.py`, a sender drawn by the server and a viewer drawn locally, same room, same motion):
locally drawn faces match the server's to 0.06/255 mean difference (PSNR 59 dB, GPU rounding); the viewer received
0 bytes of server-drawn video; motion sent -> face drawn locally 41 ms median, 61 ms p95 (server GPU, no network).
The kit's own copy was checked the same way with only kit files imported. Not yet run on Windows or in a browser.

### Re-test after the frame-rate fix (25 Dec 2026, user's RTX 4050 laptop, real browser)
Motion loop now on a fixed 40 ms schedule (old rule sent every 3rd 60 Hz refresh = 20 fps); local cap 30.
Self tile drawn on the laptop: 24 fps (was 17), send 18.6 kbps, receive 19.0 kbps, 25.1 ms per face
(was 29.3), round trip 134 ms (laptop -> university server -> laptop). One person, one run.

### Frame rate and frozen face fixes (27 Dec 2026)

- **Frozen face:** during the call the tracker read the join screen's camera preview, which is hidden (`display:none`)
  once the call starts, so Chrome stopped updating it and the same pose was sent at 30 packets/s. The tracker now has
  its own always-rendered (near-invisible) `<video id="trk">`. The status line ends with what the tracker sees
  (`tracker: mouth 0.12, turn 5°`, or `FROZEN camera picture` / `no face in view`). After the fix the user's call
  showed the tracker line reading a face (mouth 0.00 at that moment); the face moving is not yet confirmed by the user.
- **22 fps with laptop drawing:** the renderer allowed at most 30 frames per person per second, equal to the send rate,
  so any packet the network delivered late or bunched was skipped. Now: cap 60 (`--fps`), JPEG on the GPU (nvJPEG via
  torchvision, 0.35 ms vs 2.9 ms in OpenCV on the Quadro; OpenCV fallback), and a finished frame is queued, not dropped,
  while the previous one is being sent. Headless check on the server, 30 packets/s with 0-30 ms random delay
  (`localtest.py` variant, 300 frames, Quadro RTX 5000 shared with the call server): old renderer drew 28.4/s,
  motion-to-face 37 ms median (56 ms p95); new one drew 29.9/s (every packet), 21 ms median (33 ms p95). Server vs
  laptop drawing still match (42.9 dB; the GPU JPEG encoder differs slightly from OpenCV's).
- Stage times on the Quadro, r15: motion conversion 0.6 ms, drawing 10.2 ms, GPU JPEG 0.35 ms (GAGAvatar: drawing 26.4 ms).

### Steady frame rate: playout buffer (27 Dec 2026)

The user reported an unsteady frame rate after the 30 fps fix. Cause: motion packets cross the network unevenly
(late, bunched, occasional stalls) and each face was drawn the moment its packet landed. Now:

- **Laptop renderer:** a jitter buffer per person (`Playout`). Packets are kept on the sender's clock and played out on
  a steady 30 fps clock (`--fps`) a little behind real time, interpolating between the two packets around each
  instant (blendshapes linearly, head rotation by a normalised matrix blend). The delay is the smallest transit of the
  last 4 s plus the 95th percentile of the extra delay (+8 ms), clamped to 15-150 ms, and moves at most 2 ms per frame.
  The clock runs in its own thread on `time.perf_counter`/`time.sleep`, because asyncio's clock on Windows with
  Python 3.11 has a 15.6 ms resolution. A face stops being redrawn 0.5 s after its last packet.
- **Page:** one motion packet per new camera frame (`requestVideoFrameCallback`), stamped with the frame's capture
  time; falls back to the screen-refresh loop. The status line shows the buffer delay.
- **Headless check** (server, Quadro shared with the call server; 30 packets/s, each delayed 0-30 ms at random, plus
  a 120 ms stall every 2 s; 300 packets): old renderer 28.9 frames/s, interval between frames on the page std 18.6 ms,
  p95 54.5, max 155, 22 gaps over 50 ms; new renderer 30.1 frames/s, std 4.3 ms (3.1 on a repeat), p95 39.5, max 47,
  no gap over 50 ms. Cost: the buffer settled at 64-71 ms on this deliberately harsh stream; on a calmer network it
  shrinks toward its 15 ms floor. Motion still correct (synthetic head turn and mouth opening come through).

### Readable lips: live lip fix and head-crop enrolment (29 Dec 2026)

The user reported that every movement looked right except the mouth: speech could not be read from the lips.
Two changes, both measured headless with `localtest.py` (r23a, 300 frames per clip, lip opening = MediaPipe inner-lip
gap / mouth width on the server-drawn face against the real frames; corr and amplitude, 1.00 = opens as much as the
real mouth):

- **The sender lip fix now runs live** (`lipfix_live.py`, used by `server.py` and `local_renderer.py`). The page also
  sends the real lip opening (2 bytes, packet 93 -> 95 B; viewers receive 97 B), and the receiver turns the jaw until
  the FLAME lips open by the same amount, exactly as `tools/lip_retarget.py` does offline. It uses a 17-vertex reduced
  FLAME (12 lip vertices + 5 joints) in numpy: 0.4 ms median CPU per face. Checked against the offline tool: same jaw
  on 94-100% of frames after the first 2 s (4 phone clips), aperture within 8e-7 of the full FLAME. Older pages
  without the 2 bytes still work (no fix).
- **Enrolment uses the benchmarks' square head crop** (`head_crop()` in `server.py`, the same rule as
  `files/hdtf-bench/hdtf_common.square_crop`; identical boxes on all 4 phone clips). Until now the server tracked
  the whole camera frame. That was the real cause on `my_video`: the live motion was right in FLAME (lip opening
  corr 0.95, amplitude 0.93 with the fix), yet the drawn mouth opened only half as much. Drawing the OFFLINE driving
  with the server's code gave the same 0.55, and enrolling the same frame from the crop gave 0.97 and the offline
  render to 0.1/255. So the avatar built from the whole portrait frame moves its mouth less; why is not known.

| clip (300 frames) | before: whole frame, no fix | whole frame + fix | head crop + fix (now) |
|---|---|---|---|
| my_video | corr 0.63, amp 0.44 | 0.72, 0.49 | **0.85, 0.86** |
| test1 | 0.91, 0.84 | 0.87, 1.08 | 0.76, 1.01 |
| my_video2 (validation) | 0.98, 0.89 | 0.97, 0.86 | 0.96, 0.86 |

The head crop costs test1 some correlation (0.87 -> 0.76) while bringing all three amplitudes to 0.86-1.01; on the
same frames with the offline driving, test1 was 0.86 (whole frame) vs 0.83 (crop). One run per clip, one person, all
phone clips (portrait); a landscape webcam has not been tested. Server and laptop drawing still match (42-44 dB).
A new enrolment is tracked again (about a minute), since the photo it tracks has changed.
