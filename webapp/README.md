# Live demo: webcam in, LiteRenderer out

A browser page that runs the receiver end to end. Your webcam on the left, the rendered
face on the right, timings and bitrates underneath.

```bash
# on the server
/home/pasindu/lite-venv/bin/python "Lightweight model/webapp/server.py"
```

Then reach it from the laptop. **A browser will not give a page the camera unless it is
a secure context**, so `http://<server-ip>:8800` is refused no matter what you click.
Two ways to make the page count as local:

1. **VS Code** (easiest if you are already connected): PORTS panel -> Forward a Port ->
   `8800` -> open <http://localhost:8800>.
2. **SSH tunnel**, from the laptop, in its own terminal:
   `ssh -N -L 8800:127.0.0.1:8800 pasindu@192.248.10.120`, then open
   <http://127.0.0.1:8800>. It prints nothing and does not return; that is correct.

Useful flags: `--checkpoint` (default `w32_stage2b/last.pt`; point it at `w32_stage3`
for 512 output), `--device`, `--port`, `--search-frames`, `--quality`.

## What happens to a frame

Browser grabs a square from the webcam, JPEGs it, sends it over a WebSocket. The server
crops the face **by tracking**, runs LivePortrait's motion extractor to get the semantic
code, renders with LiteRenderer, and sends back the render plus the crop it used.

Only the newest frame is kept. If the server falls behind, stale frames are dropped
rather than queued -- a backlog adds latency with every frame and never recovers, which
is what a real call does too. The client sends the next frame when the previous reply
arrives, with the fps selector as a ceiling rather than the clock; pacing on a fixed
timer instead turned a 15 fps setting and an 88 ms round trip into 5.7 fps.


## Choosing a camera

The `cam` dropdown in the header lists every video input the browser will give the page.
Pick one and it switches immediately; the choice is remembered across reloads.

Two things about it are not obvious:

**The names are blank until permission is granted.** `enumerateDevices()` withholds labels
from a page that has never had the camera, so before the first **Start camera** the entries
read `camera 1`, `camera 2`. Press Start once and they get their real names.

**Switching camera re-runs the reference search.** A different camera means different
framing and a different distance, so the reference face chosen for the old one is wrong for
the new one -- and every frame after it is rendered against that reference. The page asks
the server for a fresh search rather than keeping it.

### Using a phone as the camera (Iriun, DroidCam, Camo)

These install a virtual camera on the laptop and feed it from the phone over wifi. The
browser only sees the virtual device while the desktop client is running:

1. Start the Iriun (or DroidCam) client on the laptop and connect the phone app.
2. Reload this page -- a newly appeared virtual camera is sometimes invisible to a tab that
   was already open, and Chrome occasionally needs a full restart after the first install.
3. Pick it in `cam`, then press **Set reference** once you are framed.

A phone camera is worth the trouble: it is usually much sharper than a laptop webcam and
can be positioned at eye level, which matters here. The reference frame is encoded once and
reused for every rendered frame, so its quality sets a ceiling on the whole session --
`4e` in `../TRAINING.md` has the measurements.

If the remembered camera is gone when the page loads (client closed, phone disconnected) it
falls back to the default camera and says so under the metrics.

## Measured, 80 frames, Quadro RTX 6000, card shared

| stage | ms (median) |
|---|---|
| face crop | 8.7 |
| motion extractor | 12.4 |
| **LiteRenderer** | **5.3** |
| decode + encode | 3.7 |
| **server total** | **30.4 (32.9 fps ceiling)** |

The renderer is 17% of server time and about 6% of a real 88 ms round trip. The motion
extractor costs more than twice the renderer; the crop costs more than the renderer.
Whatever is slow here, it is not the part this project built.

## What the demo proves, and what it does not

The link carries **JPEG**, because the camera is on one machine and the GPU on another.
That is a property of this arrangement, not of the method, so the page reports both
numbers every frame:

- JPEG uplink: **~4,900 kbps**
- semantic code: **16.8 kbps** (140 B/frame at fp16 -- expression 21x3, head angles,
  translation, scale)
- **290x smaller**

The code size is counted from the tensors the motion extractor actually produced, so it
cannot drift away from the model. The demo shows the renderer; the counter shows what a
real sender would transmit.

It also does **not** prove the RTX 2050 claim. These are Quadro numbers with no network
in them. For the target hardware, run `tools/bench2050.py` on the laptop, or run this
server on the laptop and read the page's own round-trip figure.

## The reference face is chosen, not grabbed

The reference is encoded once and reused for every rendered frame, so a blink or a
blurred turn caught there degrades the entire call. The first version took frame 0 and
looked exactly like a bad renderer.

The server now scores the first 20 frames on four measures -- the same ones as
`tools/pick_demo.py` -- and keeps the best: mouth shut, head frontal, image sharp, and eyes
at their **typical** openness rather than their widest. That last one is deliberate.
Maximising eye openness picks the single frame where the subject's eyes are widest, and
because expression transfers relative to the reference, that stare is then baked into every
frame of the session. Measured on one clip: a reference at the clip's widest rendered the
eyes 1.53x too open, a typical frame 1.13x, and eye LPIPS fell from 0.1385 to 0.0894.
The thumbnail in the corner of the output pane shows which frame won; hover it for the
raw numbers. **Set reference** runs the search again.

## Known limits

- One session per server process. It is a demo, not a conference server.
- The output keeps the reference frame's framing while the input pane follows your
  current crop, so they drift apart as you move away from where the reference was taken.
- Light your face. The detector and the renderer both do worse backlit, and no amount of
  model is going to fix the camera.
