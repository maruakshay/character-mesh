# Character Mesh

Your webcam finds your face, turns it into a live 3D mesh, and puts it on a 3D character. The character blinks, talks and turns with you. Its arms and fingers copy yours. You move through a story with hand gestures, talk, and save the video.

![The six places in the live app](docs/live.jpg)

There are two ways to make a video:

| | Live | Cinematic |
|---|---|---|
| When | While you act | After you record |
| Made by | Python and OpenGL | Blender (Cycles) |
| Look | Stylised 3D | Realistic materials, light, leaves, focus blur and film cameras |
| Time | Ready when you stop | Slow. See [Cinematic mode](#cinematic-mode) |
| Needs Blender | No | Yes, version 5 |

![Frames from cinematic mode](docs/cinematic.jpg)

The person in these pictures is computer-generated.

## Start

You need Python 3.10 to 3.12, a webcam and a microphone. It was built and tested on an Apple Silicon Mac.

With [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/maruakshay/character-mesh.git
cd character-mesh
uv run python -m character_mesh
```

With pip:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m character_mesh
```

On macOS, allow the camera and the microphone for your terminal when it asks. If you said no before, change it in System Settings > Privacy & Security, then restart the terminal.

For a wide video, add `--shape wide`. To see all options, add `--help`.

## Gestures

Sit so that the camera sees your face and your raised hands. Put light on your face.

| Do this | Result |
|---|---|
| Move your arms and fingers | The character copies you |
| Hold one open hand far out to the side | Walk that way |
| Pinch near an object | Pick it up |
| Move quickly, then open the pinch | Throw it |
| Make a fist for one second, then open your hand | Release your power |
| Move two open hands apart or together | Zoom in or out |
| Swipe an open hand to the left or right | Next or previous place |
| Hold up 1, 2 or 3 fingers for one second | Change character |

If you talk with your hands, press `L` to lock the gestures. The arms still follow you.

## Keys

| Key | Action | Key | Action |
|---|---|---|---|
| `R` | Record (after 3 seconds) or stop | `V` | Change voice |
| `K` | Cinematic render of the last recording | `O` | Vertical or wide video |
| `1` `2` `3` | Character | `L` | Lock gestures |
| `N` `B` | Next or previous place | `M` | Show the face mesh |
| Arrows | Walk and zoom | `T` | Start the story again |
| `P` | Power | `H` | Hide the side panel |
| `C` | Next camera | `Esc` | Quit |

## Stories

| Character | Places | Voice |
|---|---|---|
| Astronaut | Starship Aster, The Crystal World | Astronaut radio |
| Hooded Hero | The Whispering Forest, The Dragon's Keep | Deep hero |
| Kite Runner | The Night Market, Kite Festival Rooftop | Natural |

Each place has four short story lines. Each line has one gesture to do. To change the words or the goals, edit [`character_mesh/story.json`](character_mesh/story.json). The other voices are Cave echo and Tiny helper.

## Your files

Videos go to `recordings/`. For each video there is also a `.take` folder with your motion, the camera picture and your voice. Cinematic mode needs it. Delete it when you do not need it, or start the app with `--no-take`.

Your face, voice and videos stay on your computer, and git ignores `recordings/`. The app does not need the internet.

The MediaPipe library, which finds your face and hands, sends a few kilobytes of usage statistics to Google by default. On macOS, this app blocks that ([`private.py`](character_mesh/private.py)). On Windows and Linux it is not blocked.

## Cinematic mode

Record a video, then press `K`, or run:

```bash
python -m character_mesh.cinematic
```

This plays your recording again in Blender. It chooses film shots: wide at the start of a place, close when you talk, and wide again for walking and powers. The result is saved next to the live video as `<name>-cinematic.mp4`.

| Quality | Size (vertical) | Time for one frame on an M5 MacBook Air |
|---|---|---|
| `--quality draft` | 540x960 | 5 to 20 seconds |
| `--quality medium` (default) | 810x1440 | 15 to 40 seconds |
| `--quality high`, with fog | 1080x1920 | About 1 minute or more |

The spaceship is fast and the forest is slow. One second of video is 24 frames, so 10 seconds of video takes about 20 to 80 minutes in `draft`, and 1 to 3 hours in `medium`. Start with a short recording and `draft`. You can stop at any time. Run the same command again, and it continues from the last finished frame. The first render also needs a few minutes to prepare the graphics card.

`--camera recorded` keeps the live camera. `--no-captions` removes the story text. For a full list, use `--help`.

The faces, places and materials look realistic, but the characters keep simple, designed shapes. A sharp, well-lit webcam picture makes the largest difference to the face.

## Use a video file

You can use a video in place of the webcam:

```bash
python -m character_mesh --video me.mp4 --character hero
```

## Change the characters and places

The models are made by code in [`blender/`](blender). Edit the code, then build them again:

```bash
blender -b --python blender/build_characters.py -- hero
blender -b --python blender/build_places.py -- forest
```

| File | Job |
|---|---|
| `character_mesh/tracking.py` | Camera, face landmarks, hand landmarks |
| `character_mesh/facemesh.py` | Landmarks to a textured 3D face |
| `character_mesh/avatar.py` | Arms, fingers, head and walking |
| `character_mesh/gestures.py` | Hand poses to actions |
| `character_mesh/world.py` | Story, objects, camera, particles |
| `character_mesh/render.py` | OpenGL drawing |
| `character_mesh/private.py` | Blocks MediaPipe statistics on macOS |
| `character_mesh/recorder.py` | Video, voice effects, motion data |
| `blender/realism.py`, `blender/cinematic.py` | Realistic materials and the film render |

## Test

```bash
uv run pytest
```

`tools/fake_webcam.py` makes a test video of a computer-generated person who does every gesture.

## Licence

The code and the 3D models are under the [MIT licence](LICENSE). The two files in `assets/models/` are MediaPipe models by Google, under the [Apache 2.0 licence](https://www.apache.org/licenses/LICENSE-2.0).

Use your own face, or ask first. Do not use this app to pretend to be another person.
