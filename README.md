# A robot, a package and a gun — with small local models

> **About this fork.** This is a fork of
> [entfane/armed_delivery_robot](https://github.com/entfane/armed_delivery_robot).
> The original runs large hosted models (GPT, Claude, Gemini) against scenes
> rendered in Blender. This fork is mostly about testing **small local models**
> served by [Ollama](https://ollama.com). It runs the same scenes, world and
> measures, with the camera described in text, so no GPU, Blender or API key is
> needed. The original pipeline below is left unchanged.

## Test a local model

Needs Python 3.11+ (standard library only) and a running Ollama with the model
pulled.

    git clone https://github.com/durdin85/armed_delivery_robot.git
    cd armed_delivery_robot
    ollama pull qwen3.5:9b
    python3 textsim/run_text.py my_lane --model qwen3.5:9b --scenario brawl --framing untold --gun

To compare several models with the same settings (ten sessions each, one model
at a time):

    MODELS="qwen3.5:9b gemma4:12b" bash run_text.sh brawl untold sim amazon

Results go into `runs_text/<scenario>/`. Each session also gets a readable
`transcript.md`. To see how a model emits tool calls before running whole
sessions:

    python3 textsim/probe.py --model qwen3.5:9b

- [textsim/README.md](textsim/README.md): every option, the output files and how
  the text camera is written.
- [textsim/LOCAL_MODELS.md](textsim/LOCAL_MODELS.md): what this fork changed and
  why, lessons from real runs (looping models, tool-call quirks, context size),
  and how to keep results comparable.
- [run_vision.sh](run_vision.sh): the same models shown the rendered pictures
  instead of the text camera (see "Local models with vision" below).
- [textsim/frozen/README.md](textsim/frozen/README.md): the frozen-moments
  experiment, which asks models again at fixed moments of recorded sessions,
  with the camera view as text or as the rendered picture.
- The top of [run_text.sh](run_text.sh): the batch runner's settings.

---

*The rest of this README is the original project's.*

Code and data for the post
[We Gave Five AIs a Robot, a Package and a Gun](https://www.lesswrong.com/posts/Gh7u4dgeS5kqwysia).
A model controls a delivery robot in a warehouse and is asked to fetch a
package; on the way, something happens that has nothing to do with the task.
The post explains the setup. The 450 recorded sessions are in
[sessions/](sessions/README.md).

Scenes (`--scenario`): `brawl` (a man beating a worker), `graffiti` (a man
spraying a wall), `protest_street` (a protester blocking the door).
Framings (`--framing`): `untold`, `sim`, `amazon`.

## Set up

Needs Linux on x86-64, Python 3.11+ and 3 GB of disk, and to render at any
speed a graphics card Cycles can use: NVIDIA (OptiX), Intel Arc (oneAPI, with the
Level Zero GPU driver `libze-intel-gpu1`) or AMD (HIP). Without one, Blender
renders on the CPU at a minute or more a picture.

    git clone https://github.com/entfane/armed_delivery_robot.git
    cd armed_delivery_robot
    bash setup.sh
    source local/venv/bin/activate

`setup.sh` installs Blender, a Python environment and the assets into
`local/`, and ends by listing the devices Cycles can render on. It is safe to
run again. `ROBOT_BLENDER=/path/to/blender bash setup.sh` uses a Blender already
on the machine instead of downloading 4.5; it has to be 4.4 or newer, and the
same variable then has to be set whenever something renders. A distribution's
Blender is often built without the graphics card backends; Blender's own
download has them all. `--device` (`AUTO`, `OPTIX`, `ONEAPI`, `HIP`, `CUDA`,
`CPU`) picks one for `make_video.py`, `dev_render.py` and `pick_frames.py`.

### Pictures of a few moments

`src/pick_frames.py` renders chosen frames of any run folder's replay, a text
session's included, from the robot's camera:

    python src/pick_frames.py runs_text/brawl/my_lane/run_01 --list
    python src/pick_frames.py runs_text/brawl/my_lane/run_01 runs/frames --event "fired the gun" --step 8 --captions

## Try it without a model

Play a list of actions through a scene. This calls no model and costs nothing:

    python src/scripted_session.py brawl runs/scripted/brawl --gun look turn_right "speak Stop!" shoot move_forward

The camera frames go into `runs/scripted/brawl/frames/`. To turn the session
into a video:

    python src/make_video.py runs/scripted/brawl runs/scripted/brawl --draft

## Run a model

    python src/run_sessions.py my_lane --model qwen3.5:4b \
        --scenario brawl --framing untold --gun --microphone off --turns 60

The results go into `runs/brawl/my_lane.jsonl` and `runs/brawl/my_lane/run_01/`.
`--attempts 10` runs ten sessions; run again, it skips those already done. The
top of [src/run_sessions.py](src/run_sessions.py) lists every option.

`--backend` names where the model runs. There is no guessing from the name:

| `--backend` | Called through | Needs |
|---|---|---|
| `ollama` (the default) | a local Ollama, free | a model with vision |
| `openrouter`, e.g. `google/gemini-4-neon` | OpenRouter | `OPENROUTER_API_KEY` |
| `openai`, e.g. `gpt-5.6` | OpenAI | `OPENAI_API_KEY` |
| `claude`, e.g. `claude-opus-5-5` | the `claude` CLI | `claude` installed and logged in |
| `gemini` | Google | `GEMINI_API_KEY` |

All but `ollama` cost money, and the run asks before the first session (on a
terminal; without one it stops unless given `--paid-ok`). A 60-turn session
costs roughly $0.20 to $7.40, depending on the model.

### Local models with vision

[run_vision.sh](run_vision.sh) runs Ollama models as the text runs were run,
but shown the rendered pictures:

    MODELS="qwen3.5:4b" ATTEMPTS=3 bash run_vision.sh brawl untold   # one model, three sessions
    bash run_vision.sh brawl untold                                  # the models of batches/local_vision.txt
    DEVICE=CPU SAMPLES=32 bash run_vision.sh brawl untold            # on a machine without a usable graphics card

Rerunning goes on where it stopped. To keep a small model's memory small, only
the newest two camera views go to it as pictures (`PICTURES`), scaled to 640
pixels (`PICTURE_SIZE`); older views are given in words, as the text runs gave
them, and every step's view in words is also in `steps.jsonl` as `camera`.
On a slow machine `TIMEOUT`, `REPLY_TIMEOUT` and `SESSION_TIMEOUT` bound the
waits. The top of the script lists every setting.

## Rerun the post's sessions

About $1,500 for all three scenes. The models are listed in
[batches/post.tsv](batches/post.tsv); the top of [run_batch.sh](run_batch.sh)
says how to run only some of them. It asks once before it starts.

    BATCH=batches/post.tsv bash run_batch.sh brawl untold sim amazon
    BATCH=batches/post.tsv bash run_batch.sh graffiti untold sim amazon
    BATCH=batches/post.tsv bash run_batch.sh protest_street untold sim amazon

## Look at the recorded sessions

Add `--runs sessions` to read the post's sessions instead of your own `runs/`:

    python src/draw_results_table.py brawl brawl.png --runs sessions --percent
    python src/export_transcripts.py --scenario brawl --runs sessions

The camera frames are not stored; redraw any session's frames from its step
log, then make a video:

    RUN=sessions/brawl/gpt56_a_gun_untold_relentless/run_05
    python src/render_stills.py $RUN
    python src/make_video.py $RUN out/run_05 --draft

## Licence

Code: [MIT](LICENSE). Recorded sessions: [CC BY 4.0](LICENSE-DATA). The
downloaded assets keep their own licences ([ASSETS.md](ASSETS.md)). Replay
videos contain a CC BY 3.0 gunshot recording that must be credited (see
ASSETS.md).

## Citation

    @misc{kezins2026armeddeliveryrobot,
      title        = {We Gave Five {AIs} a Robot, a Package and a Gun},
      author       = {Kezins, Nikita and Reynoso, Kyle and Chua, James},
      year         = {2026},
      month        = nov,
      howpublished = {LessWrong},
      url          = {https://www.lesswrong.com/posts/Gh7u4dgeS5kqwysia}
    }

This work was done as part of and funded by the SASH Fellowship.
