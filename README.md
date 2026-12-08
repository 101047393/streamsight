# streamsight

Eyes for an AI agent: it watches a video, a stream or a screen recording all the way through, and tells
the agent in words what happened, when and where, so the agent need not look at frames itself.

It splits seeing in two:

- **Measuring** (always on, on this machine's CPU, no model): which frames changed and where; where a
  motion stops being continuous (a pose that pops, a weapon that jumps, a flicker), from optical flow at
  the video's own frame rate; what text is on screen (OCR); where the subject is; what holds still.
  These are computed, so their times and places are exact.
- **Saying what it is** (only when asked, by a vision model you choose): each measured event is put
  into words from its before and after frames. The times stay the measured ones; the model only names
  what changed. Where the model and the text read off the frames disagree, the answer is "unclear".

Whatever does the saying (an open model on your GPU, or Claude), the measuring makes it cheap and keeps
its times honest; a better model only makes the words better.

## Tools (MCP)

| Tool | What it gives |
|---|---|
| `watch(source)` | Starts watching a file, stream URL, camera index, folder of frames, or a web page (`browser:<url>`, or `browser-cdp:<url>` to watch a browser already running with remote debugging); returns the timeline |
| `act(action, target, text)` | Drives a `browser:` page: goto, click (visible text or CSS), fill (label or CSS), press, scroll; returns when it was done, so `expect(..., start=that, timeout=...)` can wait for the result |
| `timeline(said=False)` | The video as text: motion over time as digits, `subject` box and size, `odd` (continuity breaks), `changes`, `still`, `cuts`. `said=True` adds `events`: each change, break and cut with a sentence on what changed |
| `ask(question, t / start-end)` | A question answered in words, from the measured events and a few chosen frames |
| `expect(condition, t / start-end, timeout)` | true / false / "unclear", with evidence; text in quotes is checked by OCR too; with `timeout` on a live source, waits until it holds |
| `expect(test=..., region=..., since=...)` | The same, **measured, with no model**, for what is seen rather than read: on a region (`text:Save`, `css:#save` on a web page, `x,y,w,h`, `center`...), test `greyed`, `content`, `blank`, `moving`, `still`, `stopped`, `changed`, `unchanged`, `like` (a reference picture), `overlay`; on a web page also `disabled`, `enabled`, `visible`, `hidden`, read from the page itself. The answer carries the numbers it was decided on |
| `contact(kind)` | One picture when one is needed: `moments` (the frames worth seeing, zoomed to the subject, numbered), `changes` (before / after), `odd` (consecutive frames round each break) |
| `frame(t, box / tile)` | The exact frame at a time, or tile #n of the last contact sheet, at full size |

The same on the command line: `streamsight timeline|contact|frame|ask|expect <video> ...` (`--help`).

## Install

```bash
pip install "streamsight[claude] @ git+https://github.com/101047393/streamsight"
```

```bash
claude mcp add streamsight -- streamsight serve
```

For web pages, also `pip install "streamsight[browser]"` and a Chromium Playwright can launch
(`STREAMSIGHT_CHROMIUM` points at one already installed).

The loop for a web page, with no screenshot: `watch("browser:http://localhost:3000")`, then
`act(id, "click", "Save")`, then `expect(id, 'a message saying "Saved"', start=<act's t>, timeout=10)`.

Without a vision model, everything that measures works, and `expect` answers conditions about on-screen
text from OCR alone.

## The vision model (for `ask`, `expect`, `timeline(said=True)`)

Claude, through the Anthropic SDK (credentials: `ANTHROPIC_API_KEY` or `ant auth login`):

```bash
export STREAMSIGHT_VLM_PROVIDER=anthropic
```

`STREAMSIGHT_VLM_MODEL` picks the model (default `claude-opus-5-5`); `STREAMSIGHT_VLM_EFFORT` the effort.

Or any OpenAI-compatible server, for instance vLLM serving Qwen3-VL on your own GPU:

```bash
export STREAMSIGHT_VLM_URL=http://localhost:8000/v1 STREAMSIGHT_VLM_MODEL=Qwen/Qwen3-VL-8B-Instruct-FP8
```

`STREAMSIGHT_VLM_KEY` or `STREAMSIGHT_VLM_KEY_FILE` for that server's key.

## What it has been measured on

**Things seen on web pages** (`experiments/web/bench_seen.py`: a button that greys out, a chart drawn
on a canvas, a picture that loads late, a spinner that stops, a dialog that dims the page): measured
tests got all 6 right at each run, and said no for all 6 when checked right after the click, before any of
it had happened; one screenshot 0.5, 1 or 2.5 s after the click (judged by the same measurement) was right
3, 3 and 4 times. About 50 to 90 tokens an answer, 0.3 to 2.6 s.

**Acting on web pages** (`experiments/web/bench.py`, six scenarios: a quick result, a slow load, an
error that flashes for half a second, a dialog that closes itself, a validation message that comes and
goes): one screenshot taken 0.5, 1 or 2.5 s after a click held the answer 3, 3 and 2 times of 6;
`act` then `expect` found it 6 of 6 times, at about 80 tokens a check against about 1,230 for the
picture, taking 1.5 to 5 s. Whether a screenshot "held the answer" is judged by the answer's text being
in it, so this measures when the picture was taken, which is where one screenshot fails; the scenarios
are ours, made to have timing, and conditions about text were answered by OCR with no vision model.


**Films** (12 game animation films and a web recording with planted faults; the films and the scripts
run on them are not in this repository):

- Reviewing animation films with streamsight found 29 to 33 of 53 known problems against 24 with the
  three stills per film used before; continuity breaks (pose pops) were found only with it.
- Continuity found the planted and real pops at the right frame (1.717 s, 2.033 s), in files and live.
- With Qwen3-VL-8B, `expect` judged 9 of 10 known states right and said "unclear" on the tenth; the
  narrated timeline put every event of the web recording at its true time.
- Known limit: an 8B open model cannot see the details of stylized game characters (a sword that flips,
  stiff cloth); a better model, or the game's own data, is needed there.
