# Tutorials & Studio Workflows

Practical walkthroughs for getting clean, natural performances out of Voice Studio without leaving your local machine.

---

## Tutorial 1: Recording & Importing Voice Profiles (Sub-Limit vs. Long Tapes)

Voice quality hinges on reference audio clarity. DiT flow-matching models attend jointly over reference frames and target frames, which means feeding a raw 70-second monologue directly into zero-shot inference wastes quadratic attention memory and muddies prosody.

Voice Studio handles both short takes and long recordings automatically:

### Case A: Crisp 6 - 12.5s Clip (Preserved As-Is)
1. Open **Voices** -> **New Voice**.
2. Select one of the three built-in prompts (*Balanced & Measured*, *Warm & Conversational*, or *Crisp & Assertive*) and record 8 - 10 seconds in a quiet room, about 15 - 20 cm from your microphone.
3. Because your clip sits below your hardware snippet limit (`12.5s` on 16 GB Apple Silicon), Voice Studio preserves the waveform **100% intact** - no forced cropping and no splitting.

### Case B: Long 20s - 90s Voice Memo (Auto-Partitioned Multi-Clip Bank)
1. Drag an iOS Voice Memo (`.m4a`) or long `.wav` recording onto the dropzone.
2. Native macOS `afconvert` normalizes the file to 24 kHz mono PCM WAV while Apple `SpeechAnalyzer` extracts word-level timestamps.
3. The sentence-aligned partitioner (`partition_speech_clips`) slices the long recording at natural punctuation and breath pauses into:
   - **1 primary reference clip** (`6 - 12.5s`) for fast conditioning, and
   - **N attached voice snippets** (`Part 2`, `Part 3`, ...) stored directly on the voice profile, while retaining a lossless backup of the full original upload (`*_orig.wav`).

---

## Tutorial 2: Personalizing Cadence with RL Advantage-Weighted Flow LoRA

Zero-shot cloning captures timbre well, yet subtle rhythm, vowel color, and micro-phrasing improve markedly once you adapt the DiT attention projections (`to_q`, `to_k`, `to_v`, `to_out.0`) across multiple clips of the same speaker.

### Step-by-Step
1. On any saved voice card in **Voices**, click **Enhance & Train** to open the Voice Enhancer drawer.
2. Review your **Snippet Bank**. Add extra `.wav` or `.m4a` clips if you want broader phonetic coverage (aim for 2 - 8 clean clips totaling 15 - 70 seconds).
3. Scroll to **Voice LoRA Adapter** and expand **Advanced Training Parameters**:
   - **RL Advantage-Weighted Flow (`RL-LoRA`)**: Leave **Enabled** (recommended). On each step, the trainer runs a paired noise/span evaluation against the frozen base policy (`scale = 0.0`), scores acoustic quality + cosine velocity alignment, weights gradients by advantage over an EMA baseline, schedules clips via a UCB1 bandit, and enforces a KL trust region (`kl_beta = 0.04`) against overfitting.
   - **Rank**: `Rank 8` balances expressiveness and speed (`1.44M` trainable parameters across 88 attention layers).
   - **Steps**: Drag the range slider or type an exact step count into the numeric box (`60` steps takes ~2.5 - 3.5 minutes on an Apple M5 16 GB using hybrid `float32` master weights + `bfloat16` MPS autocast; `120` steps takes ~5 - 7 minutes).
4. Click **Queue RL-LoRA Training**.
5. Monitor live step progress, loss, reward, and elapsed time in the top status banner (or click **Cancel** at any moment to stop cleanly).
6. Once complete, every future synthesis and word edit for that voice automatically hot-swaps the trained `.pt` adapter. You can dial the **Adapter Strength** slider (`0.0x` to `1.5x`) or toggle the adapter off without deleting it.

---

## Tutorial 3: Multi-Part Monologues in Script Studio

Long-form narration sounds far better when directed line-by-line rather than generated in one breathless block.

1. Switch to **Script Studio** and create a new project:
   - Enter a project title, choose your default voice, and paste a multi-paragraph script (blank lines or sentences split into individual chunks).
2. For each line card:
   - Adjust **Speed** (`0.85` - `1.15`) or **NFE Steps** (`24` balanced, `32` studio quality).
   - Click **Generate** to render using the line's locked seed, or **Re-roll Seed** to audition a fresh inflection.
   - Use the take selector dropdown on any line to switch between earlier takes at any time.
3. Set **Pause (s)** (for example `0.45s` for dramatic pacing or `0.25s` for brisk dialogue) and click **Stitch Master WAV**.
4. Audition the combined master directly in the studio header or download the stitched 24 kHz PCM WAV.

---

## Tutorial 4: Surgical Word & Phrase Repair (`Enhance Words`)

When 90% of a take lands with great emotion but a single word rushes or mispronounces, don't throw away the take.

1. Click **Enhance Words** on any take card (from **Quick Generate** or **Script Studio**).
2. Voice Studio runs native Apple `SpeechAnalyzer` word alignment on the take (or click **Detect Words** if not yet indexed) and renders interactive **Word Chips** underneath the HiDPI waveform.
3. **Select the target span**:
   - Tap a single word chip (or Shift-click a range of chips) to bracket that exact phrase with automatic co-articulation padding, **or**
   - Drag handles directly on the waveform canvas and press **Play Selection** to verify the boundaries by ear.
4. Edit **Full Target Transcript** to reflect the corrected spelling or replacement words.
5. Click **Enhance Selected Words**. F5-TTS masks only the highlighted mel frames and infills new speech seamlessly into the surrounding performance.
6. Compare original and enhanced revisions in the **Revision History** rail; if the take came from **Script Studio**, leave *Promote to active chunk take* checked so your master script updates automatically.

---

## Tutorial 5: Command-Line Batch Synthesis

Need scriptable generation without opening a browser? Use the two CLI entrypoints installed by `uv sync`:

```bash
# Single clip synthesis from any reference WAV + transcript
uv run voice-monologue 
  "Every seam tells the truth long after the spotlight moves on." 
  --ref-file /path/to/reference_10s.wav 
  --ref-text "Exact transcript of your ten second reference clip." 
  --nfe-step 32 
  --seed 42 
  -o spotlight.wav

# Regenerate specific 1-based parts of a multi-part script and re-stitch
uv run python generate_monologue.py --parts 2 5 --pause 0.45
```
