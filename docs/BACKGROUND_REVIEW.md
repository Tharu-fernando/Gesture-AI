# GestureVoice — AI Background Replacement Technical Review

**Review Scope:** Read-only code, pipeline, privacy, and 720p performance audit (zero code files modified).  
**Environment:** Windows 11 x64 · Python 3.12.10 (`.venv`) · OpenCV · MediaPipe Tasks (`selfie_segmenter.tflite`, `blaze_face_short_range.tflite`) · PySide6.  
**Files Audited:**
- `gesturevoice/services/background_engine.py` (628 lines)
- `gesturevoice/services/camera_worker.py` (493 lines)
- `gesturevoice/services/auto_framing_engine.py` (452 lines)
- `gesturevoice/services/invisibility_engine.py` (503 lines)
- `gesturevoice/services/virtual_camera.py` (470 lines)
- `gesturevoice/ui/views/background_studio_view.py` (572 lines)
- `gesturevoice/ui/main_window.py` (750 lines)
- `gesturevoice/state.py` & `gesturevoice/models.py`
- `tests/test_ai_background_replacement.py` (401 lines)

> **Important Note on Visual Quality (`NOT TESTED`):** `tests/clips/` does not exist in this repository (`0` recorded real-world webcam clips). Therefore, **real-person visual quality** (real hair, glasses, headphones, chairs, real lighting, real webcam noise) is marked **`NOT TESTED`**. All findings below are proven from source-code inspection, TFLite flatbuffer inspection, deterministic pipeline probes, and synthetic 720p diagnostic renders.

---

## Executive Summary — 14-Question Audit Scorecard

| # | Question | Status | Key File & Line Evidence |
|---:|---|---|---|
| **1** | Real mask resolution & enlargement to 720p | **BROKEN** *(low-res 5× bilinear upscale)* | `selfie_segmenter.tflite` native tensor is **`256×144`** (`[1, 144, 256, 1]`). `background_engine.py:581-583` resizes to `320×180`, MediaPipe resizes `320×180 → 256×144 → 320×180`, and `background_engine.py:591` enlarges `320×180 → 1280×720` via plain `cv2.INTER_LINEAR` (no guided/joint-bilateral filter). |
| **2** | Hair, fingers, glasses, headphones, chair edges | **MISSING / BROKEN** *(visual quality: NOT TESTED)* | `background_engine.py:384-397` applies `MORPH_CLOSE (5×5)` + `GaussianBlur (5×5)` at `320×180` (~20 px blur band at 720p). Zero hair matting, zero edge-aware refinement, zero chair/accessory handling. |
| **3** | Old room colour left around edges | **BROKEN / MISSING** | `background_engine.py:596, 605, 614, 625` use raw `cv2.blendLinear(fg, bg, fg_full, 1-fg_full)` with **zero foreground colour decontamination / spill suppression**. Old room colour bleeds into every semi-transparent edge pixel. |
| **4** | Can the real room appear during fast movement or model failure? (**CRITICAL PRIVACY**) | **BROKEN — CRITICAL** | **4 separate fail-open leaks** (`background_engine.py:585-588, 602-603, 611-612`; `invisibility_engine.py:200-208`; `camera_worker.py:374-378`) output the **100% raw real room** straight to OBS Virtual Camera on failure. Plus **fast movement leaks 32% of the real room** on frame 1 via unconditional EMA (`background_engine.py:394-396`). |
| **5** | Applied to whole person equally? Is skin protected? | **BROKEN / MISSING** | `background_engine.py:531-545` applies one global 256-entry RGB `cv2.LUT` to every pixel equally (face, eyes, hair, shirt). Despite docstring text at `:477`, there is **no face mask and no skin detector** — only fixed LAB clamps (`da ∈ [-11, 11]`, `db ∈ [-18, 18]`). |
| **6** | Light direction used, or only overall brightness & colour? | **MISSING** | `background_engine.py:501-504` collapses the background into 3 scalars (`bg_L`, `bg_a`, `bg_b`, 65% upper 78% + 35% full). No left/right/top directional shading; rim wrap (`:549-557`) is an undirected perimeter erosion glow. |
| **7** | Do sharpness & camera noise match between person & background? | **MISSING** | Zero sharpness/DOF matching and zero camera grain/noise synthesis anywhere in `background_engine.py`. |
| **8** | Is old lighting data cleared when background changes? | **BROKEN** | `set_image_background` (`:256-272`), `set_video_background` (`:274-314`), `set_blur` (`:233-241`), `set_remove_background` (`:243-254`), and `reset` (`:220-231`) **never clear `self._relight_ema`**. Verified empirically: old scene EMA `(3.55, 11.0, 18.0, 0.973)` stayed intact after switching to a cool background. |
| **9** | Are lighting settings saved after camera or app restart? | **BROKEN / MISSING** | `models.py:63-106` (`AppSettings`) has **zero** background/relight fields (lost on app restart). `main_window.py:468-508` creates a fresh `CameraWorker` → fresh `BackgroundReplacementEngine` on camera restart without re-applying `BackgroundStudioView` UI state (desyncing UI from engine). |
| **10** | Exact video step order; Auto Framing before/after BG; does custom BG move/zoom? | **WORKING** | Exact order: `cap.read` → `cv2.flip` → `BGR→RGB` → `InvisibilityEngine` → **`AutoFramingEngine` (BEFORE BG)** → `BackgroundReplacementEngine` → `OBSVirtualCamOutput` → `QImage` preview (`camera_worker.py:356-415, 451-480`). Custom Image/Video BG stays stationary when user moves; Blur mode pans/zooms the blurred room. |
| **11** | Does background brightness or colour change when I move? | **WORKING** *(Image/Video/Remove)* / **BROKEN** *(Blur)* | Custom Image/Video pixels where `fg_full == 0` have **0 pixel diff** when foreground moves (verified empirically). In Blur mode, webcam AE/AWB shifts the blurred real room. Note: moving dark/bright clothing still shifts *foreground* relighting because `fg_L/a/b` averages the whole mask (`:496-498`). |
| **12** | Does mask flicker when still, or leave a trail when moving? | **PARTIALLY WORKING / BROKEN** | Still: `0.68/0.32` EMA (`:394-396`) suppresses single-frame noise. Moving: unconditional EMA leaves a **2–4 frame 32% ghost trail** behind the person AND makes the leading edge of the moving person **32% translucent** (see evidence images). |
| **13** | Is background mirrored wrongly in virtual camera output? | **BROKEN** | `camera_worker.py:473-474` mirrors the webcam (`mirror_camera=True` default in `models.py:67`), then `bg_engine.apply` composites an **un-mirrored** custom image/video behind the **mirrored** person, and `virtual_cam.submit_rgb` sends that unchanged to OBS Virtual Camera. Remote viewers see a mirrored person (backwards shirt text) + un-mirrored BG; Zoom/Meet/Teams self-view mirrors it again → backwards BG logos/text! |
| **14** | 720p per-step ms & FPS matrix (Blur/Image/Video × Relight × Auto Framing) | **BROKEN** *(Relight & Video miss 30 FPS)* | Measured on this PC at 1280×720: `image + Relight ON` drops to **23.6–25.4 FPS** (relight alone took up to **65.2 ms** standalone / ~27–59 ms in-loop, contradicting the `:475` `~2 ms` docstring!). `video + Relight ON` drops to **12.6–20.9 FPS**. `blur_med` achieves **35.4–51.7 FPS**. |

---

## Detailed Question-by-Question Audit

### CUT-OUT (Questions 1–4)

#### Q1. Real mask resolution and enlargement to 720p — `BROKEN` (low-resolution double-bilinear pipeline)
- **TFLite Flatbuffer Inspection (`gesturevoice/assets/selfie_segmenter.tflite`, 250,177 bytes):**
  - Native input tensor: `input_1` = **`[1, 144, 256, 3]`** (height `144`, width `256`).
  - Native output tensor: `segment_back` = **`[1, 144, 256, 1]`** (**256 × 144** true AI resolution — 1/25th of 720p pixel count).
- **Pipeline Resizing Steps:**
  1. `background_engine.py:581-583`: downscales `1280×720` → **`320×180`** (`cv2.INTER_AREA`).
  2. `invisibility_engine.py:192-199` / `background_engine.py:371-378`: passes `320×180` to MediaPipe `ImageSegmenter`, which internally resizes `320×180 → 256×144` for inference and resizes the `256×144` mask back to `320×180`.
  3. `background_engine.py:384-397`: `_refine_person_mask()` runs `MORPH_CLOSE (5×5)`, linear smoothstep `(closed - 0.18) / 0.64`, `GaussianBlur (5×5)`, and EMA at `320×180`.
  4. `background_engine.py:591`: `fg_full = cv2.resize(fg_small, (w, h), interpolation=cv2.INTER_LINEAR)` enlarges `320×180 → 1280×720` (**4.0×** from working buffer, **5.0×** total linear stretch from the native `256×144` mask).
- **Missing:** No guided filter, no joint bilateral upsampling, no edge-aware alpha matting using the high-res 720p RGB edges.

#### Q2. Hair, fingers, glasses, headphones, and chair edges — `MISSING / BROKEN` *(Real visual quality: `NOT TESTED`)*
- `background_engine.py:386-391` applies an isotropic `5×5` morphological closing and `5×5` Gaussian blur at `320×180`. When upscaled `4×` to 720p, a 5-pixel blur kernel spans **~20 pixels** at 720p.
- Fine structures narrower than ~8–12 px at 720p (strands of hair, thin glasses rims, separated fingers, headphone bands) are below 2–3 px at `256×144` and are either erased or turned into a blurry cloud.
- There is no trimap generation, no hair matting model, and no logic to exclude chair headrests/backs (which MediaPipe selfie segmenter frequently includes or flickers on).

#### Q3. Old room colour left around the person's edges — `BROKEN / MISSING`
- `background_engine.py:596, 605, 614, 625` composite using unmodified foreground RGB:
  ```python
  out_rgb = cv2.blendLinear(relit_fg, bg_rgb, fg_full, bg_weight)
  ```
- Because real camera pixels along hair/shoulder edges are already a physical mix of foreground + old room colour (`C = α·F + (1−α)·B_old`), blending `C` directly onto `B_new` leaves `α·(1−α)·B_old` embedded around the entire silhouette.
- There is **no colour decontamination** (`F_est = (C - (1-α)·B_old)/α` or fast foreground-colour propagation/erosion). Our synthetic close-up (`docs/background_review_evidence/edge_closeup_4x.png`) clearly shows the cyan-teal real-room fringe around the head and shoulders against a dark warm studio background.

#### Q4. Can the real room appear during fast movement or if the model fails? — `BROKEN — CRITICAL PRIVACY`
Four independent fail-open paths expose **100% of the user's real room** directly to OBS Virtual Camera and Clean Stream Pop-Out, plus one motion-trail leak:

1. **Missing / uninitialized model leaks 100% real room (`background_engine.py:585-588`):**
   ```python
   raw_mask = self._get_raw_person_mask_small(live_small)
   if raw_mask is None:
       self._last_error = "AI segmentation model unavailable — showing original camera feed."
       return rgb_frame, self.status()
   ```
   Verified empirically: with segmenter unavailable, `bg.apply(frame)` returned the exact unedited real-room frame (`Q4A_MODEL_FAIL_LEAKS_REAL_ROOM=True`).
2. **Shared segmenter runtime exception leaks 100% real room (`invisibility_engine.py:200-208`):**
   `CameraWorker` shares `InvisibilityEngine.segment_person` with `BackgroundReplacementEngine` (`camera_worker.py:130-133`). On any exception inside `self._segmenter.segment(...)`, `invisibility_engine.py:207` catches it and returns `np.ones((h, w), dtype=np.float32)` (100% foreground!). `background_engine.py` treats `1.0` everywhere as "the entire room is the person" and composites **100% raw real room** (`Q4B_INVISIBILITY_FALLBACK_MASK_MIN_MAX=(1.00, 1.00)`).
3. **`CameraWorker` swallows `bg_engine.apply()` exceptions and transmits raw room (`camera_worker.py:374-383`):**
   ```python
   try:
       display_rgb, bg_st = self.bg_engine.apply(display_rgb)
   except Exception:
       pass
   ...
   self.virtual_cam.submit_rgb(display_rgb)
   ```
   Any crash inside `bg_engine.apply()` silently sends the unmasked real room straight to Zoom/Discord/Meet!
4. **Missing image/video background frame returns raw room (`background_engine.py:602-603, 611-612`):** If `_get_image_bg` or `_get_video_bg` returns `None` (e.g., corrupted/unreadable video codec mid-stream), it returns `rgb_frame`.
5. **Fast movement leaks 32% of the real room on frame 1 (`background_engine.py:394-396`):**
   ```python
   if self._prev_mask_small is not None and self._prev_mask_small.shape == refined.shape:
       refined = refined * 0.68 + self._prev_mask_small * 0.32
   ```
   Because EMA is unconditional (not gated by mask difference/motion), when the user leans away, stands up, or waves quickly, the vacated area retains `α = 0.32` on frame 1, `0.10` on frame 2, and `0.033` on frame 3 — **literally revealing the real room behind the user** (verified in `docs/background_review_evidence/normal_view.png` and `mask_720p.png`).

---

### COLOUR AND LIGHT (Questions 5–9)

#### Q5. Applied to whole person equally? Is skin protected? — `BROKEN / MISSING`
- `background_engine.py:531-545` builds a single global 256-entry RGB lookup table (`lut_rgb`) and runs `relit_fg = cv2.LUT(rgb_frame, lut_rgb)` over the **entire** frame.
- Every foreground region — facial skin, sclera/eyes, teeth, hair, and clothing — receives the **exact same global brightness, gamma, and colour-tint curve**.
- Despite the docstring claim at `background_engine.py:477` (*"with skin-tone protection"*), there is **no face bounding box, no face landmark mask, and no skin-colour classifier** anywhere in `_relight_foreground_to_scene`. The only safeguard is clamping the global LAB shift (`da ∈ [-11, 11]`, `db ∈ [-18, 18]`, `dL ∈ [-26, 26]`).

#### Q6. Light direction used, or only overall brightness and colour? — `MISSING`
- `background_engine.py:501-504` collapses the background into 3 global scalars (`bg_L`, `bg_a`, `bg_b`) weighted 65% upper 78% + 35% full frame.
- There is **zero directional lighting estimation** (left vs right key light, top vs bottom gradient, backlit vs frontlit). A bright window on the left side of a custom background produces identical lighting on both cheeks.
- The "directional edge light-wrap" (`:547-557`) erodes the mask uniformly in all directions with a circular `11×11` kernel (`:124`) and blends a blurred copy of the background around the perimeter — while it does sample local perimeter colours (`bg_glow_small`), it does not model light direction across the face or body.

#### Q7. Do sharpness and camera noise match between person and background? — `MISSING`
- Inspected all 628 lines of `background_engine.py`: there is **no sharpness/blur matching** (e.g., matching lens depth-of-field blur of a crisp stock photo to a soft 720p webcam) and **no camera sensor noise/grain matching** (e.g., matching low-light webcam ISO grain onto a noiseless digital PNG/MP4 background).

#### Q8. Is old lighting data cleared when the background changes? — `BROKEN`
- `self._relight_ema` is only cleared in `apply()` when `mode == "none"` (`:567`) and in `set_relight(enabled=False)` (`:212-213`).
- It is **NOT cleared** in:
  - `set_image_background()` (`:256-272`)
  - `set_video_background()` (`:274-314`)
  - `set_blur()` (`:233-241`)
  - `set_remove_background()` (`:243-254`)
  - `reset()` (`:220-231` — only clears on the next `apply()` call)
- **Empirical proof:** After running frames with a bright warm orange image (`_relight_ema = (3.549, 11.0, 18.0, 0.97296)`), calling `set_image_background(cool_blue_img)` left `_relight_ema` **unchanged** (`CLEARED=False`), causing warm orange lighting to bleed onto the user's face against a cool blue scene for ~10–15 frames (`ema = 0.22`).

#### Q9. Are lighting settings saved after a camera or app restart? — `BROKEN / MISSING`
- **App Restart (`MISSING`):** `gesturevoice/models.py:63-106` (`AppSettings`) contains **no fields** for background mode, image/video path, blur strength, remove fallback colour, `relight_foreground`, or `relight_strength`. Every setting resets to defaults (`mode="none"`, `relight_foreground=True`, `relight_strength=0.65`) when the app closes.
- **Camera Restart (`BROKEN` + UI desync):** `gesturevoice/ui/main_window.py:468-508` (`_start_camera()`) instantiates a brand-new `CameraWorker` (which instantiates a fresh `BackgroundReplacementEngine` with defaults). Unlike `invisibility` (`:489, 504`), `_start_camera()` **never restores** the active background mode or `BackgroundStudioView`'s relighting checkbox/slider. If the user toggles Camera Off → On or changes camera index, background replacement silently turns OFF and relight resets to 65% while the UI still shows the user's previous slider/checkbox state!

---

### STABILITY (Questions 10–13)

#### Q10. Exact order of all video steps; Auto Framing vs Background; does custom BG move/zoom? — `WORKING`
Exact per-frame execution order in `gesturevoice/services/camera_worker.py`:
1. **Webcam Capture:** `ok, bgr = cap.read()` (`:451`, target 1280×720 MJPG @ 30 FPS).
2. **Horizontal Mirror:** `if self._mirror: bgr = cv2.flip(bgr, 1)` (`:473-474`).
3. **Colour Conversion:** `raw_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)` (`:477`).
4. **Decoupled Dispatch:** publishes `raw_rgb` to `_hand_slot` (parallel `GestureEngine` worker thread, `:479`) and `_fx_slot` (effects thread, `:480`).
5. **Invisibility Cloak:** `display_rgb, inv_st = self.invisibility.apply(raw_rgb)` (`:356`).
6. **AI Auto Framing (BEFORE Background Replacement):** `display_rgb, af_st = self.auto_framing.apply(display_rgb, detect_rgb=raw_rgb)` (`:364`).
7. **AI Background Replacement (AFTER Auto Framing):** `display_rgb, bg_st = self.bg_engine.apply(display_rgb)` (`:375`; skipped if `inv_st.active` is True, `:369-372`).
8. **Virtual Camera Output:** `self.virtual_cam.submit_rgb(display_rgb)` (`:383`, bounded 1-slot writer thread → NV12 → `OBSVirtualCamVideo` shared memory).
9. **UI Preview / Clean Stream Pop-Out:** `QImage.copy()` emitted via `frame_ready` (`:412-415`) only when `_preview_active` is True.

- **Does a custom background move or zoom when I move?** **No** for Custom Image and Custom Video (because Auto Framing crops/scales the person frame *before* `bg_engine.apply` composites it onto the fixed 1280×720 custom image/video). **Yes** for Background Blur (because Blur blurs the already-cropped/zoomed webcam frame).

#### Q11. Does background brightness or colour change when I move? — `WORKING` (Image/Video/Remove) / `BROKEN` (Blur)
- **Custom Image / Custom Video / Remove (`WORKING`):** Verified empirically (`Q11_CUSTOM_IMG_BG_PIXEL_DIFF_WHEN_FOREGROUND_CHANGES = 0`). Background pixels where `fg_full == 0` are untouched.
- **Caveat on Foreground Relighting:** Because `_relight_foreground_to_scene` computes `fg_L, fg_a, fg_b` across the *entire* person mask (`:496-498`), moving a bright object or dark shirt into/out of frame changes `fg_L` and causes the user's *face* brightness/colour to shift even on a static custom image.
- **Background Blur (`BROKEN`):** Because the background is the live webcam image, the webcam's auto-exposure / auto-white-balance shifts the blurred background brightness and colour whenever the user leans in or moves.

#### Q12. Does the mask flicker when still, or leave a trail when moving? — `PARTIALLY WORKING / BROKEN`
- **Still (`PARTIALLY WORKING`):** The `0.68 / 0.32` temporal EMA (`background_engine.py:394-396`) reduces single-frame mask jitter when stationary. *(Real webcam flickering on noisy low-light feeds is `NOT TESTED` without recorded clips.)*
- **Moving (`BROKEN`):** Because the EMA weight (`0.32`) is fixed and not motion-adaptive, fast movement produces **two simultaneous artifacts** (clearly visible in `docs/background_review_evidence/normal_view.png` and `mask_720p.png`):
  1. A **32% trailing ghost** behind the person leaking the real room for 2–4 frames.
  2. A **32% translucent leading edge** on the moving side of the person's face/shoulder where the custom background bleeds *through* the user.

#### Q13. Is the background mirrored wrongly in the virtual camera output? — `BROKEN`
- `models.py:67` sets `mirror_camera: bool = True` by default.
- `camera_worker.py:473-474` flips the raw camera frame horizontally **before** `bg_engine.apply()` and **before** `virtual_cam.submit_rgb()`.
- `bg_engine.apply()` composites the **un-mirrored** custom image/video (e.g., readable `"STUDIO LIVE"` logo) behind the **mirrored** user, and sends that single stream to BOTH local preview AND `OBSVirtualCamOutput` (`camera_worker.py:383`).
- **Result in real calls:**
  - **What remote participants see (Zoom / Discord / Teams / Meet):** The **person is mirrored** (text on their shirt/whiteboard is backwards, raised right hand appears on the wrong side), while the custom background text is normal.
  - **What the user sees in Zoom/Meet/Teams self-view** (which mirrors incoming webcam feeds by default): The person looks un-mirrored, **and the custom background logo/text is mirrored backwards**!
  - Local preview mirroring should be applied **only** to the local UI preview widget, never baked into the virtual camera output stream.

---

### SPEED (Question 14)

#### Q14. Per-Step Timing & 720p FPS Matrix — `BROKEN` (Relight & Video fall below 30 FPS)

Measured on this machine (`1280×720`, average of 40 frames after 5-frame warm-up) using real `selfie_segmenter.tflite` inference, real `blaze_face_short_range.tflite` Auto Framing inference, and an active foreground mask (`22.4%` foreground area) so `_relight_foreground_to_scene` actually runs its full path (avoiding the `< 3%` empty-mask early exit at `background_engine.py:486-487`).

##### Per-Step Breakdown (1280×720)

| Pipeline Step | File & Lines | Avg Time (ms) | Notes |
|---|---|---:|---|
| Downscale `1280×720 → 320×180` (`INTER_AREA`) | `background_engine.py:583` | **1.35 ms** | Fast |
| MediaPipe `selfie_segmenter.tflite` (`256×144` native) | `background_engine.py:371-378` | **22.52 ms** | Cold/standalone avg (drops to ~10–14 ms once XNNPACK threadpool stays hot in tight loop) |
| Mask refinement (`MORPH_CLOSE` + smoothstep + blur + EMA) | `background_engine.py:384-397` | **0.67 ms** | Runs at `320×180` |
| Mask upscale `320×180 → 1280×720` (`INTER_LINEAR`) | `background_engine.py:591` | **2.31 ms** | Fast, but low quality |
| Blur BG (`low` / `medium` / `strong`) | `background_engine.py:403-413` | **4.06 / 7.42 / 9.37 ms** | Downscaled blur + upscale |
| Custom Video decode (`_get_video_bg`) | `background_engine.py:432-466` | **0.01 ms** (cached) / **~8.1 ms** (decode frame) | Wall-clock paced at video FPS (30 FPS → decodes 1 frame every 33.3 ms) |
| **Foreground Relighting (`_relight_foreground_to_scene`)** | `background_engine.py:467-557` | **65.15 ms** *(standalone)* / **~27–59 ms** *(in-loop)* | **Major bottleneck!** Docstring at `:475` falsely claims `~2 ms @ 720p`. Allocates multiple 720p float32 arrays (`rim_full`, `bg_glow_full`, `wrap_w`, `1.0 - wrap_w`) + 720p `cv2.resize` + `cv2.LUT` + extra 720p `cv2.blendLinear` every frame. |
| Final composite (`cv2.blendLinear` @ 720p) | `background_engine.py:596, 605, 614` | **5.83 ms** | Second 720p blendLinear per frame when Relight is ON |
| Auto Framing (`AutoFramingEngine.apply`, BlazeFace + crop/resize) | `auto_framing_engine.py:290-390` | **8.88 ms** | Runs on detection frames + 720p resize |
| Virtual Cam NV12 conversion (`_rgb_to_nv12_into`) | `virtual_camera.py:144-158` | **2.02 ms** | Runs on dedicated writer thread |

##### Full 720p End-to-End Matrix (Background + Auto Framing, excluding webcam capture, hand tracking & UI preview)

| Mode | Lighting Match | Auto Framing | Avg ms / frame | Achieved FPS | Meets 30 FPS Target? |
|---|---|---|---:|---:|---|
| Blur (Medium) | OFF | OFF | 19.35 ms | **51.7 FPS** | Yes |
| Blur (Medium) | OFF | ON | 26.76 ms | **37.4 FPS** | Yes |
| Blur (Medium) | ON *(ignored in blur)* | OFF | 21.96 ms | **45.5 FPS** | Yes |
| Blur (Medium) | ON *(ignored in blur)* | ON | 28.29 ms | **35.4 FPS** | Yes |
| Custom Image | OFF | OFF | 12.37 ms | **80.9 FPS** | Yes |
| Custom Image | OFF | ON | 17.98 ms | **55.6 FPS** | Yes |
| **Custom Image** | **ON** | **OFF** | **42.40 ms** | **23.6 FPS** | **NO** *(below 24 FPS)* |
| **Custom Image** | **ON** | **ON** | **39.43 ms** | **25.4 FPS** | **NO** |
| Custom Video | OFF | OFF | 20.18 ms | **49.6 FPS** | Yes |
| **Custom Video** | **OFF** | **ON** | **46.82 ms** | **21.4 FPS** | **NO** |
| **Custom Video** | **ON** | **OFF** | **79.60 ms** | **12.6 FPS** | **NO** *(severe)* |
| **Custom Video** | **ON** | **ON** | **47.78 ms** | **20.9 FPS** | **NO** *(severe)* |

> **Important Note:** These numbers are measured *without* concurrent MediaPipe HandLandmarker (`GestureEngine`), webcam MJPG decoding, `QImage.copy()`, or OBS/Zoom/Discord video encoding. Real-world call FPS with Hand Tracking + Video BG + Relight ON will be even lower than **12.6–20.9 FPS**. Notice also that `relight_foreground=True` is **ON by default** (`background_engine.py:100`), so every user who selects a Custom Image or Custom Video immediately hits the 23.6 / 12.6 FPS penalty.

---

## Prioritized Issue Table

| # | Issue | Severity | Evidence (File, Line, Output) | Effect on the User | Suggested Fix |
|---:|---|---|---|---|---|
| 1 | **Fail-open real-room privacy leaks on model/runtime/video failure** | **Critical** | `background_engine.py:585-588, 602-603, 611-612`; `invisibility_engine.py:200-208` (`np.ones`); `camera_worker.py:374-378` (`except Exception: pass`). Verified: `Q4A_MODEL_FAIL_LEAKS_REAL_ROOM=True`, `Q4B_INVISIBILITY_FALLBACK_MASK_MIN_MAX=(1.00, 1.00)`. | If the AI model fails to load, throws a runtime error, or a video frame fails to decode, the user's **unmasked real room is immediately broadcast live** to Zoom/Discord/Teams without consent. | **Fail closed** whenever background privacy mode (`blur`/`image`/`video`/`remove`) is active: fall back to the selected static background / heavy full-frame blur / solid privacy slate + clear UI warning; never transmit raw `rgb_frame` or `np.ones` mask. |
| 2 | **Unconditional EMA leaks 32% of real room during fast movement & ghosts moving body** | **Critical** | `background_engine.py:394-396` (`refined * 0.68 + prev * 0.32`). Verified empirically (`Q4C_FAST_MOVE_GHOST_PX=(23,78,101)` vs BG `(25,30,45)` and room `(20,180,220)`) and visually in `normal_view.png` & `mask_720p.png`. | Standing up, leaning aside, or waving reveals a translucent silhouette of the user's real room behind them for 2–4 frames and makes the user's moving face/hands semi-transparent. | Make temporal smoothing **motion-adaptive**: compute `diff = abs(refined - prev_mask)`, drop EMA weight to `0.0` where `diff > 0.25` (fast motion) and only smooth low-delta edge pixels (`diff < 0.15`). |
| 3 | **Background & person mirrored inconsistently in Virtual Camera** | **High** | `models.py:67` (`mirror_camera=True`), `camera_worker.py:473-474` flips raw camera before `bg_engine.apply` (`:375`) and `virtual_cam.submit_rgb` (`:383`). | Remote meeting participants see a mirrored person (backwards shirt/whiteboard text); user's own self-view in Zoom/Teams/Meet flips the stream again, making custom background logos/text backwards. | Never bake `mirror_camera` into the shared pipeline before compositing and Virtual Camera. Keep the processing + Virtual Camera pipeline **un-mirrored**, and apply `mirror_camera` **only** when rendering the local UI preview. |
| 4 | **Foreground relighting causes severe 720p FPS drop (12.6–25.4 FPS) and is ON by default** | **High** | `background_engine.py:100, 467-557`. Measured: `relight_fg_720p = 65.15 ms` standalone; `image + Relight ON = 23.6–25.4 FPS`; `video + Relight ON = 12.6–20.9 FPS`. Docstring at `:475` falsely claims `~2 ms`. | Video becomes choppy/laggy in Zoom/Discord as soon as the user picks a Custom Image or Custom Video, even before turning on Auto Framing or Hand Tracking. | Pre-allocate reusable buffers; eliminate full-res `wrap_w`/`1-wrap_w` float32 allocations and the duplicate 720p `cv2.blendLinear`; fold rim-wrap into a single compositing pass or resize/cache `bg_small` once for static images; optionally gate relight analysis to every 2nd–3rd frame. |
| 5 | **Low-res `256×144` mask stretched 5× via bilinear interpolation with no edge refinement or colour decontamination** | **High** | `selfie_segmenter.tflite` output `[1, 144, 256, 1]`; `background_engine.py:386-391, 581-591, 596, 605`. Visible in `edge_closeup_4x.png`. | Blurry ~20 px cutout edges, clipped wispy hair/fingers/glasses, and a visible old-room colour halo around shoulders and hair on contrasting backgrounds. | Replace `INTER_LINEAR` upscaling with a fast **guided filter** (using 720p luma guide) or upgrade to a higher-resolution matte model (e.g., MODNet / RVM / MediaPipe multiclass hair+body), and add fast foreground colour decontamination along the `0.05 < α < 0.95` boundary band. |
| 6 | **Background & relighting settings lost on both app restart AND camera restart (UI desync)** | **High** | `models.py:63-106` (no background fields); `main_window.py:468-508` creates fresh `CameraWorker`/`BackgroundReplacementEngine` without re-applying `BackgroundStudioView` state. | User loses their chosen background and lighting strength every time they restart GestureVoice or toggle/switch cameras; UI shows old slider/checkbox values that no longer match the engine. | Persist `bg_mode`, `bg_blur_strength`, `bg_source_path`, `bg_remove_color`, `bg_relight_enabled`, and `bg_relight_strength` in `AppSettings` (`models.py` + `settings_store.py`) and re-apply them inside `MainWindow._start_camera()`. |
| 7 | **Stale `_relight_ema` bleeds old scene lighting after switching backgrounds** | **Medium** | `background_engine.py:220-314` never resets `self._relight_ema`. Verified empirically: warm EMA `(3.55, 11.0, 18.0, 0.973)` persisted after switching to cool image. | Switching from a sunset/warm scene to a cool office scene leaves the user's face tinted orange/bright for ~0.5 seconds before slowly fading. | Set `self._relight_ema = None` inside `set_image_background()`, `set_video_background()`, `set_blur()`, `set_remove_background()`, and `reset()`. |
| 8 | **No skin/face protection, no directional lighting, and clothing motion shifts face brightness** | **Medium** | `background_engine.py:496-504, 531-545`: global `cv2.LUT` on full mask; scalar `bg_L/a/b`; no face/skin mask despite `:477` comment. | Eyes, teeth, hair, and skin all receive the same tint; wearing a dark vs bright shirt changes face exposure; bright side-lit backgrounds look flat on the user's face. | Reuse existing BlazeFace box from `AutoFramingEngine` (or fast YCrCb skin mask) to weight skin-tone protection and measure `fg_L/a/b` primarily on the face rather than clothing; estimate left/right horizontal luminance gradient from `bg_small` for subtle directional key shading. |
| 9 | **No sharpness or camera noise matching between foreground and replacement background** | **Low** | Not implemented anywhere in `background_engine.py`. | Crisp high-res stock photos/videos look pasted behind a slightly softer, grainier 720p webcam person ("green-screen sticker" look). | Add optional subtle background micro-softening (matched to foreground Laplacian variance) and lightweight luma noise matching for Custom Image/Video modes. |
| 10 | **Existing automated test suite misses all critical privacy, EMA-reset, persistence, and real-mask relight speed regressions** | **Medium** | `tests/test_ai_background_replacement.py:1-401`: uses synthetic frames where MediaPipe returns near-empty masks (bypassing `_relight_foreground_to_scene` at `:486-487`), does not assert fail-closed privacy, does not test EMA reset on switch, and has no real-clip regression tests. | CI/tests report green even when real-room privacy leaks, 12.6 FPS relight bottlenecks, and EMA bleed bugs are present. | Add unit tests for fail-closed model failure, motion-adaptive EMA leak bounds, `_relight_ema` reset on BG switch, settings persistence across restart, and real-mask relight FPS budgets. |

---

## Evidence Images & Recommended Clips to Record

Because `tests/clips/` does not exist in the repository, **real-person visual quality is `NOT TESTED`**.  
To still provide verifiable visual proof of the exact algorithmic bugs in `background_engine.py`, three **synthetic 720p diagnostic images** were generated through the live `BackgroundReplacementEngine.apply()` pipeline (teal real room `(40, 175, 195)` → dark warm custom image with `"STUDIO LIVE"` text, Relight ON at 65%, single-frame horizontal movement):

1. **Normal View (Synthetic Diagnostic):** [normal_view.png](file:///C:/Users/HP/OneDrive/Desktop/Github/Gesture-AI/docs/background_review_evidence/normal_view.png) — Shows the 32% teal real-room ghost trailing behind the left side of the person, the 32% translucent split on the moving right side of the face/shoulder, and the teal edge halo.
2. **Edge Close-Up (3× Zoom, Synthetic Diagnostic):** [edge_closeup_4x.png](file:///C:/Users/HP/OneDrive/Desktop/Github/Gesture-AI/docs/background_review_evidence/edge_closeup_4x.png) — Shows the ~20 px blurred boundary from `320×180 → 720p` bilinear upscaling, clipped fine hair strands, and un-decontaminated teal room colour fringe.
3. **Upscaled 720p Mask (Synthetic Diagnostic):** [mask_720p.png](file:///C:/Users/HP/OneDrive/Desktop/Github/Gesture-AI/docs/background_review_evidence/mask_720p.png) — Visualizes the exact `fg_full` alpha mask: pure white (`1.0`) overlap, red-tinted (`0.05–0.55`) real-room leak zone behind the person (`0.32`), and mid-gray (`0.68`) semi-transparent leading edge.

### Clips to Record in `tests/clips/` for Real-World Visual Verification
Record 5–10 second **1280×720 @ 30 FPS `.mp4`** webcam clips (un-processed raw camera feed) and place them in `tests/clips/`:
1. `01_still_hair_glasses_headphones.mp4` — Sitting still wearing glasses and headphones, with a visible office chair headrest and textured room behind you (tests Q1, Q2, Q3, Q12 stillness).
2. `02_fast_wave_and_lean_out.mp4` — Wave hand quickly across the frame, lean far left/right, and briefly stand up/step out of frame (tests Q4 fast-motion privacy leak & Q12 ghost trail).
3. `03_bright_backlit_window.mp4` — Bright window or lamp behind your head/shoulders (tests Q3 bright colour halo & Q5 highlight clipping).
4. `04_dim_low_light_webcam.mp4` — Dim indoor room with visible webcam ISO grain (tests Q7 noise/sharpness mismatch & Q12 low-light mask flicker).
5. `05_warm_vs_cool_lighting_switch.mp4` — Normal talking clip used to test switching between warm sunset and cool daylight custom images/videos (tests Q5 skin tones, Q6 direction, Q8 EMA bleed).
6. `06_clothing_brightness_change.mp4` — Hold a white notebook or dark jacket in front of your chest (tests Q11 foreground brightness stability).
7. `07_text_mirror_check.mp4` — Hold up a piece of paper with clear text (e.g., `"TEST 123"`) alongside a custom background with a logo (tests Q13 virtual camera mirroring in Zoom/Discord/OBS).

---

## What Works Well

- **Clean Pipeline Ordering (`camera_worker.py:356-383`):** Auto Framing runs *before* Background Replacement, so custom image/video backgrounds remain steady and do not pan/zoom when the user moves.
- **Clean Output Isolation:** Virtual Camera (`virtual_camera.py`) and Clean Stream Pop-Out receive `display_rgb` with zero UI buttons, FPS counters, or hand skeletons baked in.
- **Shared Segmenter & Mutual Exclusion:** `BackgroundReplacementEngine` cleanly yields to `InvisibilityEngine` when Invisible Mode is active (`camera_worker.py:369-372`) and shares the single MediaPipe segmenter instance instead of loading a duplicate model.
- **Zero Background Pixel Drift in Custom Image/Video:** Unmasked background pixels (`fg_full == 0`) remain bit-identical (`0` diff) to the source image/video frame.
- **Wall-Clock Paced Video Playback:** `_get_video_bg()` (`background_engine.py:432-466`) paces video decoding to the video's native FPS, avoiding redundant frame decodes when camera FPS exceeds video FPS.
- **Decoupled Virtual Camera Writer:** `OBSVirtualCamOutput` converts RGB→NV12 (`~2.0 ms`) on a bounded 1-slot writer thread (`virtual_camera.py:144-158`), preventing slow consumers from blocking the main camera loop.

---

## What Was NOT TESTED

- **Real-person visual quality** on actual webcam footage (hair wisps, fingers, glasses frames, headphones, chair backs, real skin tones, low-light mask flicker) — **blocked by missing `tests/clips/`**.
- **Live external app reception** (Zoom, Discord, Google Meet, Microsoft Teams, OBS Studio) — not launched during this read-only review.
- **Real physical webcam AE/AWB interaction** and concurrent CPU load with real webcam MJPG capture + active 2-hand MediaPipe HandLandmarker + live Virtual Camera consumer.
- **Codec edge cases** for exotic `.mov`/HEVC/VP9/AV1 custom background videos.

---

## Overall Verdict

**Not ready for commercial release in privacy-sensitive calls.** While the pipeline architecture (Auto Framing → Background Replacement → clean Virtual Camera) is well-structured, **two Critical privacy bugs** (fail-open real-room exposure on failure and 32% real-room ghosting during fast motion), **mirrored Virtual Camera output**, **lost settings on restart**, and **12.6–25.4 FPS performance with default-ON relighting** must be fixed and verified against real recorded clips in `tests/clips/` before shipping.
