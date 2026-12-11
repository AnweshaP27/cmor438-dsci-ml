# Data

## `aist_features.csv`

One row per dance sequence (1,363 rows), with 8 label columns and 26 movement features computed from 3D motion capture.

### Source and license

- **AIST++ Dance Motion Dataset**, Google Research.
  Li, R., Yang, S., Ross, D. A., & Kanazawa, A. (2021). *AI Choreographer: Music Conditioned 3D Dance Generation with AIST++*. ICCV 2021.
  https://google.github.io/aistplusplus_dataset/
- AIST++ is built on the **AIST Dance Video Database**.
  Tsuchida, S., Fukayama, S., Hamasaki, M., & Goto, M. (2019). *AIST Dance Video Database: Multi-genre, Multi-dancer, and Multi-camera Database for Dance Information Processing*. ISMIR 2019.
  https://aistdancedb.ongaaccel.jp/

The AIST++ annotations are licensed by Google LLC under **CC BY 4.0** (https://creativecommons.org/licenses/by/4.0/). `aist_features.csv` is a derived work: it contains summary statistics computed from the `keypoints3d` annotations, not the original keypoints. No video, image or audio data from the AIST Dance Video Database are included or used.

### How to rebuild it

```bash
uv run python scripts/build_features.py
```

The script downloads `keypoints3d.zip` (about 830 MB) and `ignore_list.txt` from the official AIST++ v1.0 GitHub release into `data/raw/` (git-ignored), removes the sequences on the official ignore list (sequences with poor 3D reconstruction), and writes `data/aist_features.csv`. Running it again reproduces the committed file.

### Processing details

- Input: `keypoints3d_optim` arrays, shape `(n_frames, 17, 3)`, COCO joint order, centimeters, y axis up, 60 frames per second.
- Velocities, accelerations and jerk are computed with central finite differences (`numpy.gradient`) and converted to meters.
- The **pelvis** is the midpoint of the two hip joints; the **neck** is the midpoint of the shoulders.
- The tempo (`bpm`) of each music track is taken from the AIST Dance Video Database documentation: tracks `m??0` to `m??5` are 80 to 130 BPM in steps of 10, except House (`mHO0` to `mHO5`), which is 110 to 135 BPM in steps of 5.

### Codebook

**Labels and identifiers**

| column | description |
|---|---|
| `seq_id` | AIST++ sequence name, e.g. `gBR_sBM_cAll_d04_mBR0_ch01` |
| `genre` | genre code (`gBR`, `gPO`, `gLO`, `gMH`, `gLH`, `gHO`, `gWA`, `gKR`, `gJS`, `gJB`) |
| `genre_name` | Break, Pop, Lock, Middle Hip-hop, LA Hip-hop, House, Waack, Krump, Street Jazz, Ballet Jazz |
| `situation` | `basic` (short repeated fundamental step) or `advanced` (longer routine) |
| `dancer` | anonymous dancer code `d01` to `d30` (3 dancers per genre, each dancer in one genre) |
| `music_id` | AIST music track ID |
| `bpm` | tempo of the music track |
| `choreo` | choreography ID within the genre |

**Movement features** (units in brackets)

| column | description |
|---|---|
| `duration_s` | sequence length [s] |
| `pelvis_speed_mean` | mean pelvis speed [m/s] |
| `head_speed_mean` | mean nose speed [m/s] |
| `wrist_speed_mean`, `wrist_speed_p95` | mean and 95th percentile of the average wrist speed [m/s] |
| `ankle_speed_mean`, `ankle_speed_p95` | same for the ankles [m/s] |
| `wrist_accel_mean`, `ankle_accel_mean` | mean acceleration magnitude [m/s²] |
| `wrist_log_jerk` | log10 of mean wrist jerk magnitude [log10 m/s³] |
| `pelvis_vert_range` | 95th minus 5th percentile of pelvis height [m] |
| `pelvis_vert_sd` | standard deviation of pelvis height [m] |
| `crouch_ratio` | 1 - (5th percentile / median) of pelvis height above the lowest ankle position; higher = gets lower |
| `travel_m_per_s` | horizontal pelvis path length divided by duration [m/s] |
| `floor_area_m2` | product of the 5-95% ranges of pelvis x and z position [m²] |
| `arm_extension_mean` | mean wrist-shoulder distance divided by arm length (1 = straight arm) |
| `hands_above_head_frac` | fraction of frames with either wrist above the nose |
| `trunk_lean_mean_deg`, `trunk_lean_sd_deg` | mean and SD of the angle between the pelvis-to-neck vector and vertical [deg] |
| `turn_rate_deg_s` | total absolute rotation of the hip line about the vertical axis per second [deg/s] |
| `lr_wrist_speed_corr` | correlation between left and right wrist speed over time |
| `lr_speed_asym` | abs(L - R) / (L + R) of summed mean wrist and ankle speeds |
| `bounce_freq_hz` | peak frequency of vertical pelvis velocity between 0.5 and 4 Hz (Hann-windowed FFT) [Hz] |
| `bounce_power_share` | share of the 0.5 to 4 Hz power within ±0.1 Hz of that peak (rhythmic regularity) |
| `beat_band_freq_hz` | same peak search restricted to 1.25 to 2.35 Hz, the tempo range of the AIST music [Hz] |
| `stillness_frac` | fraction of frames where the mean speed over all joints is below 0.25 m/s |

### Known issues

- Reconstruction noise affects higher derivatives the most (acceleration, and especially jerk).
- Basic choreographies are repeated by the same dancer at several tempos, so rows are not independent. Analyses in `examples/` split data by dancer.
- The 30 dancers are professionals recorded in a single studio; they are not a random sample of dancers.
