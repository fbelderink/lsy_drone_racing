# AC-MPC race policies with opponent networks

Two-drone races on `multi_real_track.toml` (branch `test/ac-mpc-opp-nets`, December 2026). Four
race policies were trained from the single-drone AC-MPC policy `ac_mpc_input64`. They differ only
in the network that reads the other drone (width 32): an **MLP** layer (no memory), a plain
**RNN**, a **GRU** and an **LSTM**. They are compared with each other and with the reference
controllers.

| Name | Controller | Checkpoint (`lsy_drone_racing/control/assets/`) |
|---|---|---|
| MLP, RNN, GRU, LSTM | `attitude_ac_mpc_lstm_multi.py` | `ac_mpc_opp/<kind>/best` |
| LSTM-16 | `attitude_ac_mpc_lstm_multi.py` | `ac_mpc_lstm` (run 1: LSTM width 16, from T2) |
| T2 | `attitude_ac_mpc_multi.py` | `ac_mpc` (single-drone AC-MPC, ignores the other drone) |
| Slow 85 % | `attitude_ac_mpc_multi.py` | `ac_mpc_slow/cap0.85` (T2 with the thrust capped at 85 %) |
| MPCC++ | `attitude_mppi_mpcc_pp_spline_tuned_multi.py` | – (MPPI, ignores the other drone) |

Select a checkpoint with `AC_MPC_LSTM_CHECKPOINT=<dir>` (race policies) or
`AC_MPC_CHECKPOINT=<dir>` (T2 and the slow opponents).

## Training

- **Phase 1** (0.5 h): against a drone hovering between the start and the next gate; the
  layers copied from `ac_mpc_input64` stay frozen for 10 min. The opponent layers start at
  zero, so every policy starts out flying exactly like `ac_mpc_input64`.
- **Phase 2** (5 h): self-play 45 %, slow opponents 45 % (T2 fine-tuned 1 h with the thrust
  capped at 75/80/85/90/95 %, one drawn per race), hover 10 %. Start positions are swapped in
  half of the races.
- **Race rewards:** crash −15; a gate pass pays 15 when it takes the lead, 10 when staying
  ahead, 5 when behind or level, 10 when racing alone; +10 when the opponent crashes and the
  drone survives.
- `best` = phase 2's best checkpoint by win rate in the training evaluation, then finish rate;
  `last` = the end of phase 2; `phase1` = phase 1's best.

## How the drones race each other

Seeds 300–499, each pair raced from both start sides: 400 races per pair, 200 per self-play
race, 12,800 races in total. A drone **wins** when it finishes and the other drone has not
finished before it. Both drones can lose (both crash).

![Win and collision matrices](figures/race_overview.png)

| row beats column | MLP | RNN | GRU | LSTM | LSTM-16 | T2 | Slow 85 % | MPCC++ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **MLP** | self, fin 82% | 32% | 40% | 36% | 38% | 5% | 32% | 4% |
| **RNN** | 42% | self, fin 60% | 34% | 42% | 32% | 6% | 26% | 5% |
| **GRU** | 42% | 18% | self, fin 73% | 37% | 35% | 1% | 7% | 4% |
| **LSTM** | 44% | 27% | 31% | self, fin 73% | 38% | 9% | 32% | 4% |
| **LSTM-16** | 46% | 27% | 44% | 39% | self, fin 81% | 2% | 5% | 7% |
| **T2** | 42% | 25% | 38% | 46% | 39% | self, fin 2% | 6% | 10% |
| **Slow 85 %** | 23% | 12% | 10% | 14% | 14% | 0% | self, fin 10% | 8% |
| **MPCC++** | 20% | 14% | 8% | 8% | 5% | 2% | 2% | self, fin 3% |

Diagonal: self-play, share of the drones that finished.

![Win share by start side](figures/race_start_side.png)

Findings:

- **Collisions decide most races.** T2, the 85 % slow opponent and MPCC++ ignore the other
  drone; races involving them end in a collision 45–98 % of the time. Two T2s finish only 2 % of
  their self-play races; the new policies finish 60–82 % of theirs.
- **The start side decides most of the rest.** In self-play, every controller laps 0.3–1.4 s
  faster from side 1 (drone 1) than from side 0 (LSTM-16: 15.71 s vs 16.14 s). When both drones
  finish, side 1 usually wins. MPCC++ is the exception: it collides less when it starts
  on side 0.
- **The new policies learned to beat the slow opponent:** MLP and LSTM win 32 % of their races
  against it, LSTM-16 5 %. They do not beat T2 (1–9 %) or MPCC++ (4–5 %): they lap ~16.5 s from
  side 0 and ~16.0 s from side 1, slower than T2 (15.8 s), and collide when T2 starts on side 0.
- **Among the four**, the MLP, RNN and LSTM win about equally often over all seven opponents
  (27 % of their races), the GRU less (21 %). The RNN beats the other new policies most often
  (34–42 %), although its `best` checkpoint is an early one (update 104 of 345), but it
  finishes the fewest self-play races (60 %) and collides most (up to 48 %, against the GRU).

## Training curves

Evaluation during training: win rate, finish rate and lap time. Circles mark the saved `best`
checkpoints. The win rate stays at 0.10–0.15 in phase 2 while the finish rate keeps rising, so
choosing `best` by win rate picked checkpoints largely by noise.

![Training evaluation](figures/race_eval.png)

![Training metrics](figures/race_training.png)

Win and collision rates against each opponent type during phase 2:

![Per-role rates](figures/race_roles.png)

Win rate against each slow opponent: the policies mostly learned to beat the 75 % and 80 % ones.

![Wins against each slow opponent](figures/race_slow_wins.png)

## Slow opponents

T2 fine-tuned for 1 h with the thrust capped at k × 0.8 N; the MPC's first stage knows the cap.
Alone on `real_track.toml`, seeds 300–499:

| Thrust cap | 75 % | 80 % | 85 % | 90 % | 95 % | T2 (none) |
|---|---:|---:|---:|---:|---:|---:|
| Finished | 193/200 | 196/200 | 195/200 | 198/200 | 198/200 | 197/200 |
| Lap time | 19.63 s | 18.11 s | 17.31 s | 16.33 s | 15.93 s | 15.80 s |

The saved checkpoints for 90 % and 95 % are from the first evaluation: plain T2 with the cap
already finished every lap there, so they are barely fine-tuned.

![Slow-opponent fine-tuning](figures/slow_eval.png)

## All matchups

<details>
<summary>Per matchup: finishes, mean lap time of the finished laps, wins and collisions
(200 races each)</summary>

| drone 0 | drone 1 | races | d0 finished | d0 lap (s) | d1 finished | d1 lap (s) | d0 wins | d1 wins | collisions |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MLP | MLP | 200 | 169 | 16.65 | 161 | 16.12 | 26 | 156 | 15 |
| MLP | RNN | 200 | 152 | 16.64 | 150 | 16.14 | 29 | 140 | 30 |
| MLP | GRU | 200 | 143 | 16.77 | 154 | 15.93 | 17 | 149 | 32 |
| MLP | LSTM | 200 | 155 | 16.66 | 153 | 16.03 | 24 | 149 | 25 |
| MLP | LSTM-16 | 200 | 161 | 16.64 | 161 | 15.78 | 23 | 158 | 17 |
| MLP | T2 | 200 | 138 | 16.71 | 161 | 15.82 | 3 | 161 | 35 |
| MLP | Slow 85 % | 200 | 99 | 16.73 | 105 | 17.14 | 37 | 76 | 87 |
| MLP | MPCC++ | 200 | 2 | 16.24 | 14 | 21.00 | 2 | 12 | 186 |
| RNN | MLP | 200 | 117 | 16.70 | 108 | 16.19 | 29 | 98 | 72 |
| RNN | RNN | 200 | 118 | 16.55 | 120 | 16.25 | 39 | 93 | 67 |
| RNN | GRU | 200 | 54 | 16.89 | 51 | 15.96 | 13 | 46 | 141 |
| RNN | LSTM | 200 | 142 | 16.45 | 101 | 16.22 | 76 | 74 | 48 |
| RNN | LSTM-16 | 200 | 77 | 16.81 | 67 | 15.58 | 15 | 67 | 118 |
| RNN | T2 | 200 | 81 | 16.90 | 88 | 15.77 | 2 | 87 | 110 |
| RNN | Slow 85 % | 200 | 40 | 16.98 | 43 | 17.18 | 12 | 35 | 151 |
| RNN | MPCC++ | 200 | 4 | 16.55 | 33 | 20.87 | 4 | 29 | 166 |
| GRU | MLP | 200 | 155 | 16.51 | 146 | 16.03 | 17 | 144 | 38 |
| GRU | RNN | 200 | 143 | 16.51 | 132 | 16.10 | 25 | 122 | 50 |
| GRU | GRU | 200 | 150 | 16.45 | 142 | 15.84 | 20 | 134 | 45 |
| GRU | LSTM | 200 | 158 | 16.38 | 113 | 15.91 | 49 | 110 | 37 |
| GRU | LSTM-16 | 200 | 172 | 16.41 | 157 | 15.68 | 20 | 157 | 21 |
| GRU | T2 | 200 | 146 | 16.46 | 149 | 15.76 | 3 | 148 | 47 |
| GRU | Slow 85 % | 200 | 49 | 16.74 | 44 | 16.95 | 13 | 39 | 147 |
| GRU | MPCC++ | 200 | 0 | – | 1 | 20.64 | 0 | 1 | 199 |
| LSTM | MLP | 200 | 149 | 16.43 | 127 | 16.04 | 29 | 122 | 49 |
| LSTM | RNN | 200 | 119 | 16.46 | 110 | 16.16 | 35 | 92 | 73 |
| LSTM | GRU | 200 | 109 | 16.56 | 102 | 15.83 | 13 | 100 | 87 |
| LSTM | LSTM | 200 | 148 | 16.44 | 143 | 15.88 | 16 | 138 | 46 |
| LSTM | LSTM-16 | 200 | 154 | 16.42 | 135 | 15.66 | 26 | 133 | 40 |
| LSTM | T2 | 200 | 135 | 16.51 | 140 | 15.74 | 6 | 137 | 57 |
| LSTM | Slow 85 % | 200 | 43 | 16.68 | 41 | 16.79 | 13 | 36 | 151 |
| LSTM | MPCC++ | 200 | 0 | – | 6 | 20.77 | 0 | 6 | 194 |
| LSTM-16 | MLP | 200 | 155 | 16.19 | 134 | 15.95 | 28 | 129 | 41 |
| LSTM-16 | RNN | 200 | 151 | 16.23 | 128 | 16.11 | 42 | 113 | 45 |
| LSTM-16 | GRU | 200 | 139 | 16.18 | 128 | 15.83 | 20 | 121 | 59 |
| LSTM-16 | LSTM | 200 | 145 | 16.20 | 131 | 15.88 | 23 | 127 | 47 |
| LSTM-16 | LSTM-16 | 200 | 169 | 16.14 | 156 | 15.71 | 24 | 152 | 23 |
| LSTM-16 | T2 | 200 | 156 | 16.21 | 154 | 15.74 | 6 | 152 | 42 |
| LSTM-16 | Slow 85 % | 200 | 40 | 16.62 | 52 | 17.19 | 11 | 47 | 140 |
| LSTM-16 | MPCC++ | 200 | 0 | – | 4 | 20.55 | 0 | 4 | 196 |
| T2 | MLP | 200 | 23 | 16.49 | 18 | 15.98 | 6 | 17 | 177 |
| T2 | RNN | 200 | 35 | 16.43 | 26 | 15.89 | 12 | 23 | 165 |
| T2 | GRU | 200 | 5 | 15.46 | 5 | 16.26 | 4 | 1 | 195 |
| T2 | LSTM | 200 | 75 | 15.88 | 72 | 16.30 | 46 | 31 | 123 |
| T2 | LSTM-16 | 200 | 6 | 15.54 | 5 | 16.04 | 5 | 1 | 194 |
| T2 | T2 | 200 | 4 | 16.28 | 3 | 15.67 | 2 | 2 | 196 |
| T2 | Slow 85 % | 200 | 6 | 15.81 | 2 | 18.77 | 6 | 1 | 193 |
| T2 | MPCC++ | 200 | 15 | 15.38 | 18 | 20.83 | 15 | 3 | 182 |
| Slow 85 % | MLP | 200 | 105 | 17.64 | 92 | 16.22 | 16 | 92 | 92 |
| Slow 85 % | RNN | 200 | 101 | 17.69 | 91 | 16.15 | 11 | 91 | 97 |
| Slow 85 % | GRU | 200 | 17 | 18.07 | 15 | 16.09 | 3 | 15 | 182 |
| Slow 85 % | LSTM | 200 | 131 | 17.45 | 117 | 16.02 | 18 | 117 | 65 |
| Slow 85 % | LSTM-16 | 200 | 18 | 18.17 | 8 | 15.68 | 10 | 8 | 181 |
| Slow 85 % | T2 | 200 | 19 | 18.01 | 19 | 15.88 | 1 | 19 | 180 |
| Slow 85 % | Slow 85 % | 200 | 22 | 18.16 | 17 | 16.80 | 5 | 17 | 178 |
| Slow 85 % | MPCC++ | 200 | 8 | 17.06 | 8 | 20.74 | 8 | 2 | 190 |
| MPCC++ | MLP | 200 | 79 | 20.93 | 12 | 16.27 | 67 | 12 | 121 |
| MPCC++ | RNN | 200 | 42 | 20.85 | 16 | 16.46 | 27 | 16 | 157 |
| MPCC++ | GRU | 200 | 45 | 20.97 | 16 | 15.75 | 30 | 16 | 154 |
| MPCC++ | LSTM | 200 | 39 | 21.15 | 15 | 15.91 | 26 | 15 | 159 |
| MPCC++ | LSTM-16 | 200 | 41 | 21.04 | 28 | 15.63 | 15 | 28 | 157 |
| MPCC++ | T2 | 200 | 27 | 21.04 | 25 | 15.73 | 4 | 25 | 171 |
| MPCC++ | Slow 85 % | 200 | 25 | 20.72 | 23 | 17.22 | 6 | 23 | 171 |
| MPCC++ | MPCC++ | 200 | 6 | 21.58 | 6 | 20.83 | 0 | 6 | 194 |

</details>
