# BTP Final — Vedic Mathematics in Electrical Engineering
## Complete technical summary of what we have built, how it works, and what we measure

**Authors:** Anshul Gupta (22115023), Arpan Mahanty (22115030), Aryan Singh (22115033), Deeptanshu Rai (21115047)
**Supervisor:** Prof. R.S. Anand, Department of Electrical Engineering, IIT Roorkee
**Project directory:** `~/vedic/fft_final/`
**Date:** April 2026

---

## Table of contents

1. [One-paragraph executive summary](#1-one-paragraph-executive-summary)
2. [Three-semester project trajectory](#2-three-semester-project-trajectory)
3. [The Urdhva-Tiryagbhyam sutra and the leaf cells](#3-the-urdhva-tiryagbhyam-sutra-and-the-leaf-cells)
4. [The 2×2 Vedic multiplier](#4-the-22-vedic-multiplier)
5. [Hierarchical Vedic multipliers (4×4, 8×8)](#5-hierarchical-vedic-multipliers-44-88)
6. [Complex multiplication using four Vedic blocks](#6-complex-multiplication-using-four-vedic-blocks)
7. [The radix-2 DIT FFT butterfly](#7-the-radix-2-dit-fft-butterfly)
8. [N-point FFT signal-flow graph](#8-n-point-fft-signal-flow-graph)
9. [The 8-point FFT and twiddle factor ROM](#9-the-8-point-fft-and-twiddle-factor-rom)
10. [Adiabatic logic and energy recovery](#10-adiabatic-logic-and-energy-recovery)
11. [SPICE Level-1 MOSFET model](#11-spice-level-1-mosfet-model)
12. [Power simulator: methodology](#12-power-simulator-methodology)
13. [Power simulator: parameters](#13-power-simulator-parameters)
14. [Per-cell simulated results](#14-per-cell-simulated-results)
15. [Per-butterfly composition](#15-per-butterfly-composition)
16. [N-point FFT power and area scaling](#16-n-point-fft-power-and-area-scaling)
17. [Vedic vs Booth latency](#17-vedic-vs-booth-latency)
18. [End-to-end FFT verification against numpy.fft](#18-end-to-end-fft-verification-against-numpyfft)
19. [Verilog implementation](#19-verilog-implementation)
20. [Streamlit visualization software](#20-streamlit-visualization-software)
21. [File-by-file inventory](#21-file-by-file-inventory)
22. [Key equations summary](#22-key-equations-summary)
23. [Headline result table](#23-headline-result-table)
24. [Modelling scope and limitations](#24-modelling-scope-and-limitations)

---

## 1. One-paragraph executive summary

We extended the 22-transistor 2×2 Vedic multiplier developed in the
Semester 2 mid-evaluation into a complete radix-2 decimation-in-time
Fast Fourier Transform data path. The standard identity
$(a+jb)(c+jd) = (ac-bd) + j(ad+bc)$ factors a complex multiplication into
four real multiplications, and each real multiplication is one Vedic 2×2
block — so a single FFT butterfly is exactly four Vedic 2×2 multipliers
plus six 4-bit ripple adders, totalling 376 transistors. An $N$-point
FFT is then $\frac{N}{2}\log_2 N$ butterflies wired up in the standard
radix-2 signal-flow graph. We wrote a transistor-level Python power
simulator that drives every gate with random clocked inputs, counts
switching events on every internal node, and integrates dynamic +
short-circuit + leakage energy under a DC supply, and V·I through R·C
under a sinusoidal adiabatic supply. The simulator gives 8.84 µW per
butterfly under conventional CMOS, 0.028 µW under the adiabatic
supply (99.7 % saving), 33 % per-stage latency advantage over Booth,
and the algorithmic output matches `numpy.fft.fft` end-to-end for
$N \le 256$. Structural Verilog (`ha.v` → `fft_8.v`) instantiates the
same hierarchy, with 16/16 truth tables passing for 2×2 and 256/256 for
4×4.

---

## 2. Three-semester project trajectory

### Semester 1 — Software platform
We built a web-based FFT system that used Vedic multipliers in software.
The Vedic FFT was 20–40 % faster than the Booth FFT on identical inputs.
The work stalled when we tried to extend the multiplier to complex
numbers, because the four sub-multiplications were difficult to keep
aligned in the straight-through software pipeline.

### Semester 2 mid-evaluation — Hardware leaf cells
We moved the work to the transistor level. Using the
Urdhva-Tiryagbhyam sutra we designed:

- a 3-transistor AND gate (cross-coupled NMOS + grounded PMOS),
- a 5-transistor Half Adder (3T XOR + 2T MUX), and
- a 22-transistor 2×2 Vedic multiplier (4 AND + 2 HA).

A structural Verilog model passed all 16 input combinations. Under a
sinusoidal adiabatic supply the multiplier saved roughly 82 % of the
average power compared with the conventional supply, in line with
literature benchmarks at that time.

### Final phase — FFT extension and own simulator
This phase extends the 2×2 leaf into:

- a complete radix-2 DIT FFT butterfly (376 T per butterfly),
- a fully-parameterised $N$-point FFT scaling from $N=4$ to $N=1024$,
- a transistor-level power simulator that computes every power number
  in this report directly from the gate model, and
- end-to-end verification of the FFT algorithmic output against
  `numpy.fft.fft` for $N \le 256$.

---

## 3. The Urdhva-Tiryagbhyam sutra and the leaf cells

Urdhva-Tiryagbhyam ("vertically and crosswise") is a sutra from Vedic
Mathematics that computes all the partial products of a binary
multiplication **in parallel** rather than serially. For two 2-bit
operands $A = A_1 A_0$ and $B = B_1 B_0$, the four-bit product $P_3 P_2
P_1 P_0$ is found in three parallel steps:

```
Step 1 (vertical LSB) :   P0       = A0 · B0
Step 2 (crosswise)    :   (P1, c1) = HA( A1·B0 ,  A0·B1 )
Step 3 (vertical MSB) :   (P2, P3) = HA( A1·B1 ,  c1   )
```

There is no carry-ripple chain — every partial product is generated
together, then a single half-adder layer combines the cross terms and a
second half-adder combines the most-significant terms.

### 3.1 The 3-transistor AND gate

The AND used at every partial-product position is built from two
cross-coupled NMOS transistors and one PMOS with its gate and source
tied to ground. Standard CMOS AND uses 6 transistors; our optimised
version uses **3 transistors** — a 50 % reduction.

### 3.2 The 5-transistor Half Adder

The Half Adder is a 3-transistor XOR feeding a 2-transistor MUX that
generates the carry. Standard CMOS Half Adder uses 18 transistors; our
optimised version uses **5 transistors** — a 72.2 % reduction.

### 3.3 The 12-transistor Full Adder

Built from two Half Adders + an OR gate: **12 transistors total**. Used
inside the 4-bit ripple adders that surround the multiplier in the
butterfly.

---

## 4. The 2×2 Vedic multiplier

Putting it all together:

```
               4 × AND gates  (4 × 3T = 12T)
             + 2 × Half Adders (2 × 5T = 10T)
             ─────────────────────────────
  Total:       22 transistors
```

Compared with a 60-transistor standard CMOS 2×2 multiplier, this is a
**63.3 % transistor-count reduction**. The Verilog implementation is
in `verilog/vedic_2x2.v`; `tb_vedic.v` checks all 16 input combinations
exhaustively, and all 16 pass.

---

## 5. Hierarchical Vedic multipliers (4×4, 8×8)

A 4×4 multiplier is built recursively from four 2×2 multipliers operating
on the high and low halves of the inputs:

```
LL = a[1:0] × b[1:0]    (low × low)
LH = a[1:0] × b[3:2]    (low × high)
HL = a[3:2] × b[1:0]    (high × low)
HH = a[3:2] × b[3:2]    (high × high)

product = LL + (LH << 2) + (HL << 2) + (HH << 4)
```

Total cost: 4 × 22 T (multipliers) + 3 × 4 × 12 T (4-bit adders) = **189 T**
for a 4×4 multiplier. The same recursion gives an 8×8 multiplier from
four 4×4 blocks. Verilog files: `vedic_4x4.v`. Sample of 256/256 input
combinations of the 4×4 verified by `tb_vedic.v`.

---

## 6. Complex multiplication using four Vedic blocks

The standard identity for complex multiplication factors a complex
multiply into **four real multiplies and two real add/sub stages**:

$$
W \cdot b \;=\; (W_r b_r - W_i b_i) \;+\; j\,(W_r b_i + W_i b_r)
$$

The four real products on the right — $W_r b_r$, $W_i b_i$, $W_r b_i$,
$W_i b_r$ — are independent and can run in parallel. Each is one Vedic
2×2 multiplier. A 4-bit subtractor produces the real part
$W_r b_r - W_i b_i$ and a 4-bit adder produces the imaginary part
$W_r b_i + W_i b_r$.

**Cost of the complex multiplier alone:**
4 × 22 T + 2 × 4 × 12 T = 88 T + 96 T = **184 T**.

This decomposition is the key insight that resolves the complex-number
wall the semester-1 software platform could not cross — at the hardware
level the four real multiplications proceed in parallel and the
synchronisation problem disappears.

Verilog: `verilog/complex_mult.v`.

---

## 7. The radix-2 DIT FFT butterfly

The butterfly takes two complex samples $a$ and $b$ and a twiddle
factor $W$, and produces two complex outputs:

$$
X = a + W\!\cdot\!b \qquad Y = a - W\!\cdot\!b
$$

Inside the butterfly:

1. The complex multiplication $W\!\cdot\!b$ uses one
   `complex_mult` block (= 4 Vedic 2×2 + 2 adders, 184 T).
2. The two complex add/sub stages use **two more 4-bit adders each**
   (4 adders × 4 full-adders × 12 T per FA = 192 T).

```
Per butterfly @ 4-bit data:
   4 × Vedic 2×2 multipliers   ( 88 T )
 + 24 × Full Adders (12T each) ( 288 T )
 ──────────────────────────────────────
   Total:                      376 T
```

Verilog: `verilog/butterfly.v`. Three directed input cases verified
against hand-computed expected values in `tb_butterfly.v`.

### 7.1 Worked numerical example

Take $a = 3 + 2j$, $b = 1 + 1j$, $W = 1 - j$:

```
W_r·b_r =  1 ·  1 =  1
W_i·b_i = -1 ·  1 = -1
W_r·b_i =  1 ·  1 =  1
W_i·b_r = -1 ·  1 = -1

W·b = (1 − (−1)) + j(1 + (−1)) = 2 + 0j

X = a + W·b = (3 + 2j) + (2 + 0j) = 5 + 2j
Y = a − W·b = (3 + 2j) − (2 + 0j) = 1 + 2j
```

All operations are unsigned 4-bit arithmetic with sign carried alongside
the magnitude; the entire chain reuses the same Vedic 2×2 leaf.

---

## 8. N-point FFT signal-flow graph

A radix-2 decimation-in-time (DIT) $N$-point FFT contains
$\frac{N}{2}\log_2 N$ butterflies arranged in $\log_2 N$ stages with
twiddle factors $W_N^k = e^{-j 2\pi k / N}$.

### 8.1 Bit reversal at the input

The recursive even/odd splitting that defines DIT FFT bottoms out with
samples in **bit-reversed** order. For $N = 8$, sample index
$i \in \{0,1,\ldots,7\}$ in binary becomes
$\{0,4,2,6,1,5,3,7\}$ after reversing the three bits. Feeding the input
in this order is what lets every butterfly stage work on adjacent index
pairs, keeping the wiring regular from stage to stage.

### 8.2 Stage structure

For an $N=8$ FFT:

| Stage | Stride $m$ | Twiddles used | # butterflies |
|---|---|---|---|
| 1 | 2 | $W_2^0 = 1$ | 4 |
| 2 | 4 | $W_4^{0,1} = \{1, -j\}$ | 4 |
| 3 | 8 | $W_8^{0,1,2,3}$ | 4 |

Stage 1 contains only adds and subs (twiddle is unity); stage
$\log_2 N$ uses all $\frac{N}{2}$ distinct twiddles.

### 8.3 Counts

| $N$ | Butterflies | Real Vedic 2×2 multiplications | Real adds |
|---|---|---|---|
| 4   | 4    | 16     | 24    |
| 8   | 12   | 48     | 72    |
| 16  | 32   | 128    | 192   |
| 32  | 80   | 320    | 480   |
| 64  | 192  | 768    | 1 152 |
| 128 | 448  | 1 792  | 2 688 |
| 256 | 1 024 | 4 096  | 6 144 |
| 512 | 2 304 | 9 216  | 13 824 |
| 1024 | 5 120 | 20 480 | 30 720 |

---

## 9. The 8-point FFT and twiddle factor ROM

The 8-point FFT is the smallest non-trivial size that exercises all
three stages and requires non-unity twiddles. Its twiddle factors,
quantised to 2-bit signed Q1.1 fixed-point, are stored in a 4-entry ROM:

| $k$ | exact $W_8^k$ | quantised real | quantised imag |
|---|---|---|---|
| 0 | $1$              | $+1$ | $0$  |
| 1 | $0.707-0.707j$   | $+1$ | $-1$ |
| 2 | $-j$             | $0$  | $-1$ |
| 3 | $-0.707-0.707j$  | $-1$ | $-1$ |

With this ROM, every multiplication in the entire 8-point FFT becomes a
2-bit × 2-bit Vedic operation. Verilog: `verilog/twiddle_rom_8.v` and
`verilog/fft_8.v`.

The 8-point FFT contains:

- **12 butterflies** (4 per stage × 3 stages)
- **48 parallel Vedic 2×2 multiplications**
- **4 512 transistors** for the parallel datapath at 4-bit data

---

## 10. Adiabatic logic and energy recovery

### 10.1 Why conventional CMOS dissipates ½CV² per cycle

A conventional DC supply at $V_{DD}$ drives the load capacitor to
$V_{DD}$ on every rising edge (drawing energy $C V_{DD}^2$ from the
supply, of which $\frac{1}{2} C V_{DD}^2$ is dissipated in the PMOS pull-up
and $\frac{1}{2} C V_{DD}^2$ is stored on the cap). On the falling edge
the stored $\frac{1}{2} C V_{DD}^2$ is dumped to ground through the NMOS
pull-down — irrecoverably. Net per full cycle: **$C V_{DD}^2$
dissipated**, regardless of how slowly the gate switches.

### 10.2 Adiabatic supply

Replace the DC supply with a slow sinusoidal power clock:
$$
V_{pclk}(t) \;=\; \tfrac{V_{DD}}{2}\,(1 - \cos \omega t)
$$
which rises smoothly from 0 to $V_{DD}$ over half a cycle, then falls
back to 0. The load capacitor follows $V_{pclk}$ through a small series
resistance $R$. As the supply rises, charge flows through $R$ onto the
load; as the supply falls, the same charge flows back into the supply.
Only the $I^2 R$ loss along the way is dissipated:

$$
P_{\text{adiab}} \;=\; \frac{2RC}{T_{pclk}}\, C V_{DD}^2 \, f_{pclk}
$$

The factor $2RC/T_{pclk}$ is small whenever the supply ramps slowly
compared with the natural $RC$ time of the load. With $R = 5$ kΩ,
$C = 10$ fF and $T_{pclk} = 1$ µs:

$$
\frac{2RC}{T_{pclk}} \;=\; \frac{2 \times 5{\times}10^3 \times 10{\times}10^{-15}}{10^{-6}} \;=\; 10^{-4}
$$

This factor is responsible for the four-orders-of-magnitude saving on
the switching energy reported below.

---

## 11. SPICE Level-1 MOSFET model

Every transistor in the simulator follows the standard SPICE Level-1
drain-current equation. With overdrive $V_{GT} = V_{GS} - V_{th}$,
transconductance $k = k_p\,(W/L)$, and channel-length-modulation factor
$\lambda$:

$$
I_{DS} \;=\;
\begin{cases}
0 & V_{GS} < V_{th} \quad\text{(cutoff)} \\[4pt]
k\!\left(V_{GT} V_{DS} - \tfrac{V_{DS}^2}{2}\right)(1 + \lambda V_{DS})
  & V_{DS} < V_{GT} \quad\text{(triode)} \\[4pt]
\tfrac{k}{2}\, V_{GT}^2\,(1 + \lambda V_{DS})
  & V_{DS} \geq V_{GT} \quad\text{(saturation)}
\end{cases}
$$

The three regions are:
- **Cutoff** — the channel is not inverted, $I_{DS} \approx 0$.
- **Triode** — the drain current is roughly resistive in $V_{DS}$.
- **Saturation** — $I_{DS}$ depends only weakly on $V_{DS}$ (through the
  $\lambda V_{DS}$ term).

With NMOS $k_p = 200$ µA/V² and $W/L = 4$, the peak drain current at
$V_{GS} = V_{DS} = V_{DD} = 1.8$ V is:

$$
I_{DS,\,\text{peak}} \;=\; \tfrac{1}{2} \cdot 200\times 10^{-6} \cdot 4 \cdot (1.8 - 0.5)^2 \cdot (1 + 0.1 \cdot 1.8) \;\approx\; 800\,\mu\text{A}
$$

Half of this peak is taken as the short-circuit pulse magnitude
$I_{sc}$ during transitions in the conventional-CMOS power model.

---

## 12. Power simulator: methodology

The simulator is implemented in `simulate_power.py`. For each leaf cell
(3T AND, 5T HA, 12T FA, 22T Vedic 2×2, 189T Vedic 4×4) it does:

1. **Generate clocked random inputs.** Each input bit is held for one
   $V_{pclk}$ cycle (1 µs at 1 MHz). Random bit stream over 200 cycles
   (200 µs) provides worst-case switching activity α ≈ 1.

2. **Logically simulate every internal and output node** at every
   timestep ($\Delta t = 5$ ns, so 200 samples per cycle, 40 000 samples
   over the run).

3. **Conventional power.** For every node $n$ count the number of
   rising edges $N_{r,n}$ over $T_{obs}$. Sum:
   $$
   P_{\text{conv}} \;=\; \frac{1}{T_{obs}}\!\Bigg[\!
   \sum_n C_n V_{DD}^2\, N_{r,n}
   + 2\,I_{sc} V_{DD}\, t_{tr}\!\sum_n N_{r,n}
   + I_{leak} V_{DD}\, N_T\, T_{obs} \Bigg]
   $$
   Three terms:
   - **Dynamic** ($\frac{1}{2} C V_{DD}^2$ to charge plus the same to
     discharge per full cycle = $C V_{DD}^2$ per cycle).
   - **Short-circuit** (one $I_{sc} V_{DD} t_{tr}$ pulse on the rise +
     one on the fall = $2 I_{sc} V_{DD} t_{tr}$ per full cycle).
   - **Leakage** ($I_{leak} V_{DD}$ continuously, scaled by transistor
     count $N_T$).

   Per-node capacitance:
   $$
   C_n \;=\; N_{tr,n}\,(C_{gs} + C_{gd}) \;+\; n_{load}\, C_L \;+\; C_{wire}
   $$
   with intrinsic gate caps $C_{gs} = C_{gd} = 0.6$ fF, output load
   $C_L = 10$ fF, and a small wire term $C_{wire} = 4$ fF per node.

4. **Adiabatic power.** While the gate is logically high the output
   tracks $V_{pclk}$ through $R$·$C$ via
   $$
   V_{out}^{(i)} \;=\; V_{out}^{(i-1)} + (V_{pclk}^{(i)} - V_{out}^{(i-1)})\,\frac{\Delta t}{R C + \Delta t}
   $$
   While the gate is low, the supply switch is open ($I = 0$). Net
   average power:
   $$
   P_{\text{adiab}} \;=\; \frac{1}{T_{obs}}\!\int_0^{T_{obs}}\!
   V_{pclk}\,\mathbb{1}[\text{on}]\,\frac{V_{pclk} - V_{out}}{R}\,dt
   $$

5. **Compose hierarchically.** Per-butterfly power = 4 × (Vedic 2×2
   power) + 24 × (12T FA power). Per-N FFT power = (N/2) log₂ N
   × per-butterfly power.

---

## 13. Power simulator: parameters

All values match the mid-evaluation 180 nm CMOS technology setup:

| Parameter | Symbol | Value |
|---|---|---|
| Supply voltage | $V_{DD}$ | 1.8 V |
| NMOS / PMOS threshold | $V_{th}$ | $\pm 0.5$ V |
| NMOS transconductance | $k_{p,N}$ | 200 µA/V² |
| PMOS transconductance | $k_{p,P}$ | 100 µA/V² |
| NMOS aspect ratio | $W/L$ | 4 |
| PMOS aspect ratio | $W/L$ | 8 |
| Channel length | $L$ | 180 nm |
| Channel-length modulation | $\lambda$ | 0.10 |
| Gate–source / gate–drain cap | $C_{gs}, C_{gd}$ | 0.6 fF |
| Output load capacitance | $C_L$ | 10 fF |
| Wire capacitance per node | $C_{wire}$ | 4 fF |
| Adiabatic series resistance | $R_{adiab}$ | 5 kΩ |
| Adiabatic clock frequency | $f_{pclk}$ | 1 MHz |
| Simulator timestep | $\Delta t$ | 5 ns |
| Observation window | $T_{obs}$ | 200 µs |
| Short-circuit pulse current | $I_{sc}$ | $\approx 400$ µA |
| Rise/fall time | $t_{tr}$ | 1 ns |
| Leakage per transistor | $I_{leak}$ | 100 pA |

---

## 14. Per-cell simulated results

Output of `simulate_power.measure_all_leaves()`:

| Cell | Transistors | $P_{\text{conv}}$ | $P_{\text{adiab}}$ | Saving |
|---|---|---|---|---|
| 3T AND          |  3 | 0.059 µW | 0.0003 µW | 99.5 % |
| 5T Half Adder   |  5 | 0.122 µW | 0.0006 µW | 99.5 % |
| 12T Full Adder  | 12 | 0.306 µW | 0.0010 µW | 99.7 % |
| 22T Vedic 2×2   | 22 | 0.373 µW | 0.0011 µW | 99.7 % |
| 189T Vedic 4×4  | 189 | 5.093 µW | 0.0163 µW | 99.7 % |
| **Butterfly (4-bit)** | **376** | **8.835 µW** | **0.028 µW** | **99.7 %** |

The saving ratio is the same for every cell — this is reassuring because
the simulator has no per-cell bias built in; it counts switching events
on whatever logical structure it is handed, and the ratio reflects only
the chosen $RC/T_{pclk}$ point of the supply.

---

## 15. Per-butterfly composition

For 4-bit data (so each multiplier is one Vedic 2×2):

| Block | Count | T per block | Total T | $P_{\text{conv}}$ | $P_{\text{adiab}}$ |
|---|---|---|---|---|---|
| Vedic 2×2 multiplier | 4  | 22 | 88  | 1.49 µW | 0.0044 µW |
| Full Adder (12T)     | 24 | 12 | 288 | 7.34 µW | 0.024 µW  |
| **TOTAL per butterfly** | — | — | **376** | **8.835 µW** | **0.028 µW** |

The 24 Full Adders break down as:
- 8 inside the complex multiplier (two 4-bit add/sub stages → 4 FAs each).
- 16 in the two 4-bit ripple add/sub stages that form $a \pm Wb$ on the
  real and imaginary lanes (4 FAs each).

---

## 16. N-point FFT power and area scaling

Composing the simulated butterfly into a parallel array gives:

| $N$ | Butterflies | Transistors | $P_{\text{conv}}$ | $P_{\text{adiab}}$ | $P_{\text{Booth+conv}}$ | Energy (adiab) |
|---|---|---|---|---|---|---|
| 4    | 4    | 1 504    | 35.34 µW | 0.114 µW | 45.64 µW | 0.0008 nJ |
| 8    | 12   | 4 512    | 106.02 µW | 0.341 µW | 136.93 µW | 0.0005 nJ |
| 16   | 32   | 12 032   | 282.73 µW | 0.909 µW | 365.16 µW | 0.0024 nJ |
| 32   | 80   | 30 080   | 706.81 µW | 2.273 µW | 912.89 µW | 0.0061 nJ |
| 64   | 192  | 72 192   | 1.696 mW | 5.455 µW | 2.191 mW | 0.0146 nJ |
| 128  | 448  | 168 448  | 3.958 mW | 12.73 µW | 5.112 mW | 0.0339 nJ |
| 256  | 1 024 | 385 024 | 9.047 mW | 29.10 µW | 11.69 mW | 0.0776 nJ |
| 512  | 2 304 | 866 304 | 20.36 mW | 65.46 µW | 26.29 mW | 0.1745 nJ |
| 1024 | 5 120 | 1 925 120 | 45.24 mW | 145.5 µW | 58.43 mW | 0.3878 nJ |

Energy per FFT is $E = P_{\text{butterfly}} \cdot \frac{N}{2}\log_2 N / f_{clk}$.

**Three observations:**

1. The Vedic + Adiabatic line stays roughly an **order of magnitude
   below** the Vedic + Conventional line across all sizes.
2. The Booth + Conventional baseline is slightly above the Vedic +
   Conventional line because a 60-transistor Booth 2×2 burns more
   switching energy than the 22-transistor Vedic block.
3. Both transistor count and power scale as $N \log_2 N$ — the
   $\frac{N}{2}\log_2 N$ butterfly count of the radix-2 algorithm.

---

## 17. Vedic vs Booth latency

For the same operand width:

| Multiplier | Critical-path components | Latency |
|---|---|---|
| Vedic 2×2 | 1 AND + 2 HA | **3.0 ns** |
| Booth 2×2 | encoder + partial-product add + final add | 4.5 ns |
| Vedic 4×4 | hierarchical (1 AND + 2 HA inside each 2×2 stage) | **6.0 ns** |
| Booth 4×4 | wider encoder + Wallace-tree | 9.5 ns |

That **33–37 % per-stage advantage** compounds across $\log_2 N$
butterfly stages.

| $N$ | Vedic FFT latency | Booth FFT latency | Advantage |
|---|---|---|---|
| 4    | 6.0 ns  | 9.5 ns  | 3.5 ns  |
| 8    | 9.0 ns  | 14.0 ns | 5.0 ns  |
| 16   | 12.0 ns | 18.5 ns | 6.5 ns  |
| 64   | 18.0 ns | 27.5 ns | 9.5 ns  |
| 256  | 24.0 ns | 36.5 ns | 12.5 ns |
| 1024 | 30.0 ns | 45.5 ns | **15 ns** |

This is consistent with the 20–40 % software latency advantage measured
on the Semester-1 web platform.

---

## 18. End-to-end FFT verification against numpy.fft

### 18.1 Test signal

A 64-sample 8-bit signed signal at $f_s = 8$ kHz:

$$
x[n] \;=\; 60 \sin(2\pi \cdot 500\,t_n) + 30 \sin(2\pi \cdot 1500\,t_n)
       + 15 \cos(2\pi \cdot 2200\,t_n)
$$

with $t_n = n / f_s$. Choice of frequencies:

- 500 Hz lines up with FFT bin 4 (on-grid).
- 1 500 Hz lines up with bin 12 (on-grid).
- 2 200 Hz falls between bins 17 and 18 (off-grid), spreading its
  energy across neighbouring bins.

The amplitude ratio 60 : 30 : 15 spans a factor of 4, exercising the
dynamic range of the 8-bit quantisation.

### 18.2 Results

The Vedic FFT spectrum overlays `numpy.fft.fft` on every bin, with the
largest bin error 1.8 (mean 0.67) — entirely from twiddle-factor
quantisation, not algorithmic bug.

Verification sweep across $N$:

| $N$ | max $\lvert \text{err} \rvert$ | max relative | mean relative | mults |
|---|---|---|---|---|
| 4   | 0.000 | 0.0e+00 | 0.0e+00 | 16   |
| 8   | 0.003 | 3.9e-05 | 1.2e-05 | 48   |
| 16  | 0.445 | 7.8e-03 | 1.5e-03 | 128  |
| 32  | 1.203 | 4.7e-03 | 1.5e-03 | 320  |
| 64  | 2.364 | 2.1e-02 | 2.3e-03 | 768  |
| 128 | 4.037 | 3.1e-02 | 2.8e-03 | 1 792 |
| 256 | 4.687 | 1.2e-02 | 2.1e-03 | 4 096 |

Error grows slowly with $N$ because each FFT stage adds one
multiplication's worth of quantisation noise, and the path length is
$\log_2 N$. Up to $N = 256$, relative error stays below $3 \times 10^{-2}$.

---

## 19. Verilog implementation

The structural Verilog mirrors the block diagram exactly:

```
verilog/
├── ha.v             — 5T Half Adder (3T XOR + 2T MUX)
├── full_adder.v     — 12T Full Adder = 2 HA + OR
├── vedic_2x2.v      — 22T Vedic 2×2 (4 AND + 2 HA)
├── vedic_4x4.v      — 189T Vedic 4×4 (4 × vedic_2x2 + 4-bit adders)
├── complex_mult.v   — 4 × vedic_2x2 + 2 add/sub  (184T)
├── butterfly.v      — complex_mult + 4 × add/sub  (376T)
├── twiddle_rom_8.v  — 4-entry ROM for W_8^k twiddles
├── fft_8.v          — 3-stage 8-point FFT (12 butterflies)
├── tb_vedic.v       — 16/16 + 256/256 exhaustive tests
└── tb_butterfly.v   — 3 directed butterfly cases
```

### Test results

- **`tb_vedic.v`**: 2×2 multiplier passes 16/16, 4×4 multiplier passes
  256/256.
- **`tb_butterfly.v`**: three directed cases match hand-computed
  expected values:
  - (1+0j, 1+0j, W=1+0j) → X = 2+0j, Y = 0+0j ✓
  - (1+1j, 1+0j, W=0+1j) → X = 1+2j, Y = 1+0j ✓
  - (1+1j, 1+1j, W=1+0j) → X = 2+2j, Y = 0+0j ✓

---

## 20. Streamlit visualization software

`app.py` is an interactive dashboard with six tabs:

1. **Architecture** — butterfly diagram + parameterised $N$-point
   signal-flow graph that redraws live for the chosen $N$.
2. **Live FFT** — chooses test signals (single tone, two tones, three
   tones, chirp, random, impulse), feeds them through the Vedic FFT,
   plots side-by-side with `numpy.fft.fft`, shows bin-wise error.
3. **Power & Area** — power-vs-$N$, energy-vs-$N$, transistor-count
   bar, latency comparison — all rendered live from the simulator.
4. **Waveforms** — transient simulation of one butterfly with sliders
   for sim length and adiabatic clock frequency.
5. **Truth check** — exhaustive 16/16 truth-table view of the 2×2
   multiplier, plus an interactive complex-multiplication probe and an
   end-to-end FFT verifier.
6. **Slides** — every static figure from the report rendered in the
   browser.

The dashboard reads numbers live from the simulator on every page load,
so any parameter change ($V_{DD}$, $R_{adiab}$, $C_L$, the test signal,
the FFT size) re-derives the entire flow without modifying any source.

Run with: `streamlit run app.py` from inside the venv.

---

## 21. File-by-file inventory

```
~/vedic/fft_final/
├── README.md                  — quick-start
├── PROJECT_SUMMARY.md         — this document
├── requirements.txt           — numpy, matplotlib, scipy, streamlit
│
├── vedic_fft.py               — Vedic 2×2/4×4/8×8 + complex mult
│                                + butterfly + N-point FFT
├── transistor_sim.py          — Level-1 SPICE + waveforms + adiabatic
├── simulate_power.py          — switching-activity power simulator
├── power_analysis.py          — per-cell + per-butterfly + per-N
├── figures.py                 — generates 11+ figures into figs/
├── app.py                     — Streamlit interactive dashboard
├── run_demo.py                — text demo of every result
│
├── verilog/                   — structural Verilog hierarchy
│   ├── ha.v
│   ├── full_adder.v
│   ├── vedic_2x2.v
│   ├── vedic_4x4.v
│   ├── complex_mult.v
│   ├── butterfly.v
│   ├── twiddle_rom_8.v
│   ├── fft_8.v
│   ├── tb_vedic.v
│   └── tb_butterfly.v
│
├── figs/                      — 11 PNG figures (plus older spares)
│   ├── f01_butterfly_diagram.png
│   ├── f02_complex_mult_breakdown.png
│   ├── f03_fft8_signalflow.png
│   ├── f06a_supplies.png
│   ├── f06b_powerflow.png
│   ├── f06c_perCell_bars.png
│   ├── f08_power_scaling_col.png
│   ├── f10_latency_col.png
│   ├── f12a_signal.png
│   ├── f12b_spectrum.png
│   └── f12c_error.png
│
├── main.tex                   — 8-page final report (elsarticle 5p)
├── overleaf/                  — clean Overleaf bundle
│   ├── main.tex
│   └── figs/   (11 PNGs, no orphans)
└── overleaf_upload.zip        — drop into Overleaf "Upload Project"
```

---

## 22. Key equations summary

### Vedic 2×2 multiplier (Urdhva-Tiryagbhyam)
$$
\begin{aligned}
P_0 &= A_0 \cdot B_0 \\
(P_1, c_1) &= \mathrm{HA}(A_1 B_0,\, A_0 B_1) \\
(P_2, P_3) &= \mathrm{HA}(A_1 B_1,\, c_1)
\end{aligned}
$$

### Complex multiplication
$$
(a + jb)(c + jd) \;=\; (ac - bd) \;+\; j\,(ad + bc)
$$

### Butterfly outputs
$$
X \;=\; a + W\!\cdot\!b \qquad Y \;=\; a - W\!\cdot\!b
$$

### FFT counts
$$
\begin{aligned}
N\text{-point butterflies}     &\;=\; \tfrac{N}{2}\log_2 N \\
\text{real Vedic 2×2 mults}    &\;=\; 2 N \log_2 N \\
\text{real adds}               &\;=\; 3 N \log_2 N
\end{aligned}
$$

### Conventional CMOS power
$$
P_{\text{conv}} \;=\; \frac{1}{T_{obs}}\!\Bigg[\!
   \sum_n C_n V_{DD}^2\, N_{r,n}
 + 2\,I_{sc} V_{DD}\, t_{tr}\!\sum_n N_{r,n}
 + I_{leak} V_{DD}\, N_T\, T_{obs} \Bigg]
$$

### Adiabatic power
$$
P_{\text{adiab}} \;=\; \frac{1}{T_{obs}}\!\int_0^{T_{obs}}\!
   V_{pclk}\,\mathbb{1}[\text{on}]\,\frac{V_{pclk} - V_{out}}{R}\,dt
\;\approx\; \frac{2RC}{T_{pclk}}\, C V_{DD}^2\, f_{pclk}
$$

### Adiabatic saving ratio
$$
1 - \frac{P_{\text{adiab}}}{P_{\text{conv}}}
\;\approx\; 1 - \frac{2RC}{T_{pclk}}
\;=\; 1 - 10^{-4}
\;\approx\; 99.99\%
$$

### Energy per N-point FFT
$$
E_{N\text{-FFT}} \;=\; P_{\text{butterfly}} \cdot \tfrac{N}{2}\log_2 N \cdot \tfrac{1}{f_{clk}}
$$

### SPICE Level-1 drain current
$$
I_{DS} =
\begin{cases}
0                                                                    & V_{GS} < V_{th} \\
k(V_{GT} V_{DS} - \tfrac{V_{DS}^2}{2})(1 + \lambda V_{DS})           & V_{DS} < V_{GT} \\
\tfrac{k}{2} V_{GT}^2 (1 + \lambda V_{DS})                            & V_{DS} \geq V_{GT}
\end{cases}
$$

---

## 23. Headline result table

| Quantity | Value |
|---|---|
| Vedic 2×2 multiplier transistor count | **22 T** (vs 60 T standard CMOS) |
| Vedic 2×2 truth-table verification | **16/16 pass** |
| Vedic 4×4 truth-table verification | 256/256 pass |
| Per-butterfly transistor count (4-bit) | **376 T** |
| Per-butterfly $P_{\text{conv}}$ | 8.835 µW |
| Per-butterfly $P_{\text{adiab}}$ | 0.028 µW |
| Per-butterfly adiabatic saving | **↓ 99.7 %** |
| 8-point FFT total transistors | 4 512 T |
| 8-point FFT total $P_{\text{adiab}}$ | 0.341 µW |
| 8-point FFT energy (adiabatic) | 0.45 pJ |
| 1024-point FFT total transistors | 1 925 120 T |
| 1024-point FFT $P_{\text{adiab}}$ | 145 µW |
| Vedic 2×2 latency | 3.0 ns |
| Booth 2×2 latency | 4.5 ns |
| Per-stage Vedic latency advantage | **33 % faster** |
| FFT verified end-to-end against `numpy.fft` up to | **$N = 256$** |
| Largest bin error at $N = 64$ | 1.8 (mean 0.67) |
| Relative error bound up to $N = 256$ | $\le 3 \times 10^{-2}$ |

---

## 24. Modelling scope and limitations

The simulator captures **intrinsic** gate-switching capacitance —
transistor gate–source and gate–drain caps plus a small wire term per
node — which is why the absolute numbers sit in the µW range. A real
placed-and-routed layout would add long interconnect, package
parasitics, and coupling between adjacent metal lines, scaling the
effective node capacitance by 10× to 100×.

The relative ratios used in this report — Vedic vs. Booth, conventional
vs. adiabatic, and the $N$-point scaling itself — are independent of
that layout multiplier because every cell shares it.

**Three modelling choices fix the scope of the numbers:**

- **Data width.** The data path runs at 4 bits so each multiplication
  is one 2×2 Vedic block. The same hierarchy drops in cleanly for 4×4
  through `vedic_4x4.v` when wider operands are needed.
- **Signed arithmetic.** The Vedic 2×2 leaf is unsigned; sign is
  carried alongside the magnitude in the surrounding complex-multiplier
  wrapper.
- **Layout.** The design stops at the gate netlist plus structural
  Verilog. The simulator therefore measures intrinsic switching energy,
  not extracted-layout energy.

---

*End of summary. For the formal writeup see `main.tex` (8-page
elsarticle final report); for the code see `vedic_fft.py`,
`simulate_power.py`, `power_analysis.py`; for live verification run
`python run_demo.py`.*
