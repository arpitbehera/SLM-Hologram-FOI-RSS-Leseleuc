# FOI Tweezer Hologram Design

Domain language for evaluating and optimizing optical power in holographically
generated tweezer arrays.

## Language

**Incident amplitude**:
The finite, real, nonnegative illumination magnitude sampled on the square SLM
grid. Trap-lattice geometry is defined independently in the far field.
_Avoid_: Incident field, target array

**Target intensity**:
A finite, real, nonnegative desired far-field power distribution. Positive
weights may encode unequal desired trap strengths.
_Avoid_: Target amplitude, target field

**Nominal spacing**:
The requested coarse-grid trap spacing used to define a benchmark scenario. It
may not be exactly representable on a chosen oversampled grid.
_Avoid_: Actual spacing

**Resolved spacing**:
The regular lattice's integer fine-grid spacing divided by oversampling. This is
the spacing actually simulated and reported beside nominal spacing.
_Avoid_: Requested spacing

**Site count**:
The total number of traps in a target lattice. Square side length and triangular
shell radius are geometry parameters, not alternate names for site count.
_Avoid_: Number of spots

**Pattern ROI**:
A contiguous image-plane measurement region corresponding to the paper's displayed
area or experimental pinhole. It includes spots, interspot valleys, and background.
_Avoid_: Target region, spot region

**Spot region**:
A per-trap image-plane integration region used to measure usable trap power and
spot uniformity. Spot regions are disjoint when their powers are aggregated.
_Avoid_: Pattern ROI, target window

**Spot aperture**:
The fixed physical boundary of a Spot region, expressed relative to the Airy
radius and calibrated from a reference single-spot point-spread function. It does
not change with lattice spacing or an optimized result.
_Avoid_: Spacing window, fitted result window

**Guard region**:
The local image-plane area surrounding the spot regions while excluding every spot
region. It measures nearby unwanted power.
_Avoid_: Background region

**Pattern efficiency**:
The fraction of incident power contained in the Pattern ROI. This is the
paper-compatible utilization-efficiency measure.
_Avoid_: Trap efficiency

**Trap efficiency**:
The fraction of incident power contained in the union of Spot regions. It measures
power assigned to usable traps.
_Avoid_: Pattern efficiency, union efficiency

**Spot imbalance**:
A dimensionless measure of unequal Spot-region powers relative to an equal-power
target. It is intentionally suppressed while total Trap efficiency is below a
declared useful-power floor.
_Avoid_: Uniformity efficiency
