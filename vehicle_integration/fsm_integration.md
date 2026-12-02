# FSM Integration

The vision-language model (VLM) was integrated into the existing finite-state machine (FSM) of the VROOM autonomous vehicle. Rather than replacing the FSM or the individual driving controllers, the VLM provides additional semantic evidence for state activation and termination.

This document describes the integration logic without reproducing the private VROOM source code. The pseudocode is intended to explain the method, not to serve as a standalone implementation.

## Semantic predictions

The [semantic driving process](src/perception/semantic_driving/semanticDrivingProcess.py) obtains predictions from the remote inference server and publishes them through Redis. The FSM consumes the stabilized semantic state rather than the raw model response. `NONE` (lane keeping) is mapped to the default FSM state.

Temporal stabilization is asymmetric:

- When the vehicle is in the default state, a semantic prediction can be accepted immediately as evidence for activation.
- When the vehicle is in an active maneuver state, a prediction indicating a different state must satisfy a state-specific debounce window of consecutive matching predictions.
- Predictions outside the configured age window are discarded from the debounce history. The FSM also checks the age of the published semantic evidence before using it.

An accepted semantic prediction is not, by itself, a command to execute a maneuver.

## State activation

The existing FSM maintains a confidence score for each candidate state using conventional evidence, including path alerts and sign detections. This confidence decays over time in the absence of new evidence.

When the FSM is in its default state, a matching, sufficiently recent semantic prediction adds a state-specific boost to the conventional confidence. An odometry-based fallback can contribute an additional boost under the conditions described below.

The effective confidence for candidate state $s$ is:

$$
C_{\mathrm{eff}}(s,t) = C_{\mathrm{FSM}}(s,t) + w_s\,I_s(t) + 0.5\,F_s(t)
$$

where:

- $C_{\mathrm{FSM}}$ is the conventional FSM confidence.
- $w_s$ is the configured VLM boost weight for state $s$.
- $I_s$ is 1 if fresh, stabilized semantic evidence matches state $s$, and 0 otherwise.
- $F_s$ is 1 when the odometry fallback condition for state $s$ is met, and 0 otherwise.

The boosts are calculated for the current decision cycle; they do not accumulate in the underlying conventional confidence. The score is a decision heuristic, not a calibrated probability. The model's reported confidence is not directly used as the boost weight.

The highest-scoring eligible candidate is selected if its effective confidence reaches the activation threshold (0.5) and the existing FSM re-entry checks permit activation. Otherwise, no new state is activated by this selection step.

## Odometry-based fallback

When a valid path alert is first latched, the vehicle's current odometry distance is recorded. If matching semantic evidence is unavailable and the vehicle subsequently travels beyond a configured distance, the candidate receives an additional confidence boost of 0.5.

The fallback distance is calculated as:

$$
d_{\mathrm{fallback}}(s) = N_s\,\bar{d}_{\mathrm{node}}
$$

where $N_s$ is the configured fallback node count and $\bar{d}_{\mathrm{node}}$ is the average node spacing in meters. The condition uses traveled distance rather than an actual count of crossed map nodes. It requires a previously latched path alert and does not provide a fallback for every possible localization or perception failure.

## State termination

The existing maneuver completion logic remains in place. If semantic mismatch-based termination is enabled, an active state can also be marked complete when a sufficiently recent, stabilized prediction indicates the default state.

A different non-default semantic prediction does not directly switch the vehicle to another maneuver. State entry and termination remain part of the FSM logic.

## Simplified pseudocode

```text
IF current_state is DEFAULT:
    FOR each eligible candidate state:
        score = conventional confidence

        IF fresh stabilized prediction matches candidate:
            score += configured VLM boost
        ELSE IF fallback is enabled AND a valid path alert was latched:
            IF distance traveled since latch >= fallback distance:
                score += 0.5

    Select the candidate with the highest score
    IF a candidate exists AND score >= 0.5 AND re-entry is permitted:
        Request activation of that candidate

ELSE:
    Evaluate existing maneuver completion conditions
    IF mismatch-based termination is enabled AND
       fresh stabilized prediction is DEFAULT:
        Mark the active maneuver as complete

    Process completion through the existing FSM
```

## Scope and reproducibility

This integration was evaluated on a scaled autonomous vehicle. The VLM recommends high-level driving states; it does not generate steering, speed or trajectory commands directly. The integration uses the existing VROOM maneuver controllers and their supporting infrastructure.

The full FSM and vehicle software stack are not included because the underlying repository is private. The included perception and evaluation modules, together with this description, document the thesis-specific approach but do not constitute a complete executable vehicle deployment or a safety-validated driving system.
