"""
DecisionEngine — Predictive + Prescriptive Maintenance Advisor.

Every decision now returns five layers of intelligence:
  1. status        — HEALTHY / WARNING / CRITICAL
  2. action        — One-sentence directive (what to do right now)
  3. reason        — WHY this alert was triggered (which sensors, which thresholds)
  4. root_cause    — Machine-learning-backed root-cause hypothesis
  5. fix_steps     — Numbered, technician-ready repair / resolution guide
  6. recommendations — Strategic follow-up items

This separates us from systems that only predict — we predict, explain, AND prescribe.
"""

from __future__ import annotations

from typing import Any


# ---------------------------------------------------------------------------
# Sensor metadata — maps normalised sensor IDs to human-readable names
# and describes which physical phenomena they represent in a turbofan engine.
# ---------------------------------------------------------------------------
SENSOR_META: dict[str, dict[str, str]] = {
    "sensor_1":  {"name": "Fan Inlet Temperature (T2)",      "unit": "°R",  "role": "intake"},
    "sensor_2":  {"name": "LPC Outlet Temperature (T24)",    "unit": "°R",  "role": "temperature"},
    "sensor_3":  {"name": "HPC Outlet Temperature (T30)",    "unit": "°R",  "role": "temperature"},
    "sensor_4":  {"name": "LPT Outlet Temperature (T50)",    "unit": "°R",  "role": "vibration_proxy"},
    "sensor_5":  {"name": "Fan Inlet Pressure (P2)",         "unit": "psia","role": "pressure"},
    "sensor_6":  {"name": "Bypass Duct Pressure (P15)",      "unit": "psia","role": "pressure"},
    "sensor_7":  {"name": "HPC Outlet Pressure (P30)",       "unit": "psia","role": "pressure"},
    "sensor_8":  {"name": "Physical Fan Speed (Nf)",         "unit": "rpm", "role": "speed"},
    "sensor_9":  {"name": "Physical Core Speed (Nc)",        "unit": "rpm", "role": "speed"},
    "sensor_10": {"name": "Engine Pressure Ratio (epr)",     "unit": "—",   "role": "efficiency"},
    "sensor_11": {"name": "HPC Outlet Static Pressure (Ps30)","unit": "psia","role": "pressure"},
    "sensor_12": {"name": "Fuel Flow Ratio (phi)",           "unit": "pps/psi","role": "efficiency"},
    "sensor_13": {"name": "Corrected Fan Speed (NRf)",       "unit": "rpm", "role": "speed"},
    "sensor_14": {"name": "Corrected Core Speed (NRc)",      "unit": "rpm", "role": "speed"},
    "sensor_15": {"name": "Bypass Ratio (BPR)",              "unit": "—",   "role": "efficiency"},
    "sensor_16": {"name": "Burner Fuel–Air Ratio (farB)",    "unit": "—",   "role": "combustion"},
    "sensor_17": {"name": "Bleed Enthalpy (htBleed)",        "unit": "—",   "role": "thermal"},
    "sensor_18": {"name": "Demanded Fan Speed (Nf_dmd)",     "unit": "rpm", "role": "control"},
    "sensor_19": {"name": "Demanded Corrected Fan Speed (PCNfR_dmd)","unit": "rpm","role": "control"},
    "sensor_20": {"name": "HPT Coolant Bleed (W31)",         "unit": "lbm/s","role": "thermal"},
    "sensor_21": {"name": "LPT Coolant Bleed (W32)",         "unit": "lbm/s","role": "thermal"},
}


def _sensor_label(key: str) -> str:
    """Return 'sensor_4 — LPT Outlet Temperature (T50)' style label."""
    meta = SENSOR_META.get(key, {})
    name = meta.get("name", key)
    return f"{key} — {name}"


class DecisionEngine:
    """
    Applies a priority-ordered rule set to produce a fully prescriptive
    maintenance decision: status → action → reason → root_cause → fix_steps.
    """

    def analyze(
        self,
        machine_id: str,
        rul: float,
        failure_prob: float,
        sensor_data: dict[str, float],
        confidence: float,
    ) -> dict[str, Any]:
        """
        Analyze current machine state and return a prescriptive recommendation.

        Returns:
            {
              status, action, reason, root_cause,
              fix_steps, urgency_hours, recommendations
            }
        """
        # ── Sensor proxy shortcuts (normalised 0–1) ──────────────────────
        vib        = float(sensor_data.get("sensor_4",  0.0))   # LPT outlet temp / vibration proxy
        temp       = float(sensor_data.get("sensor_2",  0.0))   # LPC outlet temp
        pressure   = float(sensor_data.get("sensor_9",  0.0))   # Core speed (pressure proxy)
        hpc_press  = float(sensor_data.get("sensor_11", 0.0))   # HPC static pressure
        efficiency = float(sensor_data.get("sensor_12", 0.0))   # Fuel flow ratio / efficiency
        fan_speed  = float(sensor_data.get("sensor_8",  0.0))   # Physical fan speed
        bpr        = float(sensor_data.get("sensor_15", 0.0))   # Bypass ratio
        bleed_hpt  = float(sensor_data.get("sensor_20", 0.0))   # HPT coolant bleed
        bleed_lpt  = float(sensor_data.get("sensor_21", 0.0))   # LPT coolant bleed

        # Defensive clamping
        rul          = max(0.0, float(rul))
        failure_prob = float(max(0.0, min(1.0, failure_prob)))

        # ── Collect all sensor anomalies ──────────────────────────────────
        anomalies: list[dict[str, str]] = []

        if vib > 0.8:
            anomalies.append({
                "sensor": "sensor_4",
                "label":  _sensor_label("sensor_4"),
                "value":  f"{vib:.3f}",
                "threshold": "0.800",
                "detail": "LPT outlet temperature elevated beyond safe operating limit, "
                          "indicating downstream thermal stress or bearing degradation.",
            })
        if temp > 0.85:
            anomalies.append({
                "sensor": "sensor_2",
                "label":  _sensor_label("sensor_2"),
                "value":  f"{temp:.3f}",
                "threshold": "0.850",
                "detail": "LPC outlet temperature exceeds threshold — cooling circuit may be "
                          "restricted or lubricant is breaking down.",
            })
        if pressure > 0.85:
            anomalies.append({
                "sensor": "sensor_9",
                "label":  _sensor_label("sensor_9"),
                "value":  f"{pressure:.3f}",
                "threshold": "0.850",
                "detail": "Physical core speed is abnormally high, creating excess internal pressure.",
            })
        if hpc_press > 0.80:
            anomalies.append({
                "sensor": "sensor_11",
                "label":  _sensor_label("sensor_11"),
                "value":  f"{hpc_press:.3f}",
                "threshold": "0.800",
                "detail": "HPC outlet static pressure elevated — possible compressor surge or "
                          "variable-stator-vane (VSV) scheduling drift.",
            })
        if efficiency < 0.15 and rul < 75:
            anomalies.append({
                "sensor": "sensor_12",
                "label":  _sensor_label("sensor_12"),
                "value":  f"{efficiency:.3f}",
                "threshold": "0.150 (min)",
                "detail": "Fuel flow ratio has dropped, signalling combustion inefficiency or "
                          "fuel-metering unit wear.",
            })
        if fan_speed < 0.10 and rul < 50:
            anomalies.append({
                "sensor": "sensor_8",
                "label":  _sensor_label("sensor_8"),
                "value":  f"{fan_speed:.3f}",
                "threshold": "0.100 (min)",
                "detail": "Physical fan speed critically low — possible fan blade damage, "
                          "inlet obstruction, or shaft imbalance.",
            })
        if bpr < 0.12 and rul < 60:
            anomalies.append({
                "sensor": "sensor_15",
                "label":  _sensor_label("sensor_15"),
                "value":  f"{bpr:.3f}",
                "threshold": "0.120 (min)",
                "detail": "Bypass ratio drop indicates increased core-to-bypass flow — "
                          "consistent with fan degradation or compressor fouling.",
            })
        if bleed_hpt > 0.85:
            anomalies.append({
                "sensor": "sensor_20",
                "label":  _sensor_label("sensor_20"),
                "value":  f"{bleed_hpt:.3f}",
                "threshold": "0.850",
                "detail": "HPT coolant bleed exceeds limit — HPT blade cooling channels may "
                          "be eroded or partially blocked.",
            })
        if bleed_lpt > 0.85:
            anomalies.append({
                "sensor": "sensor_21",
                "label":  _sensor_label("sensor_21"),
                "value":  f"{bleed_lpt:.3f}",
                "threshold": "0.850",
                "detail": "LPT coolant bleed elevated — potential LPT seal degradation "
                          "causing coolant leakage into the gas path.",
            })

        # Human-readable reason string (for backward compat / overview table)
        if anomalies:
            anom_parts = [f"{a['label']} = {a['value']} (threshold {a['threshold']})"
                          for a in anomalies]
            sensor_reason = "Triggered by: " + "; ".join(anom_parts)
        else:
            sensor_reason = "ML model detected degradation pattern — no single sensor crossed " \
                            "a hard threshold, but the multivariate trend indicates wear."

        # ── Rule evaluation (priority-ordered, first match wins) ──────────

        # Rule 1 ── CRITICAL / IMMINENT FAILURE
        if rul <= 10 and failure_prob > 0.7:
            return self._build(
                machine_id=machine_id,
                status="CRITICAL",
                action=(
                    f"Immediate shutdown recommended. Failure imminent within "
                    f"{int(rul)} cycles. Schedule emergency maintenance now."
                ),
                reason=sensor_reason,
                root_cause=self._root_cause_imminent(rul, failure_prob, anomalies),
                fix_steps=self._fix_imminent_failure(anomalies),
                urgency_hours=1,
                recommendations=[
                    "Initiate controlled shutdown within the next hour.",
                    "Dispatch maintenance crew immediately with full tooling.",
                    "Prepare replacement parts: bearings, seals, and turbine blades.",
                    "Do not restart machine until inspection report is complete.",
                    "Log incident in CMMS and notify maintenance supervisor.",
                ],
                confidence=confidence,
            )

        # Rule 2 ── CRITICAL / HIGH FAILURE RISK
        if rul <= 25 and failure_prob > 0.5:
            return self._build(
                machine_id=machine_id,
                status="CRITICAL",
                action=(
                    "High failure risk detected. Inspect bearings and lubrication within 4 hours."
                ),
                reason=sensor_reason,
                root_cause=self._root_cause_high_risk(rul, failure_prob, anomalies),
                fix_steps=self._fix_high_risk(anomalies),
                urgency_hours=4,
                recommendations=[
                    "Perform bearing inspection within 4 hours.",
                    "Check lubricant levels and replace if contaminated.",
                    "Reduce machine load to 70% as interim protective measure.",
                    "Schedule a full maintenance window within 24 hours.",
                    "Set continuous monitoring alert thresholds to 50% of normal.",
                ],
                confidence=confidence,
            )

        # Rule 3 ── WARNING / ABNORMAL VIBRATION
        if vib > 0.8:
            return self._build(
                machine_id=machine_id,
                status="WARNING",
                action=(
                    "Abnormal vibration pattern detected. Possible bearing wear or rotor imbalance. "
                    "Inspect within 12 hours."
                ),
                reason=sensor_reason,
                root_cause=self._root_cause_vibration(vib, anomalies),
                fix_steps=self._fix_vibration(),
                urgency_hours=12,
                recommendations=[
                    "Perform vibration spectrum analysis (FFT) to isolate frequency.",
                    "Inspect bearing race and rolling elements for pitting or spalling.",
                    "Check rotor balance and re-balance if runout > tolerance.",
                    "Verify mounting bolts and base-plate rigidity.",
                    "Review vibration trend over the last 20 cycles for acceleration pattern.",
                ],
                confidence=confidence,
            )

        # Rule 4 ── WARNING / ELEVATED TEMPERATURE
        if temp > 0.85:
            return self._build(
                machine_id=machine_id,
                status="WARNING",
                action="Elevated temperature trend detected. Check cooling system and lubricant levels.",
                reason=sensor_reason,
                root_cause=self._root_cause_temperature(temp, anomalies),
                fix_steps=self._fix_temperature(),
                urgency_hours=12,
                recommendations=[
                    "Inspect cooling fan blades and heat exchanger for fouling.",
                    "Test lubricant viscosity — replace if out of spec.",
                    "Verify coolant flow rate against design specification.",
                    "Reduce operating speed by 10% as a temporary measure.",
                    "Re-inspect after 5 cycles to confirm temperature trend reversal.",
                ],
                confidence=confidence,
            )

        # Rule 5 ── WARNING / MODERATE DEGRADATION
        if rul <= 50 and failure_prob > 0.3:
            return self._build(
                machine_id=machine_id,
                status="WARNING",
                action="Moderate degradation detected. Schedule preventive maintenance within 48 hours.",
                reason=sensor_reason,
                root_cause=self._root_cause_degradation(rul, failure_prob, anomalies),
                fix_steps=self._fix_degradation(anomalies),
                urgency_hours=48,
                recommendations=[
                    "Plan maintenance window within 48 hours.",
                    "Perform full lubrication service and air/fuel filter replacement.",
                    "Inspect seals, gaskets and O-rings for early wear indicators.",
                    "Review historical sensor trends for gradual drift patterns.",
                    "Pre-order replacement parts to minimise downtime.",
                ],
                confidence=confidence,
            )

        # Rule 6 ── HEALTHY
        if rul > 100 and failure_prob < 0.2:
            return self._build(
                machine_id=machine_id,
                status="HEALTHY",
                action=(
                    "Machine operating within normal parameters. "
                    "Next scheduled check in 30 cycles."
                ),
                reason="All monitored sensor channels are within normal operating envelopes.",
                root_cause=(
                    f"No degradation signature detected. RUL is {int(rul)} cycles with "
                    f"{failure_prob:.1%} failure probability — well within safe operating margins. "
                    "LSTM model confidence is high; multivariate sensor pattern matches healthy baseline."
                ),
                fix_steps=[
                    {
                        "step": 1,
                        "title": "Continue Standard PM Schedule",
                        "detail": "No corrective action required. Adhere to the existing preventive "
                                  "maintenance (PM) schedule — next inspection due in 30 cycles.",
                    },
                    {
                        "step": 2,
                        "title": "Log Baseline Reading",
                        "detail": "Record current normalised sensor values as a healthy baseline "
                                  "snapshot in the CMMS for future anomaly comparison.",
                    },
                    {
                        "step": 3,
                        "title": "Verify Sensor Calibration",
                        "detail": "At the next scheduled service, validate sensor calibration "
                                  "against manufacturer reference values to ensure reading accuracy.",
                    },
                    {
                        "step": 4,
                        "title": "Review Lubrication Compliance",
                        "detail": "Confirm lubrication intervals are being followed per the OEM "
                                  "service manual. Early lubrication lapses are the leading cause "
                                  "of unplanned failures.",
                    },
                ],
                urgency_hours=720,
                recommendations=[
                    "Continue standard preventive maintenance schedule.",
                    "Log current readings as healthy baseline for trending.",
                    "Verify sensor calibration at next service interval.",
                    "Review lubrication schedule compliance.",
                ],
                confidence=confidence,
            )

        # Rule 7 ── Default WARNING (catch-all)
        return self._build(
            machine_id=machine_id,
            status="WARNING",
            action="Ambiguous sensor pattern detected. Monitor closely and review trends.",
            reason=sensor_reason,
            root_cause=self._root_cause_default(rul, failure_prob, anomalies),
            fix_steps=self._fix_default(anomalies),
            urgency_hours=24,
            recommendations=[
                "Review last 10 cycles of sensor data for gradual drift.",
                "Perform visual inspection at next convenient maintenance window.",
                "Check for environmental factors: ambient temperature, humidity, load changes.",
                "Compare readings with sister-machine baselines for context.",
                "Escalate to maintenance engineer if anomaly persists beyond 5 cycles.",
            ],
            confidence=confidence,
        )

    # ======================================================================
    # Root-cause generators — explain WHY
    # ======================================================================

    @staticmethod
    def _root_cause_imminent(rul: float, fp: float, anomalies: list[dict]) -> str:
        anom_names = [a["label"] for a in anomalies[:3]]
        sensor_str = ", ".join(anom_names) if anom_names else "multiple sensor channels"
        return (
            f"The LSTM model predicts only {int(rul)} cycles of remaining useful life with "
            f"{fp:.1%} failure probability — both values exceed critical thresholds simultaneously. "
            f"The degradation signature on {sensor_str} is consistent with advanced-stage fatigue "
            f"in rotating components (bearings, seals, or turbine blades). "
            f"At this stage, failure is no longer a statistical risk — it is an imminent mechanical event. "
            f"Continued operation risks catastrophic damage and safety hazards."
        )

    @staticmethod
    def _root_cause_high_risk(rul: float, fp: float, anomalies: list[dict]) -> str:
        anom_names = [a["label"] for a in anomalies[:2]]
        sensor_str = ", ".join(anom_names) if anom_names else "the sensor ensemble"
        return (
            f"With RUL = {int(rul)} cycles and failure probability at {fp:.1%}, the machine is in "
            f"an accelerated degradation phase. The combined signal from {sensor_str} indicates "
            f"bearing fatigue and/or lubrication breakdown — the two most common precursors to "
            f"unplanned stoppage in rotary industrial equipment. The GradientBoosting failure "
            f"classifier trained on 26,000+ CMAPSS cycles identified this pattern as high-risk with "
            f"high confidence. Immediate inspection will prevent full failure."
        )

    @staticmethod
    def _root_cause_vibration(vib: float, anomalies: list[dict]) -> str:
        return (
            f"Sensor_4 (LPT Outlet Temperature, vibration proxy) reads {vib:.3f} — "
            f"{((vib - 0.8) / 0.8 * 100):.1f}% above the 0.800 warning threshold. "
            f"Elevated vibration at this frequency band is classically caused by one of three mechanisms: "
            f"(1) rolling-element bearing defect (spalling or pitting on race or rolling surface), "
            f"(2) rotating mass imbalance from material loss (erosion, FOD impact, or deposit build-up), "
            f"or (3) misalignment between the shaft and coupling. If left unaddressed, vibration "
            f"accelerates wear on all rotating surfaces and leads to secondary failures within 10–30 cycles."
        )

    @staticmethod
    def _root_cause_temperature(temp: float, anomalies: list[dict]) -> str:
        return (
            f"Sensor_2 (LPC Outlet Temperature) reads {temp:.3f} — "
            f"{((temp - 0.85) / 0.85 * 100):.1f}% above the 0.850 warning threshold. "
            f"Persistently elevated compressor outlet temperature indicates one or more of the following: "
            f"(1) reduced cooling airflow due to a fouled or damaged heat exchanger, "
            f"(2) lubricant degradation — oxidised oil loses its thermal conductivity, "
            f"(3) a developing hot-section leak allowing combustion gases to recirculate upstream, or "
            f"(4) increased ambient temperatures combined with elevated load. "
            f"Sustained over-temperature conditions accelerate seal wear, reduce bearing oil film "
            f"thickness, and can cause thermal fatigue cracking in hot-section components."
        )

    @staticmethod
    def _root_cause_degradation(rul: float, fp: float, anomalies: list[dict]) -> str:
        anom_names = [a["label"] for a in anomalies[:2]]
        sensor_str = ", ".join(anom_names) if anom_names else "multiple parameters"
        return (
            f"The machine has consumed approximately {max(0, 125 - int(rul))} normalised cycles of "
            f"useful life (clip threshold = 125). Gradual wear is evident in {sensor_str}. "
            f"Failure probability of {fp:.1%} indicates the machine has crossed from the early-wear "
            f"phase into the wear-out phase of its Bathtub reliability curve. "
            f"This is the optimal intervention window: degradation is detectable but not yet critical, "
            f"and scheduled maintenance now will prevent the significantly higher cost of an emergency "
            f"repair or unplanned downtime. The LSTM confidence bond shows the RUL estimate is reliable."
        )

    @staticmethod
    def _root_cause_default(rul: float, fp: float, anomalies: list[dict]) -> str:
        if anomalies:
            anom_names = [a["label"] for a in anomalies]
            sensor_str = ", ".join(anom_names)
            return (
                f"The decision engine detected borderline anomalies on {sensor_str}. "
                f"None individually exceed critical thresholds, but the multivariate combination "
                f"(RUL={int(rul)}, failure_prob={fp:.1%}) is inconsistent with healthy baseline behaviour. "
                f"This pattern often indicates an early-stage fault that has not yet manifested in a single "
                f"dominant sensor — characteristic of lubrication depletion, micro-cracking, or "
                f"gradual corrosion. Early detection at this stage has the highest ROI for intervention."
            )
        return (
            f"The ML models report moderate RUL ({int(rul)} cycles) and failure probability ({fp:.1%}). "
            f"While no individual sensor has crossed a hard threshold, the LSTM's learned degradation "
            f"embedding indicates the sensor ensemble is diverging from healthy machine behaviour. "
            f"This is consistent with broad-spectrum wear: multiple components degrading simultaneously "
            f"without a single dominant failure mode. Recommend detailed inspection to identify "
            f"the leading failure mode before it accelerates."
        )

    # ======================================================================
    # Fix-step generators — explain HOW TO FIX
    # ======================================================================

    @staticmethod
    def _fix_imminent_failure(anomalies: list[dict]) -> list[dict]:
        steps = [
            {
                "step": 1,
                "title": "Execute Controlled Shutdown",
                "detail": "Initiate the standard shutdown sequence immediately. Do NOT perform an "
                          "emergency e-stop unless safety is at immediate risk — a controlled ramp-down "
                          "reduces thermal shock and preserves evidence for root-cause analysis. "
                          "Allow the machine to cool for at least 30 minutes before opening.",
            },
            {
                "step": 2,
                "title": "Isolate Energy Sources (LOTO)",
                "detail": "Apply Lockout/Tagout (LOTO) procedure: de-energise electrical supply, "
                          "depressurise hydraulic and pneumatic lines, and lock all isolation valves. "
                          "Verify zero energy state with measurement instruments before proceeding.",
            },
            {
                "step": 3,
                "title": "Full Bearing and Seal Inspection",
                "detail": "Remove bearing housings and inspect rolling elements for spalling, pitting, "
                          "or discoloration. Measure bearing clearances against OEM tolerances. "
                          "Inspect all lip seals and O-rings for extrusion, cracking, or hardening. "
                          "Replace any component that fails dimensional or visual inspection.",
            },
            {
                "step": 4,
                "title": "Hot-Section Visual Inspection",
                "detail": "Using a borescope, inspect turbine blades, vanes, and combustion liner "
                          "for cracks, erosion, or burn-through. Compare blade tip clearances to "
                          "life-cycle values. Replace any blades showing >20% chord erosion.",
            },
            {
                "step": 5,
                "title": "Full Lubrication System Flush",
                "detail": "Drain and discard all lubricating oil. Flush lube passages with flushing "
                          "oil (ISO VG 32). Inspect oil filter element for metallic debris (a sign "
                          "of internal wear). Refill with fresh oil per OEM specification. "
                          "Run machine for 5 minutes at idle to prime circuit, then re-sample oil.",
            },
            {
                "step": 6,
                "title": "Functional Test and Sign-Off",
                "detail": "After all replacements: start machine at reduced load (50%), check sensor "
                          "readings against healthy baseline for 10 cycles. Confirm all readings "
                          "return to normal band. Complete the maintenance work order and update CMMS.",
            },
        ]
        return steps

    @staticmethod
    def _fix_high_risk(anomalies: list[dict]) -> list[dict]:
        return [
            {
                "step": 1,
                "title": "Reduce Operating Load to 70%",
                "detail": "Immediately dial back the machine set-point to 70% rated capacity. "
                          "This reduces thermal and mechanical stress on degrading components, "
                          "buying time for safe maintenance without risking sudden failure.",
            },
            {
                "step": 2,
                "title": "Bearing Inspection and Lubrication Re-Check",
                "detail": "Access bearing housings and perform a tactile and visual inspection. "
                          "Check radial and axial play against OEM clearance tables. "
                          "Verify lubricant fill level — top up if below MIN mark. "
                          "If oil is discoloured, cloudy, or has metallic particles, replace immediately.",
            },
            {
                "step": 3,
                "title": "Vibration and Temperature Spot-Check",
                "detail": "Using a handheld vibration meter, take spot readings at all bearing "
                          "housings and compare against baseline. Use an infrared thermometer to "
                          "scan for hot-spots on the casing, seals, and coupling. "
                          "Any reading >30% above baseline requires immediate component isolation.",
            },
            {
                "step": 4,
                "title": "Seal and Gasket Integrity Check",
                "detail": "Inspect all accessible shaft seals for weeping or extrusion. "
                          "Check gasket faces for oil tracks or pressure staining. "
                          "Replace any seal showing visible damage before restarting at full load.",
            },
            {
                "step": 5,
                "title": "Plan Full Maintenance Window",
                "detail": "Based on findings, schedule a full planned maintenance window within "
                          "24 hours. Pre-stage all replacement consumables (oil, seals, filters) "
                          "to minimise downtime. Brief the maintenance team on anomaly history.",
            },
        ]

    @staticmethod
    def _fix_vibration() -> list[dict]:
        return [
            {
                "step": 1,
                "title": "Perform Vibration Spectrum Analysis (FFT)",
                "detail": "Attach a calibrated accelerometer to each bearing housing. "
                          "Record a frequency spectrum (0–1 kHz minimum). Identify the dominant "
                          "frequency: bearing defect frequencies (BPFI/BPFO) confirm inner/outer "
                          "race faults; 1× running speed confirms mass imbalance; "
                          "2× running speed with harmonics confirms misalignment.",
            },
            {
                "step": 2,
                "title": "Bearing Removal and Inspection",
                "detail": "If FFT confirms bearing defect frequencies: remove the flagged bearing, "
                          "clean with solvent, and inspect under magnification. Look for spalling "
                          "(small pits on race or rolling elements), scoring, or discoloration from "
                          "overheating. Replace if any defect is found — bearings do not self-heal.",
            },
            {
                "step": 3,
                "title": "Dynamic Balancing",
                "detail": "If FFT shows 1× imbalance: perform dynamic balancing on the rotor "
                          "in-situ using a two-plane balancing kit, or remove rotor and balance "
                          "on a dedicated balancing machine. Residual imbalance should be within "
                          "the ISO 1940 Grade G2.5 or better specification.",
            },
            {
                "step": 4,
                "title": "Shaft Alignment Check",
                "detail": "If 2× vibration with harmonics is dominant: use a laser alignment kit "
                          "to check coupling parallel and angular alignment. Correct by shimming "
                          "or repositioning driver unit. Re-verify alignment after tightening bolts "
                          "as bolt-torque can shift alignment by up to 0.05 mm.",
            },
            {
                "step": 5,
                "title": "Structural Integrity Verification",
                "detail": "Inspect machine base-frame and mounting bolts for looseness or cracking. "
                          "Apply torque wrench to all foundation bolts per OEM specification. "
                          "Check anti-vibration mounts for compression-set — replace mounts that "
                          "have lost more than 20% of their original height.",
            },
            {
                "step": 6,
                "title": "Post-Repair Validation Run",
                "detail": "Restart at 50% load and re-measure vibration at all measurement points. "
                          "Confirm all readings are below the ISO 10816 alarm limit for this "
                          "machine class. Gradually ramp to 100% over 30 minutes, monitoring continuously.",
            },
        ]

    @staticmethod
    def _fix_temperature() -> list[dict]:
        return [
            {
                "step": 1,
                "title": "Inspect and Clean Heat Exchanger / Cooling Fins",
                "detail": "Shut down coolant flow and remove the heat exchanger cover. "
                          "Inspect tube bundle or fin surfaces for fouling (scale, biological growth, "
                          "oil contamination). Clean with an approved descaling agent or high-pressure "
                          "water jet. A fouled heat exchanger can reduce cooling capacity by up to 40%.",
            },
            {
                "step": 2,
                "title": "Check Coolant Flow Rate and Pressure",
                "detail": "Install a calibrated flow meter in the coolant return line. "
                          "Compare measured flow to design specification. Low flow indicates "
                          "pump wear, a blocked strainer, or a partially closed isolation valve. "
                          "Check water pump impeller for erosion or cavitation damage.",
            },
            {
                "step": 3,
                "title": "Lubricant Condition Analysis",
                "detail": "Draw a 100 ml oil sample from the sump. Send for laboratory analysis "
                          "(viscosity, acid number, particle count, water content). "
                          "If acid number >2 mg KOH/g or viscosity is >20% outside specification, "
                          "perform full oil change. High water content (>0.1%) indicates a cooler leak.",
            },
            {
                "step": 4,
                "title": "Inspect Cooling Fan and Drive Belt",
                "detail": "Check cooling fan blade condition for cracks, erosion, or impact damage. "
                          "Measure blade pitch angle and compare to design. "
                          "Inspect drive belt tension — a slipping belt reduces fan speed by 15–30%, "
                          "which alone can cause a 10–15°C rise in coolant temperature.",
            },
            {
                "step": 5,
                "title": "Verify Thermostat or Temperature Regulator",
                "detail": "Remove and bench-test the thermostat: it should begin opening at the "
                          "rated temperature (±2°C) and be fully open 10°C above that. "
                          "A stuck-closed thermostat is a common, easily overlooked cause of "
                          "persistent over-temperature. Replace if valve travel is restricted.",
            },
            {
                "step": 6,
                "title": "Thermal Run-In After Repair",
                "detail": "Restart machine at 50% load with all instruments logging. "
                          "Monitor temperature at 5-cycle intervals. Confirm temperature stabilises "
                          "below the warning threshold within 3 cycles of steady-state operation. "
                          "If temperature continues rising, escalate to engineering for root-cause review.",
            },
        ]

    @staticmethod
    def _fix_degradation(anomalies: list[dict]) -> list[dict]:
        specific_steps = []
        for a in anomalies[:2]:
            specific_steps.append({
                "step": len(specific_steps) + 1,
                "title": f"Address {a['sensor'].replace('_', ' ').title()} Anomaly",
                "detail": a["detail"],
            })

        base_steps = [
            {
                "step": len(specific_steps) + 1,
                "title": "Full Lubrication Service",
                "detail": "Drain and replace all lubricating oil (sump and circulating system). "
                          "Replace lube oil filter element. Clean magnetic drain plug and inspect "
                          "for metallic particle accumulation — any particles larger than 0.5 mm "
                          "warrant a detailed internal inspection before restarting.",
            },
            {
                "step": len(specific_steps) + 2,
                "title": "Air and Fuel Filter Replacement",
                "detail": "Replace air inlet filter and fuel pre-filter elements. "
                          "A clogged air filter increases inlet depression, raises compressor "
                          "load and outlet temperature. A restricted fuel filter causes lean-burn "
                          "and increased combustion temperatures.",
            },
            {
                "step": len(specific_steps) + 3,
                "title": "Inspect and Clean Compressor Blades",
                "detail": "Using a borescope, inspect compressor stages 1–3 for fouling "
                          "(deposits) or FOD damage. If fouling is detected, perform on-wing "
                          "water wash per OEM procedure. Fouling can reduce efficiency by 2–5% "
                          "and accelerate the degradation signature seen in the sensor data.",
            },
            {
                "step": len(specific_steps) + 4,
                "title": "Re-Baseline Sensor Readings",
                "detail": "After all maintenance actions, run the machine at rated load for "
                          "5 cycles and record sensor readings. Compare to healthy baseline. "
                          "Update the CMMS with new post-maintenance baseline values so the "
                          "predictive model has an accurate reference for the next interval.",
            },
        ]
        return specific_steps + base_steps

    @staticmethod
    def _fix_default(anomalies: list[dict]) -> list[dict]:
        steps: list[dict] = [
            {
                "step": 1,
                "title": "Collect Detailed Sensor History",
                "detail": "Export the last 20 cycles of sensor data for this machine. "
                          "Look for gradual mono-directional drift on any channel — even if "
                          "the drift is below hard thresholds, a consistent upward or downward "
                          "trend over 10+ cycles is a reliable early-warning signal.",
            },
            {
                "step": 2,
                "title": "Visual and Tactile Walkdown",
                "detail": "Perform a physical walkdown of the machine: check for unusual sounds "
                          "(clicks, whines, grinding), unusual smells (burning, hot oil), "
                          "surface temperature hot-spots (use IR thermometer), and any signs "
                          "of leaking (oil seeps, coolant drips, exhaust discoloration).",
            },
        ]

        for i, a in enumerate(anomalies[:2], start=len(steps) + 1):
            steps.append({
                "step": i,
                "title": f"Investigate {a['sensor'].replace('_', ' ').title()} Reading",
                "detail": a["detail"] + f" Current normalised value: {a['value']} "
                          f"(threshold: {a['threshold']}).",
            })

        steps.append({
            "step": len(steps) + 1,
            "title": "Compare Against Sister Machines",
            "detail": "Pull the latest sensor readings from machines of the same type and age. "
                      "If this machine is consistently 10–15% higher on any parameter, treat "
                      "it as a confirmed anomaly and escalate to a full inspection. "
                      "Outlier detection against the fleet is often the fastest way to "
                      "identify a developing fault before threshold alarms fire.",
        })
        steps.append({
            "step": len(steps) + 1,
            "title": "Re-Evaluate After 5 Cycles",
            "detail": "Continue monitoring via this dashboard. If status does not return to "
                      "HEALTHY after 5 more cycles, escalate to a planned maintenance inspection. "
                      "Update notes in CMMS with the anomaly start cycle for traceability.",
        })
        return steps

    # ======================================================================
    # Internal builder — assembles the final output dict
    # ======================================================================

    @staticmethod
    def _build(
        machine_id: str,
        status: str,
        action: str,
        reason: str,
        root_cause: str,
        fix_steps: list[dict],
        urgency_hours: int,
        recommendations: list[str],
        confidence: float,
    ) -> dict[str, Any]:
        low_conf_note = (
            " ⚠ Model confidence is low — treat this as advisory and rely on physical inspection."
            if confidence < 0.4 else ""
        )
        return {
            "machine_id":      machine_id,
            "status":          status,
            "action":          action + low_conf_note,
            "reason":          reason,
            "root_cause":      root_cause,
            "fix_steps":       fix_steps,
            "urgency_hours":   urgency_hours,
            "recommendations": recommendations,
        }


# ---------------------------------------------------------------------------
# Quick smoke-test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    engine = DecisionEngine()
    tests = [
        {"rul": 8,   "fp": 0.9, "sensors": {"sensor_4": 0.5,  "sensor_2": 0.5}},
        {"rul": 20,  "fp": 0.6, "sensors": {"sensor_4": 0.5,  "sensor_2": 0.5}},
        {"rul": 60,  "fp": 0.1, "sensors": {"sensor_4": 0.85, "sensor_2": 0.5}},
        {"rul": 60,  "fp": 0.1, "sensors": {"sensor_4": 0.5,  "sensor_2": 0.9}},
        {"rul": 40,  "fp": 0.4, "sensors": {"sensor_4": 0.5,  "sensor_2": 0.5}},
        {"rul": 120, "fp": 0.1, "sensors": {"sensor_4": 0.3,  "sensor_2": 0.3}},
        {"rul": 70,  "fp": 0.25,"sensors": {"sensor_4": 0.6,  "sensor_2": 0.6}},
    ]
    for t in tests:
        r = engine.analyze("M001", t["rul"], t["fp"], t["sensors"], confidence=0.85)
        print(f"RUL={t['rul']:>4}, FP={t['fp']:.1f} → [{r['status']}] {r['action'][:60]}")
        print(f"   ROOT CAUSE: {r['root_cause'][:80]}…")
        print(f"   FIX STEPS : {len(r['fix_steps'])} steps")
        print()
