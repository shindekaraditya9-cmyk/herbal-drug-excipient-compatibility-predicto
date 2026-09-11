import React, { useState, useMemo } from "react";

// ---- Trained logistic regression (scikit-learn) ----
// Trained on a 400-pair synthetic-but-chemically-motivated dataset.
// Test accuracy: 93%. Replace with real literature-derived data before
// using this for the actual thesis submission.
const SCALER_MEAN = [0.3, 2.4986098325114208, 10.071091043703568, 0.5470151847271881];
const SCALER_SCALE = [0.4582575694955854, 1.467158631736597, 5.929234754536147, 0.26002192151936754];
const COEF = [1.6586751549572063, 1.9207411619190877, 1.9183747046082205, 0.07992246428423255];
const INTERCEPT = 4.260786997046487;

function sigmoid(z) {
  return 1 / (1 + Math.exp(-z));
}

function predict({ clash, polarity, meltShift, ratio }) {
  const raw = [clash ? 1 : 0, polarity, meltShift, ratio];
  const scaled = raw.map((v, i) => (v - SCALER_MEAN[i]) / SCALER_SCALE[i]);
  const contributions = scaled.map((v, i) => v * COEF[i]);
  const z = contributions.reduce((a, b) => a + b, 0) + INTERCEPT;
  const p = sigmoid(z);
  return { probIncompatible: p, contributions };
}

const FEATURE_LABELS = [
  "Functional-group clash",
  "Polarity mismatch",
  "Melting-point shift",
  "Mixture ratio",
];

// Real published case studies, mapped onto this model's inputs, so the
// prediction can be checked against an actual literature finding.
const EXAMPLES = [
  {
    name: "Curcumin + HPMC",
    finding: "DSC/FTIR reported no new peaks and high compatibility",
    source: "Foods 2024, 13, 2022 (curcumin controlled-release tablets)",
    values: { clash: false, polarity: 1.0, meltShift: 2, ratio: 0.5 },
  },
  {
    name: "Curcumin + HPMCAS",
    finding: "FTIR/thermal analysis reported strong interaction; curcumin melting point depressed",
    source: "Int. J. Pharm. 2023 (curcumin–HPMCAS interaction study)",
    values: { clash: true, polarity: 1.2, meltShift: 14, ratio: 0.5 },
  },
  {
    name: "Kaempferol + Mg stearate",
    finding: "Borderline: DSC suggested a possible interaction, but FTIR showed none — a reminder that a single technique can mislead",
    source: "Compatibility study of Kaempferol (QPF) with common solid-dosage excipients",
    values: { clash: false, polarity: 1.5, meltShift: 4, ratio: 0.5 },
  },
];

export default function CompatibilityPredictor() {
  const [clash, setClash] = useState(false);
  const [polarity, setPolarity] = useState(1.5);
  const [meltShift, setMeltShift] = useState(4);
  const [ratio, setRatio] = useState(0.5);
  const [activeExample, setActiveExample] = useState(null);

  const result = useMemo(
    () => predict({ clash, polarity, meltShift, ratio }),
    [clash, polarity, meltShift, ratio]
  );

  const pct = Math.round(result.probIncompatible * 100);
  const isIncompatible = result.probIncompatible >= 0.5;
  const maxAbsContribution = Math.max(...result.contributions.map((c) => Math.abs(c)), 0.01);

  return (
    <div style={styles.page}>
      <div style={styles.wrap}>
        <header style={styles.header}>
          <div style={styles.eyebrowRow}>
            <span style={styles.dot} />
            <span style={styles.eyebrow}>Demo model · logistic regression</span>
          </div>
          <h1 style={styles.title}>Herbal Drug–Excipient Compatibility Predictor</h1>
          <p style={styles.subtitle}>
            Adjust the physicochemical inputs below to see how the trained
            model classifies a drug–excipient pair as compatible or
            incompatible, the way FTIR/DSC would confirm in the lab.
          </p>

          <div style={styles.presetRow}>
            <span style={styles.presetLabel}>Published case studies</span>
            <div style={styles.presetButtons}>
              {EXAMPLES.map((ex) => (
                <button
                  key={ex.name}
                  onClick={() => {
                    setClash(ex.values.clash);
                    setPolarity(ex.values.polarity);
                    setMeltShift(ex.values.meltShift);
                    setRatio(ex.values.ratio);
                    setActiveExample(ex.name);
                  }}
                  style={{
                    ...styles.presetButton,
                    borderColor: activeExample === ex.name ? "#8a4a2e" : "#e6dcc8",
                    background: activeExample === ex.name ? "#f0e5d8" : "#fffdf8",
                  }}
                >
                  {ex.name}
                </button>
              ))}
            </div>
            {activeExample && (
              <p style={styles.exampleNote}>
                <strong>Literature finding:</strong>{" "}
                {EXAMPLES.find((e) => e.name === activeExample).finding} —{" "}
                <em>{EXAMPLES.find((e) => e.name === activeExample).source}</em>
              </p>
            )}
          </div>
        </header>

        <div style={styles.grid}>
          <section style={styles.panel}>
            <h2 style={styles.panelTitle}>Inputs</h2>

            <label style={styles.toggleRow}>
              <span>
                <span style={styles.label}>Functional-group clash</span>
                <span style={styles.hint}>
                  e.g. reducing-sugar excipient + primary-amine drug (Maillard-type)
                </span>
              </span>
              <button
                onClick={() => {
                  setClash(!clash);
                  setActiveExample(null);
                }}
                style={{
                  ...styles.toggle,
                  background: clash ? "#8a4a2e" : "#e4ddd0",
                }}
                aria-pressed={clash}
              >
                <span
                  style={{
                    ...styles.toggleKnob,
                    transform: clash ? "translateX(20px)" : "translateX(0px)",
                  }}
                />
              </button>
            </label>

            <SliderField
              label="Polarity mismatch"
              hint="|logP(drug) − polarity index(excipient)|"
              value={polarity}
              min={0}
              max={5}
              step={0.1}
              unit=""
              onChange={(v) => {
                setPolarity(v);
                setActiveExample(null);
              }}
            />

            <SliderField
              label="Melting-point shift"
              hint="DSC peak shift, drug alone vs. physical mixture"
              value={meltShift}
              min={0}
              max={20}
              step={0.5}
              unit="°C"
              onChange={(v) => {
                setMeltShift(v);
                setActiveExample(null);
              }}
            />

            <SliderField
              label="Mixture ratio"
              hint="drug : excipient, by weight"
              value={ratio}
              min={0.1}
              max={1}
              step={0.05}
              unit=""
              onChange={(v) => {
                setRatio(v);
                setActiveExample(null);
              }}
            />
          </section>

          <section style={styles.panel}>
            <h2 style={styles.panelTitle}>Prediction</h2>

            <div style={styles.resultCard}>
              <div
                style={{
                  ...styles.resultBadge,
                  background: isIncompatible ? "#7a2e22" : "#2e5f4f",
                }}
              >
                {isIncompatible ? "Incompatible" : "Compatible"}
              </div>
              <div style={styles.resultMeta}>
                {pct}% probability of incompatibility
              </div>
              <div style={styles.barTrack}>
                <div
                  style={{
                    ...styles.barFill,
                    width: `${pct}%`,
                    background: isIncompatible ? "#7a2e22" : "#2e5f4f",
                  }}
                />
              </div>
            </div>

            <h3 style={styles.subheading}>Feature contribution</h3>
            <p style={styles.hintBlock}>
              How much each input pushed the prediction toward
              incompatible (right, warm) or compatible (left, teal).
            </p>
            <div style={styles.contribList}>
              {FEATURE_LABELS.map((name, i) => {
                const c = result.contributions[i];
                const widthPct = (Math.abs(c) / maxAbsContribution) * 50;
                return (
                  <div key={name} style={styles.contribRow}>
                    <span style={styles.contribLabel}>{name}</span>
                    <div style={styles.contribTrack}>
                      <div style={styles.contribCenterline} />
                      <div
                        style={{
                          ...styles.contribBar,
                          width: `${widthPct}%`,
                          background: c >= 0 ? "#7a2e22" : "#2e5f4f",
                          left: c >= 0 ? "50%" : `${50 - widthPct}%`,
                        }}
                      />
                    </div>
                  </div>
                );
              })}
            </div>
          </section>
        </div>

        <footer style={styles.footer}>
          Trained on a 400-pair synthetic dataset built from chemically
          plausible ranges (test accuracy 93%) — for concept demonstration
          to your mentor. The thesis model will retrain on real
          literature-derived FTIR/DSC compatibility data for herbal actives.
        </footer>
      </div>
    </div>
  );
}

function SliderField({ label, hint, value, min, max, step, unit, onChange }) {
  return (
    <div style={styles.field}>
      <div style={styles.fieldTop}>
        <div>
          <div style={styles.label}>{label}</div>
          <div style={styles.hint}>{hint}</div>
        </div>
        <div style={styles.valueChip}>
          {value.toFixed(1)}
          {unit}
        </div>
      </div>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange(parseFloat(e.target.value))}
        style={styles.slider}
      />
    </div>
  );
}

const styles = {
  page: {
    minHeight: "100vh",
    background: "#f6f1e7",
    color: "#2a2521",
    fontFamily:
      "'Iowan Old Style', 'Georgia', 'Charter', serif",
    padding: "40px 20px",
    boxSizing: "border-box",
  },
  wrap: { maxWidth: 880, margin: "0 auto" },
  header: { marginBottom: 32 },
  eyebrowRow: { display: "flex", alignItems: "center", gap: 8, marginBottom: 14 },
  dot: {
    width: 7,
    height: 7,
    borderRadius: "50%",
    background: "#8a4a2e",
    display: "inline-block",
  },
  eyebrow: {
    fontFamily: "'Menlo', monospace",
    fontSize: 12,
    letterSpacing: 0.3,
    color: "#7a6f5f",
  },
  title: {
    fontSize: 34,
    lineHeight: 1.15,
    margin: "0 0 12px 0",
    fontWeight: 600,
    color: "#20342c",
    maxWidth: 640,
  },
  subtitle: {
    fontSize: 16,
    lineHeight: 1.55,
    color: "#5a5248",
    maxWidth: 560,
    fontFamily: "'Iowan Old Style', Georgia, serif",
  },
  grid: {
    display: "grid",
    gridTemplateColumns: "1fr 1fr",
    gap: 24,
  },
  presetRow: { marginTop: 22 },
  presetLabel: {
    fontFamily: "'Menlo', monospace",
    fontSize: 11.5,
    letterSpacing: 0.3,
    color: "#8a8072",
    display: "block",
    marginBottom: 8,
  },
  presetButtons: { display: "flex", gap: 8, flexWrap: "wrap" },
  presetButton: {
    fontFamily: "'Iowan Old Style', Georgia, serif",
    fontSize: 13.5,
    padding: "7px 14px",
    borderRadius: 3,
    border: "1px solid #e6dcc8",
    cursor: "pointer",
    color: "#2a2521",
  },
  exampleNote: {
    marginTop: 10,
    fontSize: 13,
    color: "#5a5248",
    maxWidth: 560,
    lineHeight: 1.5,
  },
  panel: {
    background: "#fffdf8",
    border: "1px solid #e6dcc8",
    borderRadius: 4,
    padding: 24,
  },
  panelTitle: {
    fontSize: 13,
    fontFamily: "'Menlo', monospace",
    letterSpacing: 0.3,
    color: "#7a6f5f",
    margin: "0 0 20px 0",
    textTransform: "none",
  },
  field: { marginBottom: 22 },
  fieldTop: {
    display: "flex",
    justifyContent: "space-between",
    alignItems: "flex-start",
    marginBottom: 8,
    gap: 10,
  },
  label: { fontSize: 15, fontWeight: 600, color: "#2a2521" },
  hint: { fontSize: 12.5, color: "#8a8072", marginTop: 2, lineHeight: 1.4 },
  valueChip: {
    fontFamily: "'Menlo', monospace",
    fontSize: 13,
    background: "#f0e9da",
    padding: "3px 9px",
    borderRadius: 3,
    color: "#4a4236",
    whiteSpace: "nowrap",
  },
  slider: {
    width: "100%",
    accentColor: "#8a4a2e",
  },
  toggleRow: {
    display: "flex",
    justifyContent: "space-between",
    alignItems: "center",
    marginBottom: 26,
    gap: 12,
  },
  toggle: {
    width: 40,
    height: 22,
    borderRadius: 11,
    border: "none",
    position: "relative",
    cursor: "pointer",
    flexShrink: 0,
    transition: "background 0.15s ease",
  },
  toggleKnob: {
    position: "absolute",
    top: 2,
    left: 2,
    width: 18,
    height: 18,
    borderRadius: "50%",
    background: "#fffdf8",
    transition: "transform 0.15s ease",
  },
  resultCard: {
    background: "#f0e9da",
    borderRadius: 4,
    padding: "18px 20px",
    marginBottom: 24,
  },
  resultBadge: {
    display: "inline-block",
    color: "#fffdf8",
    fontSize: 14,
    fontWeight: 600,
    padding: "5px 12px",
    borderRadius: 3,
    marginBottom: 10,
  },
  resultMeta: { fontSize: 13.5, color: "#5a5248", marginBottom: 10 },
  barTrack: {
    height: 8,
    background: "#e6dcc8",
    borderRadius: 4,
    overflow: "hidden",
  },
  barFill: { height: "100%", transition: "width 0.2s ease" },
  subheading: {
    fontSize: 13,
    fontFamily: "'Menlo', monospace",
    letterSpacing: 0.3,
    color: "#7a6f5f",
    margin: "0 0 6px 0",
  },
  hintBlock: { fontSize: 12.5, color: "#8a8072", marginBottom: 14, lineHeight: 1.45 },
  contribList: { display: "flex", flexDirection: "column", gap: 12 },
  contribRow: { display: "flex", flexDirection: "column", gap: 5 },
  contribLabel: { fontSize: 12.5, color: "#4a4236" },
  contribTrack: {
    position: "relative",
    height: 8,
    background: "#f0e9da",
    borderRadius: 4,
  },
  contribCenterline: {
    position: "absolute",
    left: "50%",
    top: 0,
    bottom: 0,
    width: 1,
    background: "#d8cdb8",
  },
  contribBar: {
    position: "absolute",
    top: 0,
    bottom: 0,
    borderRadius: 4,
  },
  footer: {
    marginTop: 32,
    fontSize: 12,
    color: "#8a8072",
    borderTop: "1px solid #e6dcc8",
    paddingTop: 16,
    lineHeight: 1.6,
  },
};
