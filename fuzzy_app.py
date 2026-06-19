import streamlit as st
import numpy as np
import pandas as pd
import skfuzzy as fuzz
from skfuzzy import control as ctrl
import matplotlib.pyplot as plt
from io import StringIO

# =========================
# Load and clean dataset (embedded CSV)
# =========================
@st.cache_data
def load_data():
    data = """
cgpa,pendapatan_keluarga,fakulti,sektor_pekerjaan,program
2.16,1500,ENGINEERING,DIPLOMA,DIPLOMA
2.17,1750,ENGINEERING,DIPLOMA,DIPLOMA
3.2,2500,ICT,PRIVATE,DEGREE
3.8,12000,ENGINEERING,GLC,DEGREE
2.5,5000,ECONOMICS,PUBLIC,MASTERS
3.0,7000,ARTS,NGO,DIPLOMA
"""
    df = pd.read_csv(StringIO(data))

    # Replace missing CGPA/income with median
    df['cgpa'].fillna(df['cgpa'].median(), inplace=True)
    df['pendapatan_keluarga'].replace(0, 500, inplace=True)
    df['pendapatan_keluarga'].fillna(df['pendapatan_keluarga'].median(), inplace=True)

    # Standardize faculty names
    df['fakulti'] = df['fakulti'].str.upper().str.strip()

    # Cap income
    df['pendapatan_keluarga'] = df['pendapatan_keluarga'].clip(500, 20000)

    return df

df = load_data()

# =========================
# Define fuzzy variables
# =========================
cgpa = ctrl.Antecedent(np.arange(2.0, 4.01, 0.01), 'CGPA')   # tightened range
income = ctrl.Antecedent(np.arange(500, 20001, 100), 'FamilyIncome')
program_level = ctrl.Antecedent(np.arange(0, 4.1, 1), 'ProgramLevel')  # 0–3 scale
employability = ctrl.Consequent(np.arange(0, 101, 1), 'Employability')

# Membership functions for CGPA
cgpa['Poor'] = fuzz.trimf(cgpa.universe, [2.0, 2.0, 2.5])
cgpa['Average'] = fuzz.trapmf(cgpa.universe, [2.3, 2.5, 2.8, 3.0])
cgpa['Good'] = fuzz.trapmf(cgpa.universe, [2.8, 3.0, 3.4, 3.6])
cgpa['Excellent'] = fuzz.trimf(cgpa.universe, [3.4, 4.0, 4.0])

# Membership functions for Family Income (refined ranges)
income['Low'] = fuzz.trimf(income.universe, [500, 1500, 3000])
income['Moderate'] = fuzz.trapmf(income.universe, [2500, 4000, 6000, 8000])
income['High'] = fuzz.trapmf(income.universe, [6000, 9000, 20000, 20000])

# Membership functions for Program Level
program_level['Diploma'] = fuzz.trimf(program_level.universe, [0, 0, 1])
program_level['Degree'] = fuzz.trimf(program_level.universe, [0.5, 1, 2])
program_level['Masters'] = fuzz.trimf(program_level.universe, [1.5, 2, 3])
program_level['PhD'] = fuzz.trimf(program_level.universe, [2.5, 3, 3])

# Membership functions for Employability
employability['Low'] = fuzz.trimf(employability.universe, [0, 0, 40])
employability['Medium'] = fuzz.trimf(employability.universe, [30, 50, 70])
employability['High'] = fuzz.trimf(employability.universe, [60, 80, 100])
employability['VeryHigh'] = fuzz.trapmf(employability.universe, [80, 90, 100, 100])

# =========================
# Define fuzzy rules (knowledge-driven + fallback)
# =========================
rules = [
    # Knowledge-driven examples
    ctrl.Rule(cgpa['Good'] & income['Low'], employability['High']),
    ctrl.Rule(cgpa['Poor'] & income['Low'], employability['Low']),
    ctrl.Rule(cgpa['Excellent'] & income['High'], employability['VeryHigh']),

    # Program influence
    ctrl.Rule(cgpa['Poor'] & program_level['Diploma'], employability['Low']),
    ctrl.Rule(cgpa['Average'] & program_level['Degree'], employability['Medium']),
    ctrl.Rule(cgpa['Good'] & program_level['Masters'], employability['High']),
    ctrl.Rule(cgpa['Excellent'] & program_level['PhD'], employability['VeryHigh']),

    # General CGPA influence
    ctrl.Rule(cgpa['Poor'], employability['Low']),
    ctrl.Rule(cgpa['Average'], employability['Medium']),
    ctrl.Rule(cgpa['Good'], employability['High']),
    ctrl.Rule(cgpa['Excellent'], employability['VeryHigh']),

    # Fallback rules
    ctrl.Rule(cgpa['Average'] & income['Moderate'], employability['Medium']),
    ctrl.Rule(cgpa['Poor'] & income['Moderate'], employability['Low']),
    ctrl.Rule(cgpa['Average'] & income['High'], employability['Medium'])
]

employability_ctrl = ctrl.ControlSystem(rules)
employability_sim = ctrl.ControlSystemSimulation(employability_ctrl)

# =========================
# Faculty & Sector weights
# =========================
faculty_weights = {
    "ENGINEERING": 1.0,
    "ICT": 0.9,
    "ECONOMICS": 0.85,
    "ARTS": 0.75
}

sector_weights = {
    "PRIVATE": 1.0,
    "PUBLIC": 0.9,
    "GLC": 0.85,
    "NGO": 0.8
}

# =========================
# Interactive inputs
# =========================
st.title("Graduate Employability Predictor (Fuzzy Logic System)")

cgpa_input = st.slider("Enter CGPA", 2.0, 4.0, 3.2, 0.01)
income_input = st.slider("Enter Family Income (RM)", 500, 20000, 2500, 100)
faculty_input = st.selectbox("Select Faculty", ["Engineering", "ICT", "Economics", "Arts"])
sector_input = st.selectbox("Select Employment Sector", ["Public", "Private", "NGO", "GLC"])
program_input = st.selectbox("Select Program Level", ["Diploma", "Degree", "Masters", "PhD"])

# Map program to numeric scale
program_map = {"Diploma": 0, "Degree": 1, "Masters": 2, "PhD": 3}

# =========================
# Compute fuzzy output
# =========================
employability_sim.input['CGPA'] = cgpa_input
employability_sim.input['FamilyIncome'] = income_input
employability_sim.input['ProgramLevel'] = program_map[program_input]
employability_sim.compute()

score = employability_sim.output.get('Employability', None)

if score is not None:
    faculty_factor = faculty_weights.get(faculty_input.upper(), 0.8)
    sector_factor = sector_weights.get(sector_input.upper(), 0.8)
    score_adjusted = score * faculty_factor * sector_factor

    st.write(f"Predicted Employability Score: {score_adjusted:.2f}")

    if score_adjusted < 40:
        st.error("Low Employability")
    elif score_adjusted < 70:
        st.warning("Medium Employability")
    elif score_adjusted < 85:
        st.success("High Employability")
    else:
        st.success("Very High Employability")

    st.write(f"Faculty chosen: {faculty_input}")
    st.write(f"Preferred Employment Sector: {sector_input}")
    st.write(f"Program chosen: {program_input}")
else:
    st.error("⚠️ Unable to compute employability — please adjust input values within valid ranges.")

# =========================
# Visualize membership functions
# =========================
if st.checkbox("Show membership functions"):
    fig, ax = plt.subplots()
    for label in cgpa.terms:
        ax.plot(cgpa.universe, cgpa[label].mf, label=f"CGPA {label}")
    ax.legend()
    st.pyplot(fig)

    fig, ax = plt.subplots()
    for label in income.terms:
        ax.plot(income.universe, income[label].mf, label=f"Income {label}")
    ax.legend()
    st.pyplot(fig)

    fig, ax = plt.subplots()
    for label in program_level.terms:
        ax.plot(program_level.universe, program_level[label].mf, label=f"Program {label}")
    ax.legend()
    st.pyplot(fig)

    fig, ax = plt.subplots()
    for label in employability.terms:
        ax.plot(employability.universe, employability[label].mf, label=f"Employability {label}")
    ax.legend()
    st.pyplot(fig)

# =========================
# Step 5: Data-Driven Approach (Fuzzy C-Means)
# =========================
st.header("Step 5: Data-Driven Approach (Fuzzy C-Means)")

# Normalize program names to match program_map keys
df['program'] = df['program'].str.capitalize()

# Prepare data for clustering: CGPA, Family Income, Program (numeric)
program_map = {"Diploma": 0, "Degree": 1, "Masters": 2, "PhD": 3}
df['program_num'] = df['program'].map(program_map)

data = np.vstack([
    df['cgpa'].values,
    df['pendapatan_keluarga'].values,
    df['program_num'].values
])

# Run Fuzzy C-Means clustering
n_clusters = 3  # you can experiment with 3–4 clusters
cntr, u, u0, d, jm, p, fpc = fuzz.cluster.cmeans(
    data, c=n_clusters, m=2, error=0.005, maxiter=1000, init=None
)

# Assign cluster labels based on max membership
cluster_labels = np.argmax(u, axis=0)
df['Cluster'] = cluster_labels

st.write("Fuzzy C-Means clustering results:")
st.write(df[['cgpa', 'pendapatan_keluarga', 'program', 'Cluster']])

st.write(f"Partition Coefficient (FPC): {fpc:.3f} — closer to 1 means better clustering")

# =========================
# Visualize clusters
# =========================
fig, ax = plt.subplots()
scatter = ax.scatter(df['cgpa'], df['pendapatan_keluarga'],
                     c=df['Cluster'], cmap='viridis')
ax.set_xlabel("CGPA")
ax.set_ylabel("Family Income")
ax.set_title("Graduate Clusters (FCM)")
st.pyplot(fig)

# =========================
# Step 6: Integrate & Test Workflow
# =========================
st.header("Step 6: Integrate & Test Workflow")

# Example: test with sample student data (from Excel or embedded dataset)
sample_students = [
    {"cgpa": 3.2, "income": 2500, "program": "Degree", "faculty": "Engineering", "sector": "Private"},
    {"cgpa": 2.3, "income": 1500, "program": "Diploma", "faculty": "Arts", "sector": "NGO"},
    {"cgpa": 3.8, "income": 12000, "program": "Masters", "faculty": "ICT", "sector": "GLC"}
]

results = []
for student in sample_students:
    employability_sim.input['CGPA'] = student["cgpa"]
    employability_sim.input['FamilyIncome'] = student["income"]
    employability_sim.input['ProgramLevel'] = program_map[student["program"]]
    employability_sim.compute()
    score = employability_sim.output['Employability']
    faculty_factor = faculty_weights.get(student["faculty"].upper(), 0.8)
    sector_factor = sector_weights.get(student["sector"].upper(), 0.8)
    score_adjusted = score * faculty_factor * sector_factor
    results.append({**student, "score": score_adjusted})

# Show predictions table
st.write("Sample Student Predictions:")
st.write(pd.DataFrame(results))

# Visualize prediction scores by program
fig, ax = plt.subplots()
ax.bar([s["program"] for s in results], [s["score"] for s in results], color="skyblue")
ax.set_ylabel("Employability Score")
ax.set_title("Predicted Employability by Program")
st.pyplot(fig)

# Heatmap visualization (CGPA vs Income vs Score)
fig, ax = plt.subplots()
scatter = ax.scatter(df['cgpa'], df['pendapatan_keluarga'],
                     c=df['Cluster'], cmap='viridis', s=100)
ax.set_xlabel("CGPA")
ax.set_ylabel("Family Income")
ax.set_title("Clusters with FCM (Step 5)")
st.pyplot(fig)

# =========================
# Step 6 (extra): Continuous Heatmap Surface
# =========================
cgpa_range = np.linspace(2.0, 4.0, 40)
income_range = np.linspace(500, 20000, 40)

heatmap_scores = np.zeros((len(cgpa_range), len(income_range)))

for i, cg in enumerate(cgpa_range):
    for j, inc in enumerate(income_range):
        employability_sim.input['CGPA'] = cg
        employability_sim.input['FamilyIncome'] = inc
        employability_sim.input['ProgramLevel'] = program_map["Degree"]  # fixed program level for visualization
        employability_sim.compute()
        score = employability_sim.output['Employability']
        heatmap_scores[i, j] = score

# Plot heatmap
fig, ax = plt.subplots()
c = ax.imshow(heatmap_scores, origin='lower',
              extent=[income_range.min(), income_range.max(), cgpa_range.min(), cgpa_range.max()],
              aspect='auto', cmap='viridis')
ax.set_xlabel("Family Income (RM)")
ax.set_ylabel("CGPA")
ax.set_title("Employability Score Heatmap (Program = Degree)")
fig.colorbar(c, ax=ax, label="Employability Score")
st.pyplot(fig)

# =========================
# Step 7: Performance Evaluation (Console Output)
# =========================

import numpy as np

# Rescale cluster labels (0–max cluster) to 0–100 so they match employability scores
y_true = np.array(df['Cluster']) * (100 / df['Cluster'].max())
y_pred = []

for i in range(len(df)):
    employability_sim.input['CGPA'] = df.iloc[i]['cgpa']
    employability_sim.input['FamilyIncome'] = df.iloc[i]['pendapatan_keluarga']
    employability_sim.input['ProgramLevel'] = df.iloc[i]['program_num']
    employability_sim.compute()
    y_pred.append(employability_sim.output['Employability'])

y_pred = np.array(y_pred)
df['PredictedEmployability'] = y_pred

# Compute metrics manually
rmse = np.sqrt(np.mean((y_true - y_pred)**2))
mae = np.mean(np.abs(y_true - y_pred))
ss_res = np.sum((y_true - y_pred)**2)
ss_tot = np.sum((y_true - np.mean(y_true))**2)
r2 = 1 - (ss_res / ss_tot)

# Print results to command window
print("=== Performance Evaluation ===")
print(f"RMSE: {rmse:.3f}")
print(f"MAE: {mae:.3f}")
print(f"R²: {r2:.3f}")

# Best/Worst case analysis
errors = np.abs(y_true - y_pred)
best_idx = np.argmin(errors)
worst_idx = np.argmax(errors)

print("\nBest State (lowest error):")
print(df.iloc[best_idx].to_dict())

print("\nWorst State (highest error):")
print(df.iloc[worst_idx].to_dict())


# =========================
# Step 8: Agentic Memory & Reflection
# =========================
st.header("Step 8: Agentic Memory & Reflection")

# Example experience log
experience_log = []

# Log an adjustment action
experience_log.append({
    "timestamp": pd.Timestamp.now(),
    "action": "Adjusted Income MF threshold",
    "result": "Accuracy improved by +8%"
})

# Log a failure scenario
experience_log.append({
    "timestamp": pd.Timestamp.now(),
    "action": "Opened rules too early",
    "result": "Prediction unstable, rejected modification"
})

st.write("Agent Experience Log:")
st.write(pd.DataFrame(experience_log))