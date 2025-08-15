# =========================
# app.py
# =========================

import streamlit as st  # For creating the web app
import numpy as np      # For handling numeric input arrays

# Import our backend logic
from recommender import load_data, recommend_for_student, recommend_for_all_students

# =========================
# Step 1: Page title
# =========================
st.title("🎓 Smart Course Recommendation System")
st.write("This app suggests the most suitable course for a student based on their academic and behavioral data.")

# =========================
# Step 2: Load dataset
# =========================
df_filtered = load_data()  # Get preprocessed DataFrame

# =========================
# Step 3: Input method selection
# =========================
option = st.sidebar.radio(
    "Choose input method:", 
    ("Select from Dataset", "Enter Details Manually")
)

# =========================
# Step 4: Handle user input
# =========================
if option == "Select from Dataset":
    # Dropdown to pick student index from dataset
    student_index = st.selectbox("Select student index:", range(len(df_filtered)))
    student_profile = df_filtered.iloc[student_index].values.reshape(1, -1)

else:
    # Let user manually input all features
    user_input = []
    for feature in df_filtered.columns:
        if feature in ['schoolsup', 'famsup', 'internet', 'higher', 'activities']:
            val = st.selectbox(f"{feature} (yes=1 / no=0):", [0, 1])
        else:
            val = st.number_input(f"{feature}:", min_value=0, max_value=20, value=0)
        user_input.append(val)
    student_profile = np.array(user_input).reshape(1, -1)

# =========================
# Step 5: Show recommendation for one student
# =========================
if st.button("Recommend Course"):
    best_course, best_score = recommend_for_student(student_profile)
    st.success(f"🎯 Recommended Course: **{best_course}** (Score: {best_score:.2f})")

# =========================
# Step 6: Option to show recommendations for all students
# =========================
if st.checkbox("Show all students' recommendations"):
    df_with_rec = recommend_for_all_students(df_filtered.copy())
    st.dataframe(df_with_rec)
