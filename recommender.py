# =========================
# recommender.py
# =========================

# Import libraries
import pandas as pd                  # For data loading and manipulation
import numpy as np                   # For numeric array operations
from sklearn.metrics.pairwise import cosine_similarity  # For measuring similarity between two profiles

# =========================
# Step 1: Define "ideal" course profiles
# =========================
# These represent the "perfect" student for each course category
# The order of values MUST match the order of features in the dataset
course_profiles = {
    "AI & ML":          [18, 19, 20, 4, 0, 0, 0, 1, 1, 1, 0, 3, 2],
    "Web Development":  [12, 13, 14, 2, 1, 5, 0, 0, 1, 1, 1, 4, 4],
    "Data Science":     [16, 17, 18, 3, 0, 2, 0, 1, 1, 1, 0, 2, 1]
}

# =========================
# Step 2: Function to load and clean dataset
# =========================
def load_data():
    """
    Loads student dataset, selects important features, 
    and converts 'yes'/'no' to 1/0 for ML processing.
    """
    # Read CSV with semicolon separator
    df = pd.read_csv("dataset/student-mat.csv", sep=";")
    
    # Select only the features we want
    selected_features = [
        'G1', 'G2', 'G3',             # Grades in 3 periods
        'studytime', 'failures', 'absences', # Academic behavior
        'schoolsup', 'famsup', 'internet', 'higher', 'activities', # Yes/No features
        'freetime', 'goout'           # Social factors
    ]
    
    # Create a copy of only selected features
    df_filtered = df[selected_features].copy()
    
    # Convert yes/no → 1/0 for binary columns
    binary_columns = ['schoolsup', 'famsup', 'internet', 'higher', 'activities']
    df_filtered[binary_columns] = df_filtered[binary_columns].replace({'yes': 1, 'no': 0})
    
    return df_filtered

# =========================
# Step 3: Function to recommend for ONE student
# =========================
def recommend_for_student(student_profile):
    """
    Given a single student's data (1 row, reshaped as 1xN array),
    find the course with the highest cosine similarity.
    """
    best_course = None
    best_score = -1  # Start with impossible low similarity
    
    # Loop through all course profiles
    for course_name, profile in course_profiles.items():
        profile_array = np.array(profile).reshape(1, -1)  # Convert list → 2D array
        score = cosine_similarity(student_profile, profile_array)[0][0]  # Compare student to course
        
        # Keep the course with the highest score
        if score > best_score:
            best_score = score
            best_course = course_name
    
    return best_course, best_score

# =========================
# Step 4: Function to recommend for ALL students
# =========================
def recommend_for_all_students(df_filtered):
    """
    Loops through the whole dataset and recommends a course for each student.
    Returns the DataFrame with a new column 'recommended_course'.
    """
    recommended_courses = []  # To store results for all students
    
    for _, student_row in df_filtered.iterrows():  # Loop through each student
        student_profile = student_row.values.reshape(1, -1)  # Convert to array
        course, _ = recommend_for_student(student_profile)   # Get recommendation
        recommended_courses.append(course)                   # Store the result
    
    # Add as a new column in the DataFrame
    df_filtered['recommended_course'] = recommended_courses
    return df_filtered
