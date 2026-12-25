
import streamlit as st
import pandas as pd
import plotly.express as px
import json
import os
import hashlib
import pickle

st.set_page_config(
    page_title="PlaceMate AI",
    page_icon="🎓",
    layout="wide"
)

USERS_FILE = "users.json"
DATA_FILE = "predictions.csv"
MODEL_FILE = "placement_model.pkl"


# ---------- PASSWORD ----------

def hash_password(password):
    return hashlib.sha256(password.encode()).hexdigest()


# ---------- USER MANAGEMENT ----------

def load_users():
    if os.path.exists(USERS_FILE):
        with open(USERS_FILE, "r") as f:
            return json.load(f)

    return {
        "admin": {
            "password": hash_password("admin123"),
            "role": "admin"
        }
    }


def save_users(users):
    with open(USERS_FILE, "w") as f:
        json.dump(users, f)


# ---------- MACHINE LEARNING MODEL ----------

@st.cache_resource
def load_model():
    with open(MODEL_FILE, "rb") as f:
        return pickle.load(f)


# ---------- STUDENT DATA ----------

def load_data():
    columns = [
        "Username", "Name", "CGPA", "Python",
        "Communication", "Aptitude", "Projects",
        "Internship", "Score", "Result",
        "ML Prediction", "Prediction Confidence"
    ]

    if os.path.exists(DATA_FILE):
        df = pd.read_csv(DATA_FILE)

        df = df.rename(columns={
            "Student Name": "Name",
            "Python Skills": "Python"
        })

        for col in columns:
            if col not in df.columns:
                df[col] = None

        return df

    return pd.DataFrame(columns=columns)


# ---------- SESSION ----------

if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if "username" not in st.session_state:
    st.session_state.username = ""

if "role" not in st.session_state:
    st.session_state.role = ""


# ---------- LOGO ----------

def show_logo(width=450):
    if os.path.exists("logo.jpg"):
        st.image("logo.jpg", width=width)
    elif os.path.exists("logo.jpeg"):
        st.image("logo.jpeg", width=width)
    else:
        st.warning("Please add logo.jpeg to the project folder.")


# ---------- LOGIN AND REGISTRATION ----------

if not st.session_state.logged_in:

    show_logo()

    st.title("PlaceMate AI")
    st.subheader("Smart Student Placement Prediction System")
    st.write("Predict • Improve • Get Placed")

    st.divider()

    choice = st.radio(
        "Choose Option",
        ["Login", "Register"],
        horizontal=True
    )

    if choice == "Login":

        st.subheader("🔐 Welcome Back")

        username = st.text_input("Username")
        password = st.text_input("Password", type="password")

        if st.button("Login", use_container_width=True):

            users = load_users()

            if (
                username in users
                and users[username]["password"] == hash_password(password)
            ):
                st.session_state.logged_in = True
                st.session_state.username = username
                st.session_state.role = users[username]["role"]
                st.rerun()

            else:
                st.error("Invalid username or password!")

    else:

        st.subheader("📝 Create Student Account")

        new_user = st.text_input("Create Username")

        new_password = st.text_input(
            "Create Password",
            type="password"
        )

        confirm_password = st.text_input(
            "Confirm Password",
            type="password"
        )

        if st.button("Register", use_container_width=True):

            users = load_users()

            if not new_user.strip() or not new_password:
                st.warning("Please fill all fields.")

            elif new_user.strip() in users:
                st.error("Already registered! Please Login.")

            elif new_password != confirm_password:
                st.error("Passwords do not match!")

            else:

                users[new_user.strip()] = {
                    "password": hash_password(new_password),
                    "role": "student"
                }

                save_users(users)

                st.session_state.logged_in = True
                st.session_state.username = new_user.strip()
                st.session_state.role = "student"

                st.success("Registration Successful!")
                st.rerun()


# ---------- AFTER LOGIN ----------

else:

    st.sidebar.title("🎓 PlaceMate AI")
    st.sidebar.write("Welcome, " + st.session_state.username)
    st.sidebar.write("Role: " + st.session_state.role.title())

    if st.sidebar.button("Logout"):
        st.session_state.logged_in = False
        st.session_state.username = ""
        st.session_state.role = ""
        st.rerun()


    # ---------- ADMIN DASHBOARD ----------

    if st.session_state.role == "admin":

        st.title("📊 PlaceMate AI")
        st.subheader("Admin Dashboard")

        df = load_data()

        if not df.empty:

            for col in [
                "CGPA", "Python", "Communication",
                "Aptitude", "Score", "Prediction Confidence"
            ]:
                df[col] = pd.to_numeric(
                    df[col], errors="coerce"
                )

            c1, c2, c3 = st.columns(3)

            c1.metric("Total Students", len(df))

            c2.metric(
                "Placement Ready",
                int((df["Result"] == "Ready").sum())
            )

            c3.metric(
                "Needs Improvement",
                int((df["Result"] == "Needs Improvement").sum())
            )

            st.divider()

            # PLACEMENT RESULTS

            st.subheader("Placement Results")

            result_count = df["Result"].value_counts().reset_index()
            result_count.columns = ["Result", "Students"]

            fig1 = px.pie(
                result_count,
                names="Result",
                values="Students",
                title="ML Placement Results",
                color="Result",
                color_discrete_map={
                    "Ready": "blue",
                    "Needs Improvement": "orange"
                }
            )

            st.plotly_chart(fig1, use_container_width=True)

            # AVERAGE SKILLS

            st.subheader("Average Skills")

            skills = pd.DataFrame({
                "Skill": [
                    "Python",
                    "Communication",
                    "Aptitude"
                ],
                "Average": [
                    df["Python"].mean(),
                    df["Communication"].mean(),
                    df["Aptitude"].mean()
                ]
            })

            fig2 = px.bar(
                skills,
                x="Skill",
                y="Average",
                color="Skill",
                title="Average Student Skills",
                color_discrete_map={
                    "Python": "lightgreen",
                    "Communication": "violet",
                    "Aptitude": "pink"
                }
            )

            st.plotly_chart(fig2, use_container_width=True)

            # PREDICTION CONFIDENCE

            st.subheader("ML Prediction Confidence")

            st.metric(
                "Average Prediction Confidence",
                f"{df['Prediction Confidence'].mean():.1f}%"
            )

            # STUDENT RECORDS

            st.subheader("Student Records")

            st.dataframe(df, use_container_width=True)

            st.download_button(
                "📥 Download Student Reports",
                df.to_csv(index=False),
                file_name="student_reports.csv",
                mime="text/csv"
            )

        else:
            st.info("No student records available yet.")


    # ---------- STUDENT DASHBOARD ----------

    elif st.session_state.role == "student":

        st.title("🎓 PlaceMate AI")
        st.subheader("Student Dashboard")

        st.write(
            "Enter your academic and skill details below."
        )

        with st.form("student_prediction"):

            name = st.text_input("Student Name")

            cgpa = st.number_input(
                "CGPA",
                min_value=0.0,
                max_value=10.0,
                step=0.1
            )

            python = st.slider(
                "Python Skills", 0, 100, 50
            )

            communication = st.slider(
                "Communication", 0, 100, 50
            )

            aptitude = st.slider(
                "Aptitude", 0, 100, 50
            )

            projects = st.number_input(
                "Number of Projects",
                min_value=0,
                step=1
            )

            internship = st.selectbox(
                "Internship",
                ["Yes", "No"]
            )

            submit = st.form_submit_button(
                "Predict Placement",
                use_container_width=True
            )

        if submit:

            if not name.strip():
                st.warning("Please enter your name.")

            elif not os.path.exists(MODEL_FILE):
                st.error(
                    "ML model file not found. "
                    "Please upload placement_model.pkl to GitHub."
                )

            else:

                try:
                    model = load_model()

                    # Convert website skill scores (0-100)
                    # into model training scale (0-10)

                    student_data = pd.DataFrame([{
                        "CGPA": cgpa,
                        "Python_Skill": python / 10,
                        "Communication": communication / 10,
                        "Aptitude": aptitude / 10,
                        "Projects": projects,
                        "Internship": internship
                    }])

                    prediction = model.predict(student_data)[0]

                    confidence = (
                        model.predict_proba(student_data).max() * 100
                    )

                    prediction = str(prediction)

                    if prediction.lower() == "yes":
                        result = "Ready"
                    else:
                        result = "Needs Improvement"

                    st.divider()

                    st.subheader("🤖 Your ML Placement Result")

                    col1, col2 = st.columns(2)

                    col1.metric(
                        "Predicted Placement",
                        prediction
                    )

                    col2.metric(
                        "Prediction Confidence",
                        f"{confidence:.1f}%"
                    )

                    if result == "Ready":

                        st.success(
                            "Congratulations! ML predicts that "
                            "you are Placement Ready 🎉"
                        )

                    else:

                        st.warning(
                            "ML predicts that you may need "
                            "to improve your skills."
                        )

                    # IMPROVEMENT SUGGESTIONS

                    st.subheader("💡 Your Improvement Suggestions")

                    suggestions = []

                    if python < 60:
                        suggestions.append(
                            "🐍 Python: Practice coding problems daily."
                        )

                    if communication < 60:
                        suggestions.append(
                            "💬 Communication: Practice English speaking daily."
                        )

                    if aptitude < 60:
                        suggestions.append(
                            "🧠 Aptitude: Solve 10 questions every day."
                        )

                    if cgpa < 7:
                        suggestions.append(
                            "🎓 CGPA: Focus on academics and improve grades."
                        )

                    if projects == 0:
                        suggestions.append(
                            "💻 Projects: Build at least one practical project."
                        )

                    if internship == "No":
                        suggestions.append(
                            "🏢 Internship: Try applying for internships."
                        )

                    if suggestions:
                        for suggestion in suggestions:
                            st.write(suggestion)
                    else:
                        st.success(
                            "Good job! Keep improving your skills."
                        )

                    # SAVE REPORT

                    record = pd.DataFrame([{
                        "Username": st.session_state.username,
                        "Name": name,
                        "CGPA": cgpa,
                        "Python": python,
                        "Communication": communication,
                        "Aptitude": aptitude,
                        "Projects": projects,
                        "Internship": internship,
                        "Score": round(confidence, 2),
                        "Result": result,
                        "ML Prediction": prediction,
                        "Prediction Confidence": round(confidence, 2)
                    }])

                    old_df = load_data()

                    updated_df = pd.concat(
                        [old_df, record],
                        ignore_index=True
                    )

                    updated_df.to_csv(
                        DATA_FILE,
                        index=False
                    )

                    st.success(
                        "Your ML student report has been saved successfully!"
                    )

                except Exception as e:
                    st.error(
                        "Prediction error: " + str(e)
                    )
                    st.info(
                        "Please check the ML model and its feature columns."
                    )
