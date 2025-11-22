import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

# --- 1. SETTING THE STAGE ---
# This makes the web page look professional and wide
st.set_page_config(page_title="Velorium Copilot", layout="wide")

# The Title at the top
st.title("🤖 Velorium Technologies: Retention Copilot")
st.markdown("""
**Welcome, Manager.** Use this tool to predict if a team member is at risk of leaving and get personalized advice on how to retain them.
""")

# --- 2. LOADING THE DATA ---
# We use a smart trick (@st.cache) so it doesn't reload the data every time you click a button
@st.cache_data
def load_and_prep_data():
    # NOTICE: We just use the file name here. 
    # Since you opened the 'Quantum Trials' folder, VS Code knows where to look!
    df = pd.read_csv("Employee data quantum trials.csv")
    
    # --- THE SECRET SAUCE (Feature Engineering) ---
    # This is where we translate the Case Study clues into Math
    
    # Clue 1: "High performers with low work-life balance" -> Burnout
    # We add 0.1 to avoid dividing by zero error
    df['Burnout_Index'] = df['Performance_Rating'] / (df['Work_Life_Balance'] + 0.1)
    
    # Clue 2: "No promotion in four years" -> Stagnation
    df['Stagnation_Flag'] = df['Years_Since_Last_Promotion'].apply(lambda x: 1 if x > 4 else 0)
    
    # Clue 3: "Cooling bond with manager" -> Manager Issues
    # If relationship is 1 or 2 (out of 4), it's a warning sign
    df['Manager_Issue_Flag'] = df['Relationship_with_Manager'].apply(lambda x: 1 if x <= 2 else 0)
    
    # Clue 4: "Long weeks" -> Overwork
    df['Overwork_Load'] = df['Average_Hours_Worked_Per_Week'].apply(lambda x: 1 if x > 45 else 0)

    return df

try:
    df = load_and_prep_data()
except FileNotFoundError:
    st.error("⚠️ crucial error: I can't find the CSV file! Please make sure 'Employee data quantum trials.csv' is in the same folder.")
    st.stop()

# --- 3. TRAINING THE BRAIN (The Model) ---
# These are the specific columns we want the AI to learn from
features = ['Age', 'Monthly_Income', 'Years_at_Company', 
            'Burnout_Index', 'Stagnation_Flag', 'Manager_Issue_Flag', 
            'Overwork_Load', 'Job_Satisfaction']

# We convert 'Yes/No' attrition to 1/0 so the math works
y = df['Attrition'].apply(lambda x: 1 if x == 'Yes' else 0)
X = df[features]

# Train the Random Forest (A group of decision trees)
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X, y)

# --- 4. THE INTERFACE (What the user sees) ---
st.sidebar.header("🔎 Manager Controls")
st.sidebar.write("Enter the ID of the employee you want to check.")

# Input box for Employee ID
emp_id = st.sidebar.number_input("Employee ID", min_value=1, max_value=1000, value=1)

# Find that person in the data
person = df[df['Employee_ID'] == emp_id]

if not person.empty:
    # --- 5. THE ANALYSIS ---
    
    # Get the probability (The Risk Score)
    person_data = person[features]
    risk_score = model.predict_proba(person_data)[0][1]
    
    # Display key details about the person
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Department", person['Department'].values[0])
    col2.metric("Role", person['Job_Role'].values[0])
    col3.metric("Last Rating", person['Performance_Rating'].values[0])
    
    # Color-coded Risk Display
    if risk_score > 0.6:
        col4.metric("Attrition Risk", f"{risk_score:.0%}", "High Risk", delta_color="inverse")
        st.error(f"🚨 ALERT: Employee #{emp_id} is at HIGH risk of leaving.")
    elif risk_score > 0.3:
        col4.metric("Attrition Risk", f"{risk_score:.0%}", "Moderate")
        st.warning(f"⚠️ WARNING: Employee #{emp_id} shows signs of disengagement.")
    else:
        col4.metric("Attrition Risk", f"{risk_score:.0%}", "Stable")
        st.success(f"✅ STABLE: Employee #{emp_id} seems happy.")

    # --- 6. THE COPILOT ACTION PLAN (The "Deliverable") ---
    st.divider()
    st.subheader("💡 Copilot Recommendations")
    
    # This is the 'Generative AI' logic - choosing the right script based on data
    
    triggers = []
    
    # check specific issues
    if person['Burnout_Index'].values[0] > 1.5:
        st.markdown("### 🔴 **Primary Driver: Burnout**")
        st.info(f"This employee is a high performer (Rating {person['Performance_Rating'].values[0]}) but has bad Work-Life Balance.")
        st.write("**Suggested Action:** Don't assign new projects this week. Focus on clearing their backlog.")
        st.code(f"Email Draft:\n\n'Hi {person['Gender'].values[0] == 'Male' and 'Him' or 'Her'}, I noticed you've been carrying a heavy load lately. Let's sit down and deprioritize some tasks so you can recharge.'")
        triggers.append("Burnout")

    elif person['Stagnation_Flag'].values[0] == 1:
        st.markdown("### 🔴 **Primary Driver: Career Stagnation**")
        st.info(f"They haven't been promoted in over 4 years.")
        st.write("**Suggested Action:** Discuss their future path immediately. They likely feel stuck.")
        st.code("Meeting Starter:\n\n'I realized we haven't discussed your long-term goals recently. Let's dedicate our next 1:1 entirely to your growth path, not daily tasks.'")
        triggers.append("Stagnation")

    elif person['Manager_Issue_Flag'].values[0] == 1:
        st.markdown("### 🔴 **Primary Driver: Manager Relationship**")
        st.info("Relationship score is low. They may feel unsupported.")
        st.write("**Suggested Action:** Connect on a personal level. No work talk.")
        st.code("Action: Invite them for a coffee break (virtual or physical). Ask: 'How are you feeling about the team dynamic lately?'")
        triggers.append("Manager")

    # If we didn't find a major red flag, give general advice
    if not triggers:
        st.markdown("### 🟢 **Status: Monitor**")
        st.write("No immediate red flags, but keep checking in regularly.")

else:
    st.error("Employee ID not found. Please enter a number between 1 and 1000.")