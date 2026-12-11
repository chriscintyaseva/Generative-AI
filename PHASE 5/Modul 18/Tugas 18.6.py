
import streamlit as st
import platform
import sys
from datetime import datetime

# ==========================================
# PHASE 5 - MODUL 18.6
# Streamlit Cloud Deployment
# ==========================================

st.set_page_config(
    page_title="Modul 18.6 - Deployment",
    page_icon="🚀",
    layout="wide"
)

# ==========================================
# APPLICATION HEADER
# ==========================================

st.title("Streamlit Cloud Deployment")
st.caption("Phase 5 - Modul 18.6")

st.write(
    "This application demonstrates a Streamlit application "
    "prepared for deployment."
)

st.divider()

# ==========================================
# 1. APPLICATION INFORMATION
# ==========================================

st.header("1. Application Information")

col1, col2 = st.columns(2)

with col1:
    st.metric("Application Status", "Running")
    st.write("Python Version:", sys.version.split()[0])

with col2:
    st.metric("Framework", "Streamlit")
    st.write("Platform:", platform.system())

st.divider()

# ==========================================
# 2. ENVIRONMENT INFORMATION
# ==========================================

st.header("2. Environment Information")

st.write("Deployment Environment")

environment = st.selectbox(
    "Select Environment",
    ["Local Development", "Streamlit Community Cloud"]
)

if environment == "Local Development":
    st.info(
        "The application is running in a local development environment."
    )
else:
    st.info(
        "This application is configured for Streamlit Community Cloud deployment."
    )

st.divider()

# ==========================================
# 3. DEPLOYMENT CHECKLIST
# ==========================================

st.header("3. Deployment Checklist")

checklist = [
    "Application source code is ready",
    "Requirements file is prepared",
    "Git repository is initialized",
    "Project is uploaded to GitHub",
    "Streamlit Cloud deployment is configured"
]

completed = []

for item in checklist:
    status = st.checkbox(item, key=item)

    if status:
        completed.append(item)

progress = len(completed) / len(checklist)

st.progress(progress)

st.write(
    f"Deployment preparation: {len(completed)}/{len(checklist)} completed"
)

if len(completed) == len(checklist):
    st.success("All deployment preparation steps are completed!")
else:
    st.warning("Some deployment steps are still pending.")

st.divider()

# ==========================================
# 4. APPLICATION HEALTH CHECK
# ==========================================

st.header("4. Application Health Check")

if st.button("Run Health Check"):
    st.success("Application is running successfully.")

    st.write("Python:", sys.version.split()[0])
    st.write("Platform:", platform.platform())
    st.write(
        "Checked at:",
        datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    )

st.divider()

# ==========================================
# 5. DEPLOYMENT INSTRUCTIONS
# ==========================================

st.header("5. Deployment Instructions")

st.markdown("""
Follow these steps to deploy the application:

1. Create a GitHub repository.
2. Upload the application source code.
3. Add a `requirements.txt` file.
4. Open Streamlit Community Cloud.
5. Connect your GitHub account.
6. Select the repository and branch.
7. Select `Tugas 18.6.py` as the application file.
8. Click Deploy.
""")

st.link_button(
    "Open Streamlit Community Cloud",
    "https://share.streamlit.io/"
)

st.divider()

# ==========================================
# FOOTER
# ==========================================

st.caption(
    "Phase 5 - Modul 18.6 | Streamlit Cloud Deployment"
)
