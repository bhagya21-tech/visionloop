import streamlit as st 
import os 
from PIL import Image 
from src.models.inference import run_inference 
from src.active_learning.uncertainty import run_active_learning_step 

st.set_page_config(page_title="VisionLoop", layout="wide")

# ------------------ HEADER------------------
st.markdown("""
<h1 style='text-align: center;'> 🔁 VisionLoop</h1>
<p style='text-align: center; color: gray;'>
Active Learning System for Efficient Image Classification
</p>
""", unsafe_allow_html=True)


# Sidebar 
st.sidebar.header("⚙ Controls")

# Run full inference (no cache)
if st.sidebar.button("🚀 Run Inference (fresh)"):
    with st.spinner("Running inference..."):
        st.session_state["results"] = run_inference(use_cache=False)
    st.success("Inference completed!")
    
# Load cached results (fast) 
if st.sidebar.button("⚡ Load Cached Results"):
    st.session_state["results"] = run_inference(use_cache=True)
    st.success("Loaded cached results!")
    
# Select uncertain samples 
if st.sidebar.button("🎯 Select Uncertain Samples"):
    with st.spinner("Selecting uncertain samples..."):
        selected = run_active_learning_step(k=20)
        st.session_state["selected"] = selected 
        
    st.success("Uncertain samples selected!")

    
# ------------------ METRICS ---------------------
col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Labeled Samples", len(os.listdir("data/labeled")))
    
with col2:
    st.metric("Unlabeled Pool", len(os.listdir("data/unlabeled/raw/seg_pred")))
    
with col3: 
    st.metric("Annotation Queue", len(os.listdir("data/annotation_queue")))
    
st.markdown("---")

# --------------------- PREDICTIONS ----------------------
if "results" in st.session_state:
    st.subheader("🔍 Model Predictions") 
    
    cols = st.columns(4) 
    
    for i, r in enumerate(st.session_state["results"][:12]):
        img_path = os.path.join("data/unlabeled/raw/seg_pred", r["image"])
        
        if  os.path.exists(img_path):
            img = Image.open(img_path)
             
            with cols[i%4]:
                st.image(img, width="stretch")
                st.markdown(f"""
                <div style='padding:10px'>
                <b>{r['pred_class']}</b><br>
                Confidence: {r['confidence']:.2f}
                </div>
                """, unsafe_allow_html=True)
                

# Show uncertain samples
if "selected" in st.session_state:
    st.markdown("---")
    st.subheader("⚠ Most Uncertain Samples")
    
    cols = st.columns(4)
    
    for i, s in enumerate(st.session_state["selected"][:12]):
        img_path = os.path.join("data/annotation_queue", s["image"])
        
        if os.path.exists(img_path):
            img = Image.open(img_path)
            
            with cols[i % 4]:
                st.image(img, use_container_width=True)
                st.markdown(f"""
                <div style='padding:10px'>
                Uncertainty: {s['uncertainty']:.2f}
                </div>
                """, unsafe_allow_html=True)

                
    
