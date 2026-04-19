# 🔁 VisionLoop: Active learning for Computer Vision 

VisionLoop is an end-to-end active learning pipeline that reduces labeling effort by intelligently selecting the most  informative images based on model uncertainty.

Unlike traditional ML workflows that rely on large labeled datasets, VisionLoop simulates a real-world system where data is labeled iteratively, improving model performance efficiently.

---

🚀 Key Features
-
* 🧠 Train model on small labeled dataset
* 🔍 Run inference on large unlabeld pool 
* ⚠ Identify low-confidence (uncertain) samples 
* 👩‍💻 Human-in-the-loop annotation workflow 
* 🔁 Iterative retraining loop 
* 📊 Model evaluation (accuracy + class-wise performance)
* 🎯 Streamlit dashboard for visualization

---

🧠 How It Works 
-
1. Train initial model on labeled data
2. Run inference on unlabeled images 
3. Complete uncertainty (1 - confidence)
4. Select most uncertain samples 
5. Annotates selected samples
6. Retrain model 
7. Repeat 

---


```python
# 🏗 Architecture 

Labeled Data → Train Model → Inference → Uncertainty Sampling
     ↑                                                 ↓
     |                                                 | 
     |-------------Retrain ← Annotated Samples ←-------|


---

📂 Project Structure 
- 

visionloop/
├──app.py         # Streamlit dashboard
├──label_tool.py    # Manual labeling tool
├──requirements.txt 
|
├──src/
|    ├──data/
|    |   └──loader.py
|    |
|    ├──models/
|    |    ├──train.py
|    |    └──inference.py
|    |
|    ├─active_learning/
|    |      ├── uncertainty.py
|    |      └──loop.py
|    |
|    └──monitoring/
|           └──metrics.py

```

---

```python
▶ Run the Project 
- 

1. Install dependencies

pip install -r requirements.txt

2. Train model

python -m src.models.train 

3. Run inference 

python -m src.models.inference 

4. Active learning step 

python -m src.active_learning.uncertainty

5. Launch dashboard 

streamlit run app.py 

```
--- 

📊 Example Output 
-

* Model predictions with confidence scores 
* Identification of uncertain samples 
* Iterative dataset improvement 

---

💡 Why This Project Matters 
- 
Most ML project stop at  training a model.

VisionLoop demonstrates:

* Data-centric AI approach
* Human-in-the-loop systems 
* Real-world ML workflow 
* Efficient dataset curation 

--- 

🛠 Tech Stack 
- 

* PyTorch 
* OpenCV 
* Streamlit 
* PIL 

---

📈 Future Improvements 
-

* Model drift detection 
* Auto-label suggestions
* Advanced uncertainty methods (entropy, margin sampling)
* Cloud deployment 

--- 

👩‍💻 Author 
-
Build as a real-world inspired ML system for data science and computer vision applications.


---
