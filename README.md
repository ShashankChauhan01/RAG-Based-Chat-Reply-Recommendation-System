# 🚀 RAG-Based Chat Reply Recommendation System
## Quick Start Guide

---

## 📋 Prerequisites

- Python 3.10 or higher
- pip package manager
- 2GB free RAM
- 1GB free disk space

---

## 🔧 Installation Steps

### Step 1: Install Dependencies

Open your terminal/command prompt in the RAG folder and run:

```bash
pip install sentence-transformers faiss-cpu transformers torch pandas numpy nltk rouge-score matplotlib seaborn
```

**Note:** If you're on Linux and get permission errors, add `--break-system-packages`:
```bash
pip install sentence-transformers faiss-cpu transformers torch pandas numpy nltk rouge-score matplotlib seaborn --break-system-packages
```

**For Windows users:**
```bash
pip install sentence-transformers faiss-cpu transformers torch pandas numpy nltk rouge-score matplotlib seaborn --user
```

---

## 🎯 Running the Project

You have **3 options** to run the project:

### **Option 1: Run Everything (Recommended for First Time)**

This will train the model, evaluate it, and generate a comprehensive report.

```bash
python run_all.py
```

**What it does:**
1. Installs missing dependencies
2. Trains the RAG system on your conversation data
3. Runs evaluation with BLEU, ROUGE, and Perplexity
4. Generates a detailed report

**Expected output:**
```
================================================================================================
                            RAG-BASED CHAT REPLY RECOMMENDATION SYSTEM
                                   Round 4 - AI-ML Developer Intern
================================================================================================

[1/5] Installing required dependencies...
[2/5] Running basic RAG system...
[3/5] Running evaluation...
[4/5] Generating comprehensive report...
[5/5] Summary Complete!
```

---

### **Option 2: Run Basic RAG System Only**

If you just want to train and test the recommendation system:

```bash
python chat_rag_system.py
```

**What it does:**
1. Loads your conversation data
2. Trains the RAG model
3. Shows example recommendations
4. Saves the trained model

**Expected output:**
```
================================================================================
Chat Reply Recommendation System using RAG
================================================================================
Loading embedding model: sentence-transformers/all-MiniLM-L6-v2
Model loaded. Embedding dimension: 384
Loading data from conversationfile.xlsx - userAuserB.csv
Loaded 50 conversations
Prepared 200 context-reply pairs
Building retrieval index...
Encoding contexts into embeddings...
Index built with 200 vectors
Model saved to rag_model/

================================================================================
Testing Recommendation System
================================================================================
Top 3 Recommended Replies for User A:
1. [Confidence: 0.8523]
   Reply: I'll send it over by end of day
...
```

---

### **Option 3: Run Evaluation Only**

If you already have a trained model and want to evaluate it:

```bash
python evaluation.py
```

**What it does:**
1. Loads the trained RAG model
2. Evaluates on test data
3. Calculates BLEU, ROUGE, and Perplexity scores
4. Saves results to JSON

**Expected output:**
```
================================================================================
EVALUATION RESULTS
================================================================================
Number of Test Examples: 150

--------------------------------------------------------------------------------
BLEU SCORES
--------------------------------------------------------------------------------
  BLEU-1:  0.4521 (±0.0123)
  BLEU-2:  0.3245 (±0.0156)
  BLEU-4:  0.1987 (±0.0201)
...
```

---

### **Option 4: Run Jupyter Notebook (Interactive)**

For a more interactive experience with visualizations:

```bash
jupyter notebook rag_notebook.ipynb
```

**What you get:**
- Step-by-step walkthrough
- Data visualization charts
- Interactive testing
- Performance analysis graphs

---

## 📁 File Structure

```
RAG/
├── chat_rag_system.py          # Basic RAG implementation
├── advanced_rag_system.py      # RAG + GPT-2 generation
├── evaluation.py               # Evaluation metrics (BLEU, ROUGE, Perplexity)
├── run_all.py                  # Run everything at once
├── rag_notebook.ipynb          # Jupyter notebook with full walkthrough
└── conversationfile.xlsx - userAuserB.csv  # Your conversation data
```

---

## 🎓 Understanding the Output

### 1. **Model Files** (Generated in `rag_model/`)
- `faiss_index.bin` - Vector search index
- `model_data.pkl` - Training data and embeddings

### 2. **Evaluation Results** (Generated in current directory)
- `evaluation_results.json` - Detailed metrics in JSON format
- Contains BLEU, ROUGE, Perplexity scores

### 3. **Report** (Generated in outputs/)
- `RAG_System_Report.md` - Comprehensive documentation

---

## 💡 Usage Examples

### Example 1: Get Reply Recommendations

```python
from chat_rag_system import ChatRAGSystem

# Initialize and load trained model
rag = ChatRAGSystem()
rag.load_model('rag_model/')

# Your conversation
conversation = [
    {'sender': 'User B', 'message': 'Hey, how are you?'},
    {'sender': 'User A', 'message': 'Doing well, thanks!'},
    {'sender': 'User B', 'message': 'Did you finish the report?'}
]

# Get top 3 recommendations
recommendations = rag.recommend_reply(conversation, k=3)

# Display results
for i, (reply, confidence) in enumerate(recommendations, 1):
    print(f"{i}. [{confidence:.2f}] {reply}")
```

**Output:**
```
1. [0.85] Almost done, will send it by evening
2. [0.78] Yes, I just sent it to your email
3. [0.72] Working on the final section now
```

### Example 2: Evaluate Custom Test Data

```python
from evaluation import ChatEvaluator
import pandas as pd

# Load your test data
test_data = pd.read_csv('your_test_data.csv')

# Initialize evaluator
evaluator = ChatEvaluator()

# Evaluate a single prediction
reference = "I'll send it by end of day"
candidate = "I can send it over this afternoon"

metrics = evaluator.evaluate_single(reference, candidate)
print(f"BLEU: {metrics['bleu']:.4f}")
print(f"ROUGE-1: {metrics['rouge1']:.4f}")
print(f"Perplexity: {metrics['perplexity']:.2f}")
```

---

## 🔍 Troubleshooting

### Issue 1: "ModuleNotFoundError: No module named 'sentence_transformers'"

**Solution:**
```bash
pip install sentence-transformers --upgrade
```

### Issue 2: "RuntimeError: CUDA out of memory"

**Solution:** The system automatically uses CPU. If you see this, add:
```python
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''  # Force CPU usage
```

### Issue 3: "FileNotFoundError: conversationfile.xlsx"

**Solution:** Make sure your CSV file is in the same directory, or update the path:
```python
data_path = 'path/to/your/conversationfile.xlsx - userAuserB.csv'
```

### Issue 4: Slow Performance

**Solution:** Reduce batch size in the code:
```python
embeddings = retriever.encode(contexts, batch_size=16)  # Instead of 32
```

### Issue 5: "FAISS IndexError"

**Solution:** Rebuild the index:
```bash
rm -rf rag_model/
python chat_rag_system.py
```

---

## 📊 Understanding Metrics

### BLEU Score (0-1)
- **> 0.5**: Excellent match
- **0.3-0.5**: Good match
- **0.1-0.3**: Moderate match
- **< 0.1**: Poor match

### ROUGE Score (0-1)
- **> 0.6**: Excellent overlap
- **0.4-0.6**: Good overlap
- **0.2-0.4**: Moderate overlap
- **< 0.2**: Poor overlap

### Perplexity
- **< 50**: Very fluent
- **50-100**: Natural fluency
- **100-200**: Acceptable
- **> 200**: Unnatural

---

## ⚡ Quick Commands Cheat Sheet

```bash
# Install everything
pip install sentence-transformers faiss-cpu transformers torch pandas numpy nltk rouge-score

# Run complete pipeline
python run_all.py

# Train model only
python chat_rag_system.py

# Evaluate model
python evaluation.py

# Open notebook
jupyter notebook rag_notebook.ipynb

# Check Python version
python --version

# Check installed packages
pip list | grep -E "sentence-transformers|faiss|transformers"
```

---

## 🎯 Expected Results

After running the complete pipeline, you should see:

### Performance Metrics (Typical)
- BLEU-1: ~0.45
- BLEU-4: ~0.20
- ROUGE-1: ~0.52
- ROUGE-L: ~0.48
- Perplexity: ~45

### Processing Time
- Model Training: 1-2 minutes
- Evaluation: 2-3 minutes
- Single Query: <100ms

### Memory Usage
- Model Loading: ~500MB
- Training: ~1GB
- Inference: ~200MB

---

## 🚀 Next Steps

After successfully running the project:

1. **Experiment with different k values** in recommendations
   ```python
   recommendations = rag.recommend_reply(conversation, k=5)
   ```

2. **Try the advanced system with GPT-2**
   ```bash
   python advanced_rag_system.py
   ```

3. **Customize for your use case**
   - Modify context window size
   - Add custom filtering
   - Implement domain-specific preprocessing

4. **Deploy the system**
   - Create REST API using Flask/FastAPI
   - Build a web interface
   - Integrate with chat applications

---

## 📞 Support

If you encounter any issues:

1. Check the **Troubleshooting** section above
2. Verify all dependencies are installed: `pip list`
3. Ensure Python version ≥ 3.10: `python --version`
4. Check if the CSV file path is correct

---

## 🎓 Learning Resources

- [Sentence Transformers Documentation](https://www.sbert.net/)
- [FAISS GitHub](https://github.com/facebookresearch/faiss)
- [Hugging Face Transformers](https://huggingface.co/docs/transformers/)
- [RAG Paper (Lewis et al.)](https://arxiv.org/abs/2005.11401)

---

## ✅ Checklist

Before running, make sure:
- [ ] Python 3.10+ installed
- [ ] All dependencies installed
- [ ] CSV file in the correct location
- [ ] At least 2GB free RAM
- [ ] Terminal/command prompt open in RAG folder

---

**Ready to start? Run this command:**

```bash
python run_all.py
```

**Good luck! 🚀**
