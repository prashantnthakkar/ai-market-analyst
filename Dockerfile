# Use Python 3.11 slim image
FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Copy requirements first for better caching
COPY requirements.txt .

# Install dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy application files
COPY . .

# Expose ports
EXPOSE 8000 8501

# Default command (can be overridden)
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
```

4. Press **Ctrl + S** to save

---

## ✅ Step 4 Complete! Now let's verify your files.

**Your project folder should now have these files:**
```
ai-market-analyst/
├── venv/              (your existing folder)
├── backup/            (your backup folder)
├── main.py           ✓ NEW
├── api.py            ✓ NEW
├── app.py            ✓ NEW
├── requirements.txt  ✓ NEW
├── .gitignore        ✓ NEW
├── .env.example      ✓ NEW
├── Dockerfile        ✓ NEW
├── .env              (your existing file - keep it!)
└── report.txt        (your existing file - keep it!)