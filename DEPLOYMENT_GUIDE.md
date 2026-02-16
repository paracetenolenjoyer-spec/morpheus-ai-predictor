# MORPHEUS v1.0 - Web Application Deployment Guide

## 🌐 Complete Web Application for Your Startup

**What You Get:**
- Beautiful web interface (no coding needed for users)
- Upload CSV → Train model → Get predictions
- Single predictions with confidence intervals
- Batch processing with CSV download
- Professional design suitable for clients/investors
- Mobile-responsive

---

## 📦 Quick Start (Local Testing)

### 1. Setup Files

Make sure you have these files in the same directory:
```
morpheus-web/
├── app.py                          # Flask backend
├── morpheus_v1.py                  # Morpheus engine
├── research_predictor_universal.py # Utilities
├── requirements.txt                # Dependencies
└── templates/
    └── index.html                  # Web interface
```

### 2. Install Dependencies

```bash
pip install Flask numpy pandas scikit-learn scipy
```

Or use requirements.txt:
```bash
pip install -r requirements.txt
```

### 3. Run Locally

```bash
python app.py
```

Then open your browser to: **http://localhost:5000**

---

## 🚀 Deploy to Cloud (Recommended Platforms)

### Option 1: Heroku (Easiest - Free Tier Available)

**Step 1: Install Heroku CLI**
```bash
# Download from https://devcli.heroku.com/
```

**Step 2: Create Heroku app**
```bash
heroku login
heroku create your-morpheus-app
```

**Step 3: Add Procfile**
Create a file named `Procfile` (no extension):
```
web: gunicorn app:app
```

**Step 4: Add gunicorn to requirements**
Add this line to `requirements.txt`:
```
gunicorn==21.2.0
```

**Step 5: Deploy**
```bash
git init
git add .
git commit -m "Deploy Morpheus"
git push heroku main
```

**Access your app at:** `https://your-morpheus-app.herokuapp.com`

---

### Option 2: Render.com (Free, No Credit Card)

**Step 1:** Go to https://render.com and sign up

**Step 2:** Click "New +" → "Web Service"

**Step 3:** Connect your GitHub repo or upload files

**Step 4:** Configure:
- **Build Command:** `pip install -r requirements.txt`
- **Start Command:** `gunicorn app:app`
- **Environment:** Python 3

**Step 5:** Click "Create Web Service"

**Your app will be live at:** `https://your-app.onrender.com`

---

### Option 3: PythonAnywhere (Beginner-Friendly)

**Step 1:** Sign up at https://www.pythonanywhere.com

**Step 2:** Go to "Web" tab → "Add a new web app"

**Step 3:** Choose "Flask" framework

**Step 4:** Upload your files to `/home/yourusername/mysite/`

**Step 5:** Configure WSGI file to point to `app.py`

**Step 6:** Reload the web app

**Access at:** `http://yourusername.pythonanywhere.com`

---

### Option 4: DigitalOcean App Platform (Production)

**Step 1:** Sign up at https://www.digitalocean.com

**Step 2:** Create new app from GitHub

**Step 3:** It auto-detects Python and uses requirements.txt

**Step 4:** Deploy!

**Cost:** $5/month for basic plan

---

### Option 5: AWS Elastic Beanstalk (Enterprise)

**Step 1:** Install AWS CLI and EB CLI

**Step 2:** Initialize EB application
```bash
eb init -p python-3.9 morpheus-app
```

**Step 3:** Create environment and deploy
```bash
eb create morpheus-env
eb deploy
```

---

## 📱 Custom Domain Setup

After deploying to any platform:

1. Buy domain from Namecheap, GoDaddy, etc.
2. Go to your platform's settings
3. Add custom domain (e.g., predict.yourcompany.com)
4. Update DNS records as instructed
5. Enable SSL (usually automatic)

---

## 🔐 Production Configuration

### Add Authentication (Optional)

Add to `app.py`:

```python
from flask_httpauth import HTTPBasicAuth
auth = HTTPBasicAuth()

users = {
    "admin": "your_password_here"
}

@auth.verify_password
def verify_password(username, password):
    if username in users and users[username] == password:
        return username

# Add @auth.login_required to routes
@app.route('/')
@auth.login_required
def index():
    return render_template('index.html')
```

### Environment Variables

Create `.env` file:
```
SECRET_KEY=your-secret-key-here
MAX_FILE_SIZE=16777216
```

Update `app.py`:
```python
import os
from dotenv import load_dotenv

load_dotenv()
app.config['SECRET_KEY'] = os.getenv('SECRET_KEY')
```

---

## 📊 Usage Instructions for Your Users

### For End Users (Share These Steps):

**1. Access the Web App**
   - Open browser to: `https://your-morpheus-app.com`

**2. Train the Model (First Time Only)**
   - Upload your training data CSV
   - Enter the target column name
   - Click "Train Morpheus"
   - Wait for training to complete (shows accuracy)

**3. Make Predictions**
   - Enter values for each parameter
   - Click "Predict Now"
   - See prediction with confidence interval

**4. Batch Processing (Optional)**
   - Upload CSV with multiple experiments
   - Download predictions CSV instantly

**No coding required!**

---

## 🎨 Customization

### Change Colors/Branding

Edit `templates/index.html`, find CSS variables:

```css
:root {
    --primary-color: #6366f1;     /* Change to your brand color */
    --secondary-color: #8b5cf6;
}
```

### Add Company Logo

Add to hero section in `index.html`:
```html
<img src="/static/logo.png" alt="Logo" style="max-width: 200px;">
```

### Custom Title

Change in `index.html`:
```html
<h1 class="hero-title">YOUR COMPANY NAME</h1>
<p class="hero-subtitle">Your Custom Tagline</p>
```

---

## 🐛 Troubleshooting

### Issue: "Module not found"
**Solution:** 
```bash
pip install -r requirements.txt
```

### Issue: "Port already in use"
**Solution:** Change port in `app.py`:
```python
app.run(port=8000)  # Use different port
```

### Issue: "File upload fails"
**Solution:** Check file size limit in `app.py`:
```python
app.config['MAX_CONTENT_LENGTH'] = 32 * 1024 * 1024  # 32MB
```

### Issue: "Model training timeout"
**Solution:** For large datasets, increase timeout on your platform:
- Heroku: Upgrade to hobby plan
- Render: Increase instance size
- Or train model locally and upload saved model

---

## 📈 Monitoring & Analytics

### Add Google Analytics

Add to `<head>` in `index.html`:
```html
<!-- Google Analytics -->
<script async src="https://www.googletagmanager.com/gtag/js?id=YOUR-ID"></script>
<script>
  window.dataLayer = window.dataLayer || [];
  function gtag(){dataLayer.push(arguments);}
  gtag('js', new Date());
  gtag('config', 'YOUR-ID');
</script>
```

### Usage Tracking

Add to `app.py`:
```python
@app.route('/api/predict', methods=['POST'])
def predict():
    # Log prediction
    with open('predictions.log', 'a') as f:
        f.write(f"{datetime.now()}: Prediction made\n")
    # ... rest of code
```

---

## 💰 Cost Estimates

| Platform | Free Tier | Paid Plan | Best For |
|----------|-----------|-----------|----------|
| Heroku | 550 hours/month | $7/month | Startups |
| Render | 750 hours/month | $7/month | Indie projects |
| PythonAnywhere | Yes (limited) | $5/month | Beginners |
| DigitalOcean | No | $5/month | Production |
| AWS | 12 months free | Varies | Enterprise |

---

## 🎯 Recommended: Render.com for Startups

**Why Render.com:**
✅ Free tier (no credit card needed)
✅ Easy setup (5 minutes)
✅ Auto SSL certificate
✅ Auto-scaling
✅ Custom domain support
✅ Good for demos/MVPs

**Quick Deploy to Render:**
1. Push code to GitHub
2. Connect GitHub to Render
3. Deploy (automatic)
4. Get free .onrender.com URL
5. Add custom domain later

---

## 📧 Support & Next Steps

### Show to Investors/Clients:
1. Deploy to Render (free)
2. Share link: `https://morpheus-demo.onrender.com`
3. They can test immediately
4. No installation needed

### Scale Up:
- Add user authentication
- Set up database for prediction history
- Add API for programmatic access
- Implement caching for faster predictions

---

## 🎉 You're Ready!

**To recommend Morpheus to someone:**

1. **Share the deployed link:** "Go to `https://your-app.onrender.com`"
2. **Upload training data:** "Upload your experiment data CSV"
3. **Get predictions:** "Enter parameters, get instant predictions"

**That's it! No coding, no installation, just results.**

---

**Need help?** The web interface is self-explanatory:
- Step 1: Train (upload CSV once)
- Step 2: Predict (enter values)
- Step 3: Download results (batch mode)

**Perfect for:** Labs, research teams, manufacturing, pharma, materials science, agriculture, energy, any experimental optimization!
