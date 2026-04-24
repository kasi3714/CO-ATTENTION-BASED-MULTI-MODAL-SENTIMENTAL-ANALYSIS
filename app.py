"""
app.py — EmotionAI Multimodal Sentiment Analysis
Flask web app: audio + video upload → emotion + sentiment prediction
"""

import os
import logging
import numpy as np

import torch
import torch.nn.functional as F

from flask import (
    Flask, request, jsonify, render_template,
    redirect, url_for, session, flash
)
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename
from flask_sqlalchemy import SQLAlchemy

from model import (
    MultimodalSentimentModel,
    EMOTION_NAMES, EMOTION_FULL, EMOTION_TO_SENT,
    SENTIMENT_NAMES, SENTIMENT_EMOJI, SENTIMENT_COLOR
)
from preprocess import preprocess_audio, preprocess_video

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)s | %(message)s'
)
logger = logging.getLogger(__name__)

# ── Flask setup ───────────────────────────────────────────────────────────────
app = Flask(__name__, static_folder='static', template_folder='templates')
app.secret_key = os.environ.get('SECRET_KEY', 'change-in-production-2025')

app.config['SQLALCHEMY_DATABASE_URI']        = 'sqlite:///users.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
app.config['MAX_CONTENT_LENGTH']             = 200 * 1024 * 1024  # 200 MB

ALLOWED_AUDIO = {'wav', 'mp3', 'flac', 'ogg', 'm4a'}
ALLOWED_VIDEO = {'flv', 'mp4', 'avi', 'mov', 'mkv', 'webm'}

db = SQLAlchemy(app)

# ── Database model ────────────────────────────────────────────────────────────
class User(db.Model):
    id       = db.Column(db.Integer, primary_key=True)
    name     = db.Column(db.String(100), nullable=False)
    email    = db.Column(db.String(100), unique=True, nullable=False)
    password = db.Column(db.String(200), nullable=False)

# ── Load trained model ────────────────────────────────────────────────────────
DEVICE     = torch.device('cpu')
MODEL_PATH = os.environ.get('MODEL_PATH', 'best_model.pth')
model      = None


def load_model():
    global model
    m = MultimodalSentimentModel(
        audio_dim=768, video_dim=512,
        hidden_dim=256, num_classes=6,
        num_heads=4, dropout=0.2,
    ).to(DEVICE)

    if os.path.exists(MODEL_PATH):
        ckpt = torch.load(MODEL_PATH, map_location=DEVICE)
        m.load_state_dict(ckpt['model_state_dict'])
        logger.info(f"Model loaded from {MODEL_PATH}")
        logger.info(f"  val_acc={ckpt.get('val_acc', '?'):.4f}  "
                    f"val_f1={ckpt.get('val_f1_macro', '?'):.4f}")
    else:
        logger.warning(f"Model file not found: {MODEL_PATH}. Running with random weights.")

    m.eval()
    model = m


load_model()


def allowed(filename, allowed_set):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in allowed_set


# ── Auth routes ───────────────────────────────────────────────────────────────
@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        name     = request.form.get('name', '').strip()
        email    = request.form.get('email', '').strip().lower()
        password = request.form.get('password', '')
        confirm  = request.form.get('confirm_password', '')

        if password != confirm:
            flash('Passwords do not match.', 'error')
            return redirect(url_for('signup'))
        if User.query.filter_by(email=email).first():
            flash('Email already registered. Please log in.', 'error')
            return redirect(url_for('login'))

        db.session.add(User(
            name=name, email=email,
            password=generate_password_hash(password)
        ))
        db.session.commit()
        flash('Account created! Please log in.', 'success')
        return redirect(url_for('login'))

    return render_template('signup.html')


@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email    = request.form.get('email', '').strip().lower()
        password = request.form.get('password', '')
        user     = User.query.filter_by(email=email).first()

        if user and check_password_hash(user.password, password):
            session['user_id']   = user.id
            session['user_name'] = user.name
            flash(f'Welcome back, {user.name}!', 'success')
            return redirect(url_for('home'))
        flash('Invalid email or password.', 'error')

    return render_template('login.html')


@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('login'))


@app.route('/forgot-password', methods=['GET', 'POST'])
def forgot_password():
    if request.method == 'POST':
        flash('If that email is registered, a reset link has been sent.', 'info')
    return render_template('forgot.html')


# ── Public routes ─────────────────────────────────────────────────────────────
@app.route('/')
def home():
    return render_template('home.html', user_name=session.get('user_name'))


@app.route('/about')
def about():
    return render_template('about.html', user_name=session.get('user_name'))


@app.route('/contact', methods=['GET', 'POST'])
def contact():
    if request.method == 'POST':
        flash('Message sent! We will get back to you soon.', 'success')
        return redirect(url_for('contact'))
    return render_template('contact.html', user_name=session.get('user_name'))


@app.route('/predict')
def predict_page():
    return render_template('predict.html', user_name=session.get('user_name'))


# ── Prediction API ────────────────────────────────────────────────────────────
@app.route('/predict', methods=['POST'])
def predict():
    """
    POST /predict  (multipart/form-data)
    Fields:
        audio : audio file  (wav/mp3/flac/ogg/m4a)
        video : video file  (flv/mp4/avi/mov/mkv)
    Returns JSON with emotion + sentiment predictions.
    """
    try:
        audio_file = request.files.get('audio')
        video_file = request.files.get('video')

        # Validate uploads
        missing = []
        if not audio_file or audio_file.filename == '':
            missing.append('audio')
        if not video_file or video_file.filename == '':
            missing.append('video')
        if missing:
            return jsonify({'error': f'Missing: {", ".join(missing)}'}), 400

        if not allowed(audio_file.filename, ALLOWED_AUDIO):
            return jsonify({'error': f'Audio must be: {sorted(ALLOWED_AUDIO)}'}), 400
        if not allowed(video_file.filename, ALLOWED_VIDEO):
            return jsonify({'error': f'Video must be: {sorted(ALLOWED_VIDEO)}'}), 400

        # Feature extraction
        logger.info(f"Extracting audio: {audio_file.filename}")
        audio_feat = preprocess_audio(audio_file)   # (768,)

        logger.info(f"Extracting video: {video_file.filename}")
        video_feat = preprocess_video(video_file)   # (512,)

        # Model inference
        a_t = torch.tensor(audio_feat, dtype=torch.float32).unsqueeze(0).to(DEVICE)
        v_t = torch.tensor(video_feat, dtype=torch.float32).unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            logits = model(a_t, v_t)
            probs  = F.softmax(logits, dim=1).squeeze(0).cpu().numpy()

        pred_emotion = int(np.argmax(probs))
        pred_sent    = EMOTION_TO_SENT[pred_emotion]

        # Build per-emotion breakdown
        emotions = []
        for i in range(6):
            emotions.append({
                'code'      : EMOTION_NAMES[i],
                'name'      : EMOTION_FULL[i],
                'prob'      : round(float(probs[i]) * 100, 1),
                'sentiment' : SENTIMENT_NAMES[EMOTION_TO_SENT[i]],
            })
        emotions.sort(key=lambda x: x['prob'], reverse=True)

        # Aggregate sentiment probabilities
        sent_probs = {0: 0.0, 1: 0.0, 2: 0.0}
        for i in range(6):
            sent_probs[EMOTION_TO_SENT[i]] += float(probs[i])

        result = {
            # Primary result
            'emotion': {
                'code'      : EMOTION_NAMES[pred_emotion],
                'name'      : EMOTION_FULL[pred_emotion],
                'confidence': round(float(probs[pred_emotion]) * 100, 1),
            },
            'sentiment': {
                'name'      : SENTIMENT_NAMES[pred_sent],
                'emoji'     : SENTIMENT_EMOJI[pred_sent],
                'color'     : SENTIMENT_COLOR[pred_sent],
                'confidence': round(sent_probs[pred_sent] * 100, 1),
            },
            # Full breakdowns for display
            'emotion_breakdown'  : emotions,
            'sentiment_probs'    : {
                SENTIMENT_NAMES[k]: round(v * 100, 1)
                for k, v in sent_probs.items()
            },
        }

        logger.info(f"Prediction: {EMOTION_FULL[pred_emotion]} → {SENTIMENT_NAMES[pred_sent]}")
        return jsonify(result)

    except Exception as e:
        logger.exception("Prediction error")
        return jsonify({'error': str(e)}), 500


# ── Error handlers ────────────────────────────────────────────────────────────
@app.errorhandler(404)
def not_found(e):
    return render_template('404.html'), 404

@app.errorhandler(413)
def too_large(e):
    return jsonify({'error': 'File too large. Max 200 MB.'}), 413


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == '__main__':
    with app.app_context():
        db.create_all()
    app.run(debug=True, host='0.0.0.0', port=5000)
