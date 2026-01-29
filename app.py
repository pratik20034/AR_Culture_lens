from flask import Flask, render_template, request, jsonify
from gtts import gTTS
import os
import tensorflow as tf
from tensorflow.keras.models import load_model
import numpy as np
import cv2
import pickle
import uuid
import smtplib
from email.mime.text import MIMEText

app = Flask(__name__)

# ---------------------------
# Load model and class indices
# ---------------------------
MODEL_FILE = "monument_model_best.h5"
if not os.path.exists(MODEL_FILE):
    raise FileNotFoundError(f"{MODEL_FILE} not found. Please ensure the model file is present.")

model = load_model(MODEL_FILE)

with open("class_indices.pkl", "rb") as f:
    class_indices = pickle.load(f)

idx_to_class = {v: k for k, v in class_indices.items()}

# ---------------------------
# Monument multilingual info
# ---------------------------
monument_info = {
    "Statue_of_Liberty": {
        "en": "The Statue of Liberty, located in New York, USA, symbolizes freedom and democracy.",
        "ta": "அமெரிக்காவின் நியூயார்க்கில் அமைந்துள்ள சுதந்திர சிலை, சுதந்திரத்தையும் ஜனநாயகத்தையும் குறிக்கிறது.",
        "kn": "ಅಮೆರಿಕದ ನ್ಯೂಯಾರ್ಕ್‌ನಲ್ಲಿ ಇರುವ ಸ್ವಾತಂತ್ರ್ಯ ಶಿಲ್ಪವು ಸ್ವಾತಂತ್ರ್ಯ ಮತ್ತು ಪ್ರಜಾಸತ್ತಾತ್ಮಕತೆಯ ಸಂಕೇತವಾಗಿದೆ.",
        "te": "అమెరికా న్యూయార్క్‌లో ఉన్న లిబర్టీ విగ్రహం స్వేచ్ఛ మరియు ప్రజాస్వామ్యానికి సంకేతం."
    },
    "Eiffel_Tower": {
        "en": "The Eiffel Tower in Paris, France, is one of the most recognizable structures in the world.",
        "ta": "பிரான்சின் பாரிஸில் அமைந்துள்ள ஐஃபல் கோபுரம் உலகின் மிகவும் அறியப்பட்ட கட்டிடங்களில் ஒன்றாகும்.",
        "kn": "ಫ್ರಾನ್ಸ್‌ನ ಪ್ಯಾರಿಸ್‌ನ ಐಫೆಲ್ ಟವರ್ ವಿಶ್ವದ ಅತ್ಯಂತ ಪ್ರಸಿದ್ಧ ಕಟ್ಟಡಗಳಲ್ಲಿ ಒಂದು.",
        "te": "ఫ్రాన్స్‌లోని పారిస్‌లో ఉన్న ఐఫిల్ టవర్ ప్రపంచంలోని ప్రసిద్ధ భవనాలలో ఒకటి."
    },
    "Burj_Khalifa": {
        "en": "The Burj Khalifa in Dubai, UAE, is the tallest building in the world, standing at over 828 meters. It represents modern engineering and luxury.",
        "ta": "ஐக்கிய அரபு அமீரகத்தின் துபாயில் உள்ள புர்ஜ் கலீஃபா, 828 மீட்டருக்கு மேல் உயரம் கொண்ட உலகின் உயரமான கட்டிடமாகும். இது நவீன பொறியியல் மற்றும் ஆடம்பரத்தின் அடையாளமாகும்.",
        "te": "దుబాయ్‌లోని బుర్జ్ ఖలీఫా ప్రపంచంలోనే అతి ఎత్తైన భవనం, 828 మీటర్ల ఎత్తులో ఉంది. ఇది ఆధునిక ఇంజనీరింగ్ మరియు విలాసానికి ప్రతీక.",
        "kn": "ದುಬೈ (UAE) ಇಡಿಯಲ್ಲಿ ಇರುವ ಬರ್ಝ್ ಖಲೀಫಾ ವಿಶ್ವದ ಅತ್ಯಂತ ಎತ್ತರದ ಕಟ್ಟಡ, ಸುಮಾರು 828 ಮೀಟರ್. ಅದು ಆಧುನಿಕ ಎಂಜಿನಿಯರಿಂಗ್ ಮತ್ತು ಐಶ್ವರ್ಯದ ಸಂಕೇತವಾಗಿದೆ."
    },
    "Chichen_Itza": {
        "en": "Chichen Itza in Mexico is a large pre-Columbian archaeological site built by the Maya civilization. It is one of the New Seven Wonders of the World.",
        "ta": "மெக்சிகோவில் உள்ள சிசென் இட்சா, மாயா நாகரிகத்தால் கட்டப்பட்ட ஒரு பெரிய பூர்வகால தொல்லியல் தளம் ஆகும். இது உலகின் புதிய ஏழு அதிசயங்களில் ஒன்றாகும்.",
        "te": "మెక్సికోలోని చికెన్ ఇట్జా మాయా నాగరికత నిర్మించిన ప్రీ-కొలంబియన్ పురావస్తు స్థలం. ఇది ప్రపంచంలోని కొత్త ఏడు అద్భుతాలలో ఒకటి.",
        "kn": "ಮೆಕ್ಸಿಕೊದಲ್ಲಿನ ಚಿಚೆನ್ इत್ಜಾ ಮಯಾ ನಾಗರಿಕತೆ ನಿರ್ಮಿಸಿದ ದೊಡ್ಡ ಪೂರ್ವ-ಕೊಲಂಬಿಯನ್ ಪುರಾವಸ್ತು ಕ್ಷೇತ್ರವಾಗಿದೆ. ಇದು ಹೊಸ ಏಳು ಅಚ್ಚರಿಗಳಲ್ಲಿ ಒಂದಾಗಿದೆ."
    },
    "Great_Wall_of_China": {
        "en": "The Great Wall of China is a series of ancient walls built to protect China from invasions. It stretches over 21,000 kilometers.",
        "ta": "சீனாவின் பெரிய சுவர், அந்நாட்டை ஆக்கிரமிப்புகளிலிருந்து காப்பாற்ற உருவாக்கப்பட்ட பண்டைய சுவர்களின் தொடர் ஆகும். இது 21,000 கிலோமீட்டர் நீளத்திற்கு நீள்கிறது.",
        "te": "చైనా యొక్క మహా గోడ, దాడుల నుండి చైనాను రక్షించడానికి నిర్మించబడిన ప్రాచీన గోడల శ్రేణి. ఇది 21,000 కిలోమీటర్లకు పైగా విస్తరించింది.",
        "kn": "ಚೀನಾದ ಮಹಾ ಗೋಡೆ ಆಕ್ರಮಣೆಗಳಿಂದ ರಕ್ಷಿಸಲು ನಿರ್ಮಿಸಿದ ಪ್ರಾಚೀನ ಗೋಡೆಗಳ ಸರಣಿಯಾಗಿದ್ದು, ಸುಮಾರು 21,000 ಕಿಲೋಮೀಟರ್ ವರೆಗೂ ಹರಡಿದೆ."
    },
    "Machu_Picchu": {
        "en": "Machu Picchu in Peru is an ancient Incan city set high in the Andes Mountains. It is famous for its dry-stone walls and panoramic views.",
        "ta": "பெருவில் உள்ள மாசு பிச்சு, ஆண்டீஸ் மலைகளின் மேல் அமைந்துள்ள ஒரு பண்டைய இன்கா நகரமாகும். இது அதன் கல் சுவர்கள் மற்றும் அழகிய காட்சிகளுக்காக பிரபலமானது.",
        "te": "పెరూలోని మాచు పిచ్చు ఆండీస్ పర్వతాలలో ఉన్న ప్రాచీన ఇన్కా నగరం. ఇది రాతి గోడలు మరియు అద్భుతమైన దృశ్యాలకు ప్రసిద్ధి చెందది.",
        "kn": "ಪೆರುನಲ್ಲಿ ಇರುವ ಮಚು ಪಿಚ್ಚು ಪ್ರಾಚೀನ ಇಂಕಾ ನಗರ, ಅದ್ಭುತ ದೃಶ್ಯ ಮತ್ತು ಕಲ್ಲಿನ ಗೋಡೆಗಳಿಂದ ಪ್ರಸಿದ್ಧವಾಗಿದೆ."
    },
    "Pyramids_of_Giza": {
        "en": "The Pyramids of Giza in Egypt are monumental tombs built for ancient pharaohs. They are among the oldest and most magnificent structures in the world.",
        "ta": "எகிப்தில் உள்ள கிசாவின் பீரமிடுகள், பண்டைய பாரோவுகளுக்காக கட்டப்பட்ட பிரம்மாண்டமான கல்லறைகள் ஆகும். இவை உலகின் பழமையான மற்றும் சிறந்த கட்டிடங்களில் ஒன்றாகும்.",
        "te": "ఈజిప్టులోని గిజా పిరమిడ్లు ప్రాచీన ఫరావోలకు నిర్మించిన మహత్తరమైన సమాధులు. ఇవి ప్రపంచంలోని పురాతన మరియు అద్భుతమైన నిర్మాణాలలో ఒకటి.",
        "kn": "ಈಜಿಪ್ಟ್‌ನ ಗಿಜಾ ಪಿರಮಿಡುಗಳು ಪ್ರಾಚೀನ ಫರಾವೋಗಳಿಗೆ ನಿರ್ಮಿಸಿದ ಮಹತ್ವದ ಸಮಾಧಿ ಶಿಲ್ಪಗಳು. ಇವು ಜಗತ್ತಿನ ಅತೀ ಹಳೆಯ ಮತ್ತು ಅದ್ಭುತವಾದ ರಚನೆಗಳಲ್ಲಿ ಒಂದಾಗಿದೆ."
    },
    "Roman_Colosseum": {
        "en": "The Roman Colosseum in Italy was an ancient amphitheater where gladiator contests were held. It remains a symbol of ancient Roman culture.",
        "ta": "இத்தாலியில் உள்ள ரோமன் கொலோசியம், பண்டைய காலத்தில் கிளாடியேட்டர் போராட்டங்கள் நடைபெற்ற அரங்கமாக இருந்தது. இது பண்டைய ரோமன் பண்பாட்டின் அடையாளமாகும்.",
        "te": "ఇటలీలోని రోమన్ కొలీసియం పురాతన కాలంలో గ్లాడియేటర్ పోటీలు జరిగిన అంఫితియేటర్. ఇది పురాతన రోమన్ సంస్కృతికి ప్రతీక.",
        "kn": "ಇಟಲಿಯ ರೋಮನ್ ಕೊಲಿಸಿಯಂ ಪ್ರಾಚೀನ ಅಮ್ಫೀಥಿಯೆಟರ್ ಆಗಿದ್ದು, ಗ್ಲಾಡಿಯೇಟರ್ ರಣಗಳು ನಡೆದ ಸ್ಥಳ. ಇದು ಪ್ರಾಚೀನ ರೋಮನ್ ಸಂಸ್ಕೃತಿಯ ಸಂಕೇತವಾಗಿದೆ."
    },
    "Stonehenge": {
        "en": "Stonehenge in England is a prehistoric monument made of standing stones arranged in a circular formation. Its purpose remains a mystery.",
        "ta": "இங்கிலாந்தில் உள்ள ஸ்டோன்ஹென்ஜ், வட்ட வடிவில் அமைக்கப்பட்ட கல் தூண்களால் ஆன பூர்வகால நினைவுச் சின்னமாகும். இதன் நோக்கம் இன்னும் மர்மமாகவே உள்ளது.",
        "te": "ఇంగ్లాండ్‌లోని స్టోన్‌హెంజ్ వృత్తాకారంలో ఏర్పాటు చేసిన రాతి స్తంభాలతో కూడిన ప్రాగితిహాసిక స్మారకం. దీని ఉద్దేశ్యం ఇప్పటికీ మిస్టరీగా ఉంది.",
        "kn": "ಇಂಗ್ಲೆಂಡಿನ ಸ್ಟೋನ್ಹೆಂಜ್ ಪ್ರಾಗೈತಿಹಾಸಿಕ ಸ್ಮಾರಕ, ವೃತ್ತಾಕಾರದ ಕಲ್ಲುಗಳಿಂದ ನಿರ್ಮಿತ. ಇದರ ಉದ್ದೇಶ ಇನ್ನೂ ರಹಸ್ಯ."
    },
    "Taj_Mahal": {
        "en": "The Taj Mahal in Agra, India, was built by Mughal Emperor Shah Jahan in memory of his wife Mumtaz Mahal. It is one of the Seven Wonders of the World.",
        "ta": "இந்தியாவின் ஆக்ராவில் உள்ள தாஜ்மஹால், முகல் மன்னர் ஷாஜகான் தனது மனைவி மும்தாசு மஹாலுக்காக கட்டிய நினைவுச் சின்னமாகும். இது உலகின் ஏழு அதிசயங்களில் ஒன்றாகும்.",
        "te": "భారతదేశం ఆగ్రాలో ఉన్న తాజ్ మహల్, మొఘల్ చక్రవర్తి షాజహాన్ తన భార్య ముంతాజ్ మహల్ జ్ఞాపకార్థం నిర్మించాడు. ఇది ప్రపంచంలోని ఏడు అద్భుతాలలో ఒకటి.",
        "kn": "ಭಾರತದ ಆಗ್ರಾದ ತಾಜ್ ಮಹಲ್ ಮೊಘಲ್ ಶಾಜಹಾನ್ ತನ್ನ ಪತ್ನಿ ಮುಮ್ತಾಜ್ ಮಹಾಲ್ ನೆನಪಿಗಾಗಿ ನಿರ್ಮಿಸಿದಿದೆ. ಇದು ಏಳು ಅದ್ಭುತಗಳಲ್ಲಿ ಒಂದಾಗಿದೆ."
    },
    "Angel_Falls_Venezuela": {
        "en": "Angel Falls in Venezuela is the world's highest uninterrupted waterfall, plunging from a height of 979 meters. It is named after aviator Jimmy Angel.",
        "ta": "வெனிசுவேலாவில் உள்ள ஏஞ்சல் நீர்வீழ்ச்சி, 979 மீட்டர் உயரத்தில் இருந்து விழும் உலகின் உயரமான நீர்வீழ்ச்சி ஆகும். இது விமானி ஜிம்மி ஏஞ்சலின் பெயரில் அழைக்கப்படுகிறது.",
        "te": "వెనిజులాలోని ఏంజెల్ ఫాల్స్ ప్రపంచంలోనే ఎత్తైన నిరంతర జలపాతం, 979 మీటర్ల ఎత్తు నుండి కూలుతుంది. ఇది విమానయానకుడు జిమ్మీ ఏంజెల్ పేరుమీద పేరు పొందింది.",
        "kn": "ವೆನೆಜುಎಲಾದ ಏಂಜೆಲ್ ಫಾಲ್ಸ್ ಜಗತ್ತಿನ ಅತೀ ಎತ್ತರದ ಜಲಪಾತ, 979 ಮೀಟರ್ ಎತ್ತರದಿಂದ ಹರಿದುಸರುತ್ತದೆ. ಇದು ವಿಮಾನಿ ಜಿಮ್ಮಿ ಏಂಜೆಲ್ ಅವರ ಹೆಸರಿನಲ್ಲಿದೆ."
    }
}

# ---------------------------
# Historical images route for Time Travel View
# ---------------------------
@app.route("/historical/<monument>")
def historical(monument):
    """Return the historical image path for a given monument."""
    hist_images = {
        "Statue_of_Liberty": "/static/historical/statue_of_liberty.jpg",
        "Eiffel_Tower": "/static/historical/eiffel_tower.jpg",
        "Burj_Khalifa": "/static/historical/burj_khalifa_past.jpg",
        "Chichen_Itza": "/static/historical/chichen_itza_past.jpg",
        "Great_Wall_of_China": "/static/historical/great_wall_of_china_past.jpg",
        "Machu_Picchu": "/static/historical/machu_picchu_past.jpg",
        "Pyramids_of_Giza": "/static/historical/pyramids_of_giza_past.jpg",
        "Roman_Colosseum": "/static/historical/roman_colosseum_past.jpg",
        "Stonehenge": "/static/historical/stonehenge_past.jpg",
        "Taj_Mahal": "/static/historical/taj_mahal.jpg",
        "Angel_Falls_Venezuela": "/static/historical/angel_falls_venezuela_past.jpg"
    }

    path = hist_images.get(monument)
    if path:
        return jsonify({"historical_image": path})
    else:
        return jsonify({"historical_image": None})

# ---------------------------
# Email configuration for feedback
# ---------------------------
FEEDBACK_EMAIL = "arculturelens@gmail.com"  # <- replace with your email
EMAIL_PASSWORD = "cnqr jayi kspj ygnw"  # <- Gmail App Password recommended


# ---------------------------
# Routes
# ---------------------------
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    lang = request.form.get("lang", "en")

    file = request.files["file"]
    img_bytes = np.frombuffer(file.read(), np.uint8)
    img = cv2.imdecode(img_bytes, cv2.IMREAD_COLOR)

    if img is None:
        return jsonify({"error": "Invalid image"}), 400

    img_resized = cv2.resize(img, (224, 224))
    img_resized = img_resized / 255.0
    img_resized = np.expand_dims(img_resized, axis=0)

    pred = model.predict(img_resized)
    class_idx = np.argmax(pred)
    class_name = idx_to_class[class_idx]

    info = monument_info.get(class_name, {}).get(lang, "Information not available in this language.")

    # Generate audio output
    os.makedirs("static/audio", exist_ok=True)
    audio_filename = f"static/audio/{uuid.uuid4().hex}.mp3"
    tts = gTTS(text=info, lang=lang if lang in ['en', 'ta', 'kn', 'te'] else 'en')
    tts.save(audio_filename)

    return jsonify({
        "monument": class_name,
        "info": info,
        "audio": "/" + audio_filename
    })


# ---------------------------
# Feedback route
# ---------------------------
@app.route("/send_feedback", methods=["POST"])
def send_feedback():
    data = request.json
    message = data.get("message", "").strip()

    if not message:
        return jsonify({"success": False, "error": "Feedback message cannot be empty."}), 400

    try:
        # Create email
        msg = MIMEText(f"New feedback from AR Culture Lens users:\n\n{message}")
        msg['Subject'] = "AR Culture Lens User Feedback"
        msg['From'] = FEEDBACK_EMAIL
        msg['To'] = FEEDBACK_EMAIL

        # Send email
        with smtplib.SMTP_SSL('smtp.gmail.com', 465) as server:
            server.login(FEEDBACK_EMAIL, EMAIL_PASSWORD)
            server.send_message(msg)

        return jsonify({"success": True})

    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

# ================================
# Accent Translator Module (AI)
# ================================
import io
import speech_recognition as sr
from googletrans import Translator as GoogleTranslator

translator_ai = GoogleTranslator()

LANG_PROBES = [
    ("kn-IN", "kannada"),
    ("ta-IN", "tamil"),
    ("hi-IN", "hindi"),
    ("en-IN", "indian-english"),
]

ACCENT_TLD = {
    "kannada": "co.in",
    "tamil": "co.in",
    "hindi": "co.in",
    "indian-english": "co.in",
}


def recognize_accent(audio_bytes):
    """Try recognizing speech in multiple Indian languages."""
    r = sr.Recognizer()
    with sr.AudioFile(io.BytesIO(audio_bytes)) as source:
        audio = r.record(source)

    for lang_code, accent in LANG_PROBES:
        try:
            text = r.recognize_google(audio, language=lang_code)
            if text.strip():
                return text.strip(), accent
        except Exception:
            continue
    return "", None


@app.route("/translate_voice", methods=["POST"])
def translate_voice():
    """Handle voice input, detect accent, translate, and respond."""
    if "audio" not in request.files:
        return jsonify({"ok": False, "error": "No audio provided"}), 400

    target_lang = request.form.get("target", "en")
    audio_file = request.files["audio"].read()

    # Step 1: Recognize input
    recognized_text, accent = recognize_accent(audio_file)
    if not recognized_text:
        return jsonify({"ok": False, "error": "Could not recognize voice"}), 400

    # Step 2: Translate
    try:
        translated = translator_ai.translate(recognized_text, dest=target_lang).text
    except Exception:
        translated = recognized_text

    # Step 3: Generate accent-aware TTS
    accent_tld = ACCENT_TLD.get(accent, "co.in")
    os.makedirs("static/audio", exist_ok=True)
    filename = f"static/audio/{uuid.uuid4().hex}.mp3"

    tts = gTTS(text=translated, lang=target_lang, tld=accent_tld)
    tts.save(filename)

    return jsonify({
        "ok": True,
        "input_text": recognized_text,
        "accent": accent,
        "translated": translated,
        "audio": "/" + filename
    })

if __name__ == "__main__":
    app.run(debug=True)
