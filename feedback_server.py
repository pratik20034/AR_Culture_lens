from flask import Flask, request, jsonify
import smtplib
from email.mime.text import MIMEText
from twilio.rest import Client

app = Flask(__name__)

# Email config
EMAIL_ADDRESS = "your_email@gmail.com"
EMAIL_PASSWORD = "your_email_app_password"  # Use app password for Gmail

# Twilio config
TWILIO_SID = "your_twilio_sid"
TWILIO_AUTH_TOKEN = "your_twilio_auth_token"
TWILIO_NUMBER = "+1234567890"
CODER_NUMBER = "+919876543210"


@app.route('/feedback', methods=['POST'])
def feedback():
    data = request.json
    user_name = data.get("name")
    user_email = data.get("email")
    message = data.get("message")

    if not message:
        return jsonify({"error": "Feedback message is required"}), 400

    # 1️⃣ Send Email
    try:
        msg = MIMEText(f"Feedback from {user_name} ({user_email}):\n\n{message}")
        msg['Subject'] = "New App Feedback"
        msg['From'] = EMAIL_ADDRESS
        msg['To'] = EMAIL_ADDRESS  # Send to coder's email

        with smtplib.SMTP_SSL('smtp.gmail.com', 465) as server:
            server.login(EMAIL_ADDRESS, EMAIL_PASSWORD)
            server.send_message(msg)
    except Exception as e:
        return jsonify({"error": f"Email failed: {e}"}), 500

    # 2️⃣ Send SMS via Twilio
    try:
        client = Client(TWILIO_SID, TWILIO_AUTH_TOKEN)
        sms_body = f"New feedback from {user_name}: {message[:50]}..."  # Short preview
        client.messages.create(
            body=sms_body,
            from_=TWILIO_NUMBER,
            to=CODER_NUMBER
        )
    except Exception as e:
        return jsonify({"error": f"SMS failed: {e}"}), 500

    return jsonify({"success": "Feedback sent successfully!"}), 200


if __name__ == "__main__":
    app.run(debug=True)
