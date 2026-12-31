from flask import Flask, request, jsonify, render_template
import base64
import binascii
import os
from flask_cors import CORS, cross_origin
from cnnClassifier.utils.common import decodeImage
from cnnClassifier.pipeline.predict import PredictionPipeline


os.putenv('LANG', 'en_US.UTF-8')
os.putenv('LC_ALL', 'en_US.UTF-8')

app = Flask(__name__)
CORS(app)


class ClientApp:
    def __init__(self):
        self.filename = "inputImage.jpg"
        self.classifier = PredictionPipeline(self.filename)




@app.route("/", methods=['GET'])
@cross_origin()
def home():
    return render_template('index.html')



@app.route("/health", methods=['GET'])
@cross_origin()
def health():
    return "OK"

@app.route("/version", methods=['GET'])
@cross_origin()
def version():
    return os.environ.get('APP_VERSION', '1.0')


@app.route("/ready", methods=['GET'])
@cross_origin()
def ready():
    if os.path.exists("model/model.h5"):
        return "ready", 200
    return "", 503


clApp = ClientApp()

@app.route("/predict", methods=['POST'])
@cross_origin()
def predictRoute():
    image = request.json.get('image')
    if image is None:
        return jsonify({"error": "Request body must contain 'image' field"}), 400
    try:
        base64.b64decode(image, validate=True)
    except (binascii.Error, ValueError, TypeError):
        return jsonify({"error": "Invalid base64 image"}), 400
    decodeImage(image, clApp.filename)
    result = clApp.classifier.predict()
    return jsonify(result)


if __name__ == "__main__":
    app.run(host='0.0.0.0', port=int(os.environ.get('PORT', 8080)), debug=False)






