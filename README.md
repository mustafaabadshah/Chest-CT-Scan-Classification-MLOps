# 🫁 Chest CT-Scan Disease Classification — Production-Ready MLOps Pipeline

[![Python](https://img.shields.io/badge/Python-3.8-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.12-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![DVC](https://img.shields.io/badge/DVC-Data_Versioning-945DD6?style=for-the-badge&logo=dvc&logoColor=white)](https://dvc.org/)
[![MLflow](https://img.shields.io/badge/MLflow-Experiment_Tracking-0194E2?style=for-the-badge&logo=mlflow&logoColor=white)](https://mlflow.org/)
[![Docker](https://img.shields.io/badge/Docker-Containerized-2496ED?style=for-the-badge&logo=docker&logoColor=white)](https://www.docker.com/)
[![AWS](https://img.shields.io/badge/AWS-ECR%20%26%20EC2-232F3E?style=for-the-badge&logo=amazon-aws&logoColor=white)](https://aws.amazon.com/)
[![Jenkins](https://img.shields.io/badge/Jenkins-CI%2FCD-D24939?style=for-the-badge&logo=jenkins&logoColor=white)](https://www.jenkins.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge)](https://opensource.org/licenses/MIT)

---

## 📌 Executive Summary

This repository contains an end-to-end, production-grade Deep Learning and MLOps system for **Chest CT-Scan Disease Classification** (differentiating malignant chest conditions such as **Adenocarcinoma Cancer** from **Normal/Healthy** lung tissue).

Built with modular software engineering best practices, this project covers the complete machine learning lifecycle:
- **Modular Data & Model Pipelines**: Automated data ingestion, base model preparation, augmented transfer learning, and evaluation.
- **Reproducible Pipeline Orchestration**: Governed with **DVC** (Data Version Control) for deterministic, reproducible pipelines.
- **Experiment Tracking & Model Registry**: Integrated with **MLflow** & **DagsHub** for logging hyperparameters, loss curves, and artifact versioning.
- **Production Web Service**: Interactive **Flask** web application and RESTful API for real-time CT scan diagnosis.
- **Containerization & Cloud CI/CD**: Containerized with **Docker** and automated through a multi-stage **Jenkins** pipeline integrated with **AWS ECR** and **AWS EC2**.

---

## 📊 Key Results & Performance

| Metric | Score Achieved |
| :--- | :--- |
| **Model Architecture** | Fine-Tuned VGG16 (ImageNet Backbone + Dense Head) |
| **Validation Accuracy** | **95.10%** (`0.95098`) |
| **Validation Loss** | **0.1543** |
| **Input Dimensions** | 224 × 224 × 3 |
| **Optimization** | SGD (Learning Rate: 0.01) with Categorical Crossentropy |

---

## 🏗️ System Architecture

```mermaid
flowchart TD
    subgraph Data & Pipeline Layer
        A[Remote Chest CT Data] -->|Download & Unzip| B[Data Ingestion Stage]
        B --> C[Chest CT Scan Dataset]
        D[VGG16 Pre-trained Weights] --> E[Prepare Base Model Stage]
        E -->|Feature Extractor + Custom Head| F[Updated Base Model]
        C --> G[Model Training Stage]
        F --> G
        G -->|Model Checkpoint| H[Trained Model .h5]
        H --> I[Model Evaluation Stage]
        C --> I
    end

    subgraph MLOps Tracking Layer
        I -->|Log Metrics & Params| J[(MLflow / DagsHub)]
        I -->|Save Loss & Acc| K[scores.json]
        B & E & G & I -.->|Managed via DAG| L[DVC Pipeline Orchestration]
    end

    subgraph Deployment & Serving
        H --> M[Flask REST API / Web UI]
        M --> N[Docker Container]
        N -->|CI/CD Push| O[AWS ECR]
        O -->|Deploy & Run| P[AWS EC2 Instance]
        P --> Q[End User / Clinician]
    end
```

---

## 📂 Repository Structure

```plaintext
Chest-CT-Scan-Classification-MLOps/
├── .jenkins/
│   ├── Jenkinsfile                # Multi-stage CI/CD pipeline script
│   └── github_workflow.yaml       # GitHub Action workflow definition
├── config/
│   └── config.yaml                # Pipeline artifacts & path definitions
├── model/
│   └── model.h5                   # Serialized production-ready trained model
├── research/
│   ├── 01_data_ingestion.ipynb    # Data ingestion notebook prototyping
│   ├── test.yaml                  # Experiment test configuration
│   └── trials.ipynb               # Experimental prototyping & validation
├── scripts/
│   ├── ec2_setup.sh               # AWS EC2 Docker and AWS CLI provisioning
│   └── jenkins.sh                 # Jenkins server installation & setup
├── src/
│   └── cnnClassifier/
│       ├── __init__.py            # Centralized custom logging configuration
│       ├── components/            # Core business logic components
│       │   ├── data_ingestion.py      # Automated data retrieval and extraction
│       │   ├── prepare_base_model.py  # VGG16 base model & custom head assembly
│       │   ├── model_trainer.py       # Data augmentation & model training loop
│       │   └── evaluation.py          # Metric computation & MLflow tracking
│       ├── config/
│       │   └── configuration.py   # Configuration manager loading YAML configs
│       ├── constants/
│       │   └── __init__.py        # Constant path bindings
│       ├── entity/
│       │   └── config_entity.py   # Dataclass schemas for strict typing
│       ├── pipeline/              # Stage execution wrappers
│       │   ├── stage_01_data_ingestion.py
│       │   ├── stage_02_prepare_base_model.py
│       │   ├── stage_03_model_trainer.py
│       │   ├── stage_04_evaluation.py
│       │   └── predict.py             # Inference pipeline for image classification
│       └── utils/
│           └── common.py          # Robust helper functions (YAML, JSON, base64)
├── templates/
│   └── index.html                 # Modern web interface for live predictions
├── app.py                         # Flask application & REST API routes
├── main.py                        # Entrypoint to run all pipeline stages sequentially
├── Dockerfile                     # Docker container configuration
├── docker-compose.yml             # Container orchestration config
├── dvc.yaml                       # DVC stages, dependencies, and outputs definition
├── dvc.lock                       # Reproducible DVC pipeline lockfile
├── params.yaml                    # Hyperparameters (epochs, batch size, learning rate)
├── requirements.txt               # Project runtime dependencies
├── scores.json                    # Evaluation performance metrics
└── setup.py                       # Package setup and metadata
```

---

## 🔬 Machine Learning Pipeline Breakdown

### 1. Data Ingestion
- Automatically pulls the chest CT dataset from secure cloud storage.
- Validates payload integrity and extracts data into `artifacts/data_ingestion/Chest-CT-Scan-data`.

### 2. Base Model Preparation
- Loads pre-trained **VGG16** architecture initialized on ImageNet weights without top classification layers.
- Freezes feature-extraction convolutional layers to preserve low-level representations.
- Appends a classification head: Flatten layer followed by a Softmax Dense layer configured for binary disease classification.
- Compiles with **SGD optimizer** ($lr=0.01$) and **Categorical Crossentropy** loss.

### 3. Training & Data Augmentation
- Applies image augmentations to mitigate overfitting on medical imagery:
  - Random rotations ($40^\circ$)
  - Horizontal flipping
  - Width and height shifts ($0.2$)
  - Shear and zoom ($0.2$)
- Validation split: **20%**
- Trains model and exports the serialized artifact to `artifacts/training/model.h5`.

### 4. Evaluation & Experiment Tracking
- Evaluates model performance on the hold-out validation dataset.
- Saves classification loss and accuracy to `scores.json`.
- Automatically streams parameters and evaluation metrics to **MLflow** via **DagsHub** tracking URI with automated Model Registry capability.

---

## ⚙️ MLOps Principles & Tooling

| Capability | Tool / Implementation | Description |
| :--- | :--- | :--- |
| **Pipeline Versioning** | **DVC** | `dvc.yaml` defines dependencies, parameters, and outputs across all 4 stages. Enables caching and single-command pipeline reproduction (`dvc repro`). |
| **Experiment Tracking** | **MLflow + DagsHub** | Centralized dashboard tracking hyperparameter tuning, metrics, model artifacts, and registry. |
| **Code Modularity** | **Clean Architecture** | Decoupled entities, component classes, configuration managers, and execution pipelines. |
| **Containerization** | **Docker** | Self-contained, lightweight runtime environment ensuring reproducibility across development and cloud instances. |
| **CI/CD Automation** | **Jenkins & GitHub Actions** | Trigger-on-commit workflow building Docker images, uploading to **AWS ECR**, and zero-downtime deployment to **AWS EC2**. |

---

## 🚀 Getting Started

### Prerequisites
- Python 3.8 installed (Conda recommended)
- Git & Docker installed

### 1. Clone the Repository
```bash
git clone https://github.com/mustafaabadshah/Chest-CT-Scan-Classification-MLOps.git
cd Chest-CT-Scan-Classification-MLOps
```

### 2. Create and Activate Virtual Environment
```bash
conda create -n chest-env python=3.8 -y
conda activate chest-env
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Execute the Full Pipeline via DVC
To run all stages with pipeline dependency caching:
```bash
dvc repro
```
To inspect the pipeline Directed Acyclic Graph (DAG):
```bash
dvc dag
```

*Alternatively, execute the stages sequentially using Python:*
```bash
python main.py
```

### 5. Launch the Web Application
```bash
python app.py
```
Open your browser and navigate to:
```
http://localhost:8080
```

---

## 🐳 Running with Docker

### Build the Docker Image
```bash
docker build -t chest-ct-classifier:latest .
```

### Run the Container
```bash
docker run -p 8080:8080 chest-ct-classifier:latest
```

### Using Docker Compose
```bash
IMAGE_NAME=chest-ct-classifier:latest docker compose up -d
```

---

## Run with Docker

### Build the image
```bash
docker build -t chest-ct-classifier:latest .
```

### Run on port 8080
```bash
docker run -p 8080:8080 chest-ct-classifier:latest
```

---

## 🌐 API Reference

### 1. Web Interface
- **Route**: `GET /`
- **Description**: Returns the interactive web application to upload chest CT images and view real-time diagnostics.

### 2. Live Inference
- **Route**: `POST /predict`
- **Content-Type**: `application/json`
- **Request Body**:
  ```json
  {
    "image": "<BASE64_ENCODED_IMAGE_STRING>"
  }
  ```
- **Response**:
  ```json
  [
    {
      "image": "Normal"
    }
  ]
  ```

### 3. Remote Retraining Trigger
- **Route**: `GET /train` or `POST /train`
- **Description**: Remotely triggers `dvc repro` to retrain the pipeline on updated data.

---

## Endpoints

- `/` — Web interface (GET)
- `/health` — Health check (GET)
- `/version` — Version info (GET)
- `/predict` — Live inference (POST)

---

## ☁️ Continuous Integration & Deployment (AWS & Jenkins)

```mermaid
sequenceDiagram
    autonumber
    actor Dev as Developer
    participant GH as GitHub
    participant JK as Jenkins CI/CD
    participant ECR as AWS ECR
    participant EC2 as AWS EC2

    Dev->>GH: Push commit to main branch
    GH->>JK: Trigger Build via GitHub Actions / Webhook
    JK->>JK: Checkout repo & execute unit tests
    JK->>ECR: Authenticate & Build Docker Image
    JK->>ECR: Push Docker Image (tag: latest)
    JK->>EC2: SSH into server & pull latest Docker image
    EC2->>EC2: Run docker-compose up -d
    EC2-->>Dev: Serving live application on port 8080
```

### Production Setup Steps
1. **AWS EC2 Setup**: Provision an Ubuntu EC2 instance, configure security groups (allow inbound on port `8080` & `22`), and execute [`scripts/ec2_setup.sh`](file:///scripts/ec2_setup.sh).
2. **AWS ECR Setup**: Create a private ECR repository for storing the Docker container images.
3. **Jenkins Setup**: Execute [`scripts/jenkins.sh`](file:///scripts/jenkins.sh) on a dedicated Jenkins server, configure AWS and Docker credentials, and connect the pipeline to the repository's [`Jenkinsfile`](file:///.jenkins/Jenkinsfile).

---

## 👨‍💻 Author

**Mustafa Badshah**
- GitHub: [@mustafaabadshah](https://github.com/mustafaabadshah)
- Email: [mianmustafa926@gmail.com](mailto:mianmustafa926@gmail.com)

---

## 📄 License

This project is licensed under the MIT License — see the [LICENSE](file:///LICENSE) file for details.