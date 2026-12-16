# DefectLens – Visual Reference-Gallery Defect Inspector

## Project Overview

DefectLens is an image-based defect inspection system that compares an uploaded component image against stored reference images to identify potential defects.

The application uses a pretrained MobileNetV3 Large model to extract image features and cosine similarity to compare the inspection image with good reference images.

The system provides a PASS or DEFECT verdict based on a configurable similarity threshold.

## Key Features

- Upload and manage reference images.
- Categorize references as Good, Surface Crack, or Missing Pin.
- Extract image embeddings using MobileNetV3 Large.
- Compare images using cosine similarity.
- Generate PASS / DEFECT inspection results.
- Display top 3 matching reference images.
- Store inspection history in MongoDB.
- View dashboard statistics.
- Delete inspection records.
- Web-based dashboard using HTML, CSS, and JavaScript.
- REST API built with FastAPI.

## Technology Stack

- Python
- FastAPI
- PyTorch
- Torchvision
- MobileNetV3 Large
- Pillow
- NumPy
- MongoDB
- PyMongo
- HTML, CSS, JavaScript
- Postman

## Project Structure

```text
DefectLense/
│
├── backend/
│   └── app/
│       ├── database/
│       │   └── mongodb.py
│       ├── routes/
│       │   ├── reference.py
│       │   └── inspection.py
│       ├── services/
│       │   └── embedder.py
│       └── main.py
│
├── dataset/
│   ├── good/
│   ├── surface_crack/
│   └── missing_pin/
│
├── frontend/
│   ├── index.html
│   ├── style.css
│   └── script.js
│
├── notebooks/
│
├── extract_features.py
├── compare_embeddings.py
├── calibrate_threshold.py
├── test_embedder.py
├── test_models.py
├── test_mongodb.py
├── requirements.txt
├── postman_collection.json
├── .gitignore
└── README.md
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd DefectLense
```

### 2. Create Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure MongoDB

Make sure MongoDB is installed and running locally.

Default connection:

```text
mongodb://localhost:27017/
```

Database:

```text
defectlens
```

Collections:

- reference_items
- inspections

### 5. Start Backend

```bash
python -m uvicorn backend.app.main:app --reload
```

Backend URL:

http://127.0.0.1:8000

Swagger API documentation:

http://127.0.0.1:8000/docs

### 6. Start Frontend

Open another terminal from the project root:

```bash
python -m http.server 5500
```

Open:

http://127.0.0.1:5500/frontend/

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| POST | `/api/v1/reference` | Upload reference image |
| GET | `/api/v1/reference` | Get reference images |
| GET | `/api/v1/reference/image/{reference_id}` | Retrieve reference image |
| POST | `/api/v1/inspect` | Inspect component image |
| GET | `/api/v1/inspections` | Get inspection history |
| GET | `/api/v1/inspections/stats` | Get inspection statistics |
| DELETE | `/api/v1/inspections/{inspection_id}` | Delete inspection |

## Inspection Methodology

1. Upload a component image.
2. Convert the image into RGB format.
3. Resize and normalize the image.
4. Extract a 960-dimensional feature embedding using MobileNetV3 Large.
5. Normalize the feature vector.
6. Calculate cosine similarity against stored good reference embeddings.
7. Compare the best similarity score with the configured threshold.
8. Return the inspection verdict and top matching references.

## Similarity Threshold

The provisional similarity threshold used in the current implementation is:

```text
0.4437
```

A similarity score at or above the threshold is classified as PASS; a score below the threshold is classified as DEFECT.

The threshold was calibrated using a small sample dataset and should be validated with a larger, independent dataset before production use.

## Model Comparison

Two pretrained feature extractors were evaluated:

- ResNet50
- MobileNetV3 Large

MobileNetV3 Large showed a better same-category versus different-category similarity gap in the current small experiment.

The selected feature extractor is MobileNetV3 Large.

## Testing

The API can be tested using:

- FastAPI Swagger UI
- Postman

The Postman collection is included as:

```text
postman_collection.json
```

## Limitations

- The available dataset is small.
- The similarity threshold is provisional.
- Performance may vary with lighting, image angle, background, and component variations.
- The system requires further validation with a larger and more diverse dataset.
- The current approach uses visual similarity rather than a dedicated trained defect classifier.

## Future Improvements

- Expand the reference image dataset.
- Validate thresholds using independent test images.
- Improve defect localization.
- Add more component categories.
- Evaluate additional feature extraction models.
- Deploy the API to a cloud environment.

## Author

DefectLens – Dharmika Gajera


## AI Assistance and Chatbot Conversation Links

ChatGPT was used as a supporting tool during the development of DefectLens for technical discussions, understanding concepts, debugging assistance, and resolving implementation issues.

The conversations helped with:
- Understanding PyTorch and MobileNetV3.
- Understanding image feature extraction and cosine similarity.
- FastAPI and MongoDB implementation discussions.
- API testing and debugging.
- Understanding model evaluation and similarity threshold calibration.
- Documentation and project structure guidance.

### ChatGPT Conversation Links

1. **DefectLens Project Development:** https://chatgpt.com/c/6b22622f-b054-83ee-bbda-7718aa82e162

*Note: These links are shared for transparency and documentation of AI-assisted learning and development.*
