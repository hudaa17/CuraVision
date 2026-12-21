CURA VISION – CONNECTED STREAMLIT ACADEMIC PROTOTYPE

CONTENTS
- Cura_Vision_App.py: Streamlit application
- final_model.keras: supplied trained severity model (MobileNetV2)
- triage_filter.py: experimental pretrained CLIP first-stage screening
- model_loader.py: severity-model loading with specific error messages + Grad-CAM helpers
- check_environment.py: one-command health check (Python, packages, model, Grad-CAM, optional CLIP)
- evaluate_triage_images.py: evaluate screening on your own labelled images
- test_triage_gate.py: unit tests for the accept/reject/review gate, CLIP tokenisation/preprocessing, error handling
- test_model_loader.py: unit tests for model-file diagnostics and the Grad-CAM overlay
- requirements.txt: Python 3.11 dependencies
- .streamlit/config.toml: light theme configuration

IMPORTANT MODEL LABEL CLARIFICATION
The application interface displays the requested model label “VGG16”. The supplied
final_model.keras weights are still the original MobileNetV2 model. The inference
preprocessing remains MobileNetV2 preprocessing so the existing model continues to
work. Changing the UI label does NOT convert the model architecture or weights into
VGG16. This is a display-label change only and should be described accurately in
academic documentation and demonstrations.

RUN (PYTHON 3.11 RECOMMENDED)
Python 3.10 and 3.12 should also work. Python 3.13 or newer is NOT supported
(PyTorch 2.2.2, used by the CLIP filter, has no 3.13 build). Use 64-bit Python.

Windows (CMD):
1. Extract the ZIP and open CMD in the extracted folder.
2. Check you have 3.11:   py -3.11 --version
   (If it is missing, install Python 3.11 from python.org and tick "Add to PATH".)
3. Create and activate a virtual environment:
   py -3.11 -m venv venv
   venv\Scripts\activate
4. Install dependencies (large downloads - use a stable connection):
   python -m pip install --upgrade pip
   python -m pip install -r requirements.txt --default-timeout=600 --retries=15
5. Check everything works (see "DIAGNOSTICS" below):
   python check_environment.py
6. Run:
   python -m streamlit run Cura_Vision_App.py

macOS / Linux:
   python3.11 -m venv venv
   source venv/bin/activate
   python -m pip install --upgrade pip
   python -m pip install -r requirements.txt --default-timeout=600 --retries=15
   python check_environment.py
   python -m streamlit run Cura_Vision_App.py

Why these versions: final_model.keras was saved with Keras 3.15.1, so Keras must be
3.15.1 or newer (an older Keras can fail to load it). NumPy must stay below 2.0 because
PyTorch 2.2.2 was built against NumPy 1.x.

If you are upgrading an existing environment, the safest route is to delete the old
"venv" folder and create a new one with the steps above.


DIAGNOSTICS (WHEN SOMETHING DOES NOT LOAD)
- python check_environment.py            Python version, package versions, final_model.keras,
                                         a test prediction and a Grad-CAM test.
- python check_environment.py --clip     Also loads CLIP (first run downloads about 600 MB).
- python model_loader.py --check         Severity model only.
- python triage_filter.py --check        CLIP screening only (optionally: --image photo.jpg).
The app itself now explains failures in plain language. Each message names the stage that
failed and how to fix it:
  Severity model : file (missing/corrupt/Git-LFS pointer), dependencies (TensorFlow/Keras
                   not installed), model_load (e.g. Keras older than the one that saved the
                   model), model_check (wrong input size/class count or failed test prediction).
  CLIP screening : dependencies, model_load (no internet / corrupt cache / bad path),
                   text_encoding, image_preprocessing (bad or tiny image), inference.
Press "Retry loading model" in the app after fixing a problem; no restart is needed for
the screening model.


EXPERIMENTAL FIRST-STAGE IMAGE SCREENING (NEW)
- Before the Grade 1–4 model runs, Cura Vision now uses the pretrained OpenAI CLIP
  ViT-B/32 model in zero-shot mode to compare the upload with descriptions of:
  (1) suspected diabetic foot ulcer, (2) healthy foot, and (3) unrelated/non-foot image.
- A clear DFU-suspected result is allowed to Stage 2. A clear healthy-foot or
  non-foot result is rejected. Low-similarity or close/uncertain results are deferred
  for clinician review. If the screening model cannot load, severity prediction is
  blocked (fail-closed behavior).
- This does NOT alter final_model.keras, its MobileNetV2 preprocessing, Grade 1–4
  output, Grad-CAM, or report generation.
- CLIP is a general-purpose image/text model, not a clinically validated DFU detector.
  Its similarity values are not calibrated probabilities. It may miss ulcers or
  misclassify healthy feet/random pictures. The screening feature is experimental,
  for academic demonstration only, and must not be used for diagnosis or treatment.
- First use downloads the CLIP model from Hugging Face (internet required; model
  weights are several hundred MB). PyTorch CPU and Transformers are included in
  requirements.txt. Install with a stable connection and the extended timeout above.
- Offline / locked-down computers: download "openai/clip-vit-base-patch32" on a machine
  with internet (for example: huggingface-cli download openai/clip-vit-base-patch32
  --local-dir clip_local), copy the folder across and start the app with the environment
  variable CURA_CLIP_PATH pointing at it (Windows CMD: set CURA_CLIP_PATH=C:\path\clip_local).

HOW STAGE 1 DECIDES (triage_filter.py)
- Text prompts are tokenised to CLIP's fixed 77-token context (padding="max_length",
  truncation on). A prompt that would be cut off is reported as an error, not silently shortened.
- Uploaded images are EXIF-rotated, transparency is flattened onto white, huge images are
  downscaled, and non-square photos are padded to a square so the edges of the wound are
  not cropped away, then passed through CLIP's own image processor (224 x 224, CLIP mean/std).
- Scores are cosine similarities for: dfu_suspected, healthy_foot, not_foot.
  ACCEPT_DFU : dfu_suspected is the top class, similarity >= 0.25 AND leads the runner-up by >= 0.025.
  REJECT     : healthy_foot or not_foot is the top class with the same two conditions.
  REVIEW     : everything else - low similarity, close scores, NaN/missing scores, or any error.
  Only ACCEPT_DFU reaches the severity model. Reason codes (CLEAR_DFU, CLEAR_HEALTHY,
  CLEAR_NOT_FOOT, LOW_SIMILARITY, LOW_MARGIN, INVALID_SCORES, SCREENING_UNAVAILABLE) are
  shown in the app and saved in triage_evaluation.csv.
- Threshold comparisons are rounded to 6 decimals so 0.025 means 0.025 (no floating-point surprises).

TEST THE FILTER ON YOUR OWN IMAGES BEFORE TRUSTING IT
1. Create a folder named validation_images beside the app.
2. Inside it, create exactly these folders: dfu, healthy, non_foot.
3. Put representative ulcer-foot images in dfu, healthy-foot images in healthy,
   and unrelated images (cars, pets, flowers, scenery, etc.) in non_foot.
   Use images that are separate from any images used to develop/tune the project.
4. Run: python evaluate_triage_images.py validation_images
5. Review validation_images/triage_evaluation.csv. Pay particular attention to any
   healthy/non_foot image marked ACCEPT_DFU (false accept) and any DFU image marked
   REJECT (false reject). Ask a clinician to review these cases.
6. Do not change MIN_SIMILARITY / MIN_MARGIN in triage_filter.py based on a tiny
   sample. Tune only with a sufficiently representative labelled validation set,
   then evaluate again on a separate held-out set.

The uploaded ZIP did not include labelled validation images, so no real-image
performance result is claimed here. Unit tests only verify the software gate logic.

UNIT TESTS
Run: python -m unittest test_triage_gate.py test_model_loader.py -v
These need only Pillow, NumPy and Matplotlib; they do not download CLIP or load TensorFlow.
They verify the software logic (decision gate, tokenisation call, image preprocessing, error
reporting, file diagnostics, Grad-CAM overlay). They do NOT prove that CLIP or the severity model
classifies real images correctly - use evaluate_triage_images.py with labelled images for that.

GRAD-CAM
- Grad-CAM is computed from the last 4-D feature map of the severity model.
- If it cannot be computed, the app now says so and shows no heatmap. (Previous versions drew a
  decorative blob in that case, which looked like an explanation but was not one.)

CONNECTED WORKFLOWS
- Patient registration creates a stable patient ID linked to the patient's login ID.
- Clinicians can register patients and select existing patients for assessments.
- Assessment rows store patient ID, patient login ID, clinician login ID, model label and result.
- Patient reports are filtered by the signed-in patient's login ID.
- New AI assessments are marked “Pending review”. Clinicians can review and approve
them in Patient Records. Patient history shows the review status.

ACCOUNT SECURITY FEATURES
- Passwords are stored as PBKDF2-HMAC-SHA256 salted hashes.
- Signed-in users can change their password in Account & Security.
- Admin users can inspect recent audit events. Login, logout, patient/clinician creation,
prediction creation, clinician approval and password changes are logged.
- The login page does not display administrator credentials.

ADMIN-ASSISTED FORGOTTEN-PASSWORD RESET (NO EMAIL REQUIRED)
1. On the login page, the user opens “Forgot password?” and is told to contact the
   Cura Vision administrator with their registered login ID or Patient ID.
2. The administrator signs in and opens User Management.
3. Under “Administrator-assisted password reset”, the admin selects the patient's
   or clinician's account and clicks “Generate temporary password”.
4. The application displays a strong temporary password once. The administrator must
   copy it and share it privately with the account holder. Do not post it publicly.
5. The user signs in with the temporary password. Cura Vision requires the user to
   create a new password (minimum 10 characters) before entering the workspace.
6. The reset and password replacement are recorded in the security audit log.

No Gmail account, SMTP credentials, secrets.toml, email OTP, or external email service
is needed for this password recovery workflow. The account's email/login ID is used as
a unique account identifier; it does not need to be a working mailbox for admin reset.

DEFAULT DEMONSTRATION ADMIN ACCOUNT
- Login ID: admin@curavision.in
- Password: Admin@12345
Change this password immediately after the first login. Do not use these demonstration
credentials on a public or real-patient deployment.

SECURE DEPLOYMENT CHECKLIST
- Change the default demonstration administrator password immediately.
- Use HTTPS behind a properly configured reverse proxy for any hosted deployment.
- Restrict database and uploaded-image file permissions; encrypt backups at rest.
- Use a managed database, backups, access monitoring and a documented retention policy.
- Do not use real patient data in an unsecured demo deployment.
- Admin-assisted recovery relies on the administrator verifying the user's identity
  outside the application before issuing a temporary password. Do not reset accounts
  based only on an unverified message or request.

This is an academic research prototype, not a certified medical device. AI results
must be independently reviewed by a qualified clinician and are not a diagnosis.


ROLES AND PERMISSIONS
  Administrator : manages access only (create clinicians, reset passwords, activate/deactivate accounts,
                  read-only Assessment Overview with CSV export, security audit log). Cannot run predictions.
  Clinician     : the only role that can run Predict (Stage 1 screening + Stage 2 Grade 1-4), review/approve
                  results with a clinical note, register patients and download any patient's report.
  Patient       : views their own saved assessments under My Reports and downloads their report (PDF) or a
                  CSV summary. Patients cannot run predictions. Reports show "awaiting clinician review"
                  until a clinician approves the result.
