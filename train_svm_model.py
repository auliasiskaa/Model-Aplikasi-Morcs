import os
import pandas as pd
import re
import string
from collections import Counter
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, accuracy_score
from imblearn.over_sampling import RandomOverSampler
import joblib

# ========================
# 1. Load dan Bersihkan Data
# ========================
df = pd.read_csv("REPORT_REDMINE_31-08-2024 - REPORT_REDMINE_31-08-2024.csv", encoding="ISO-8859-1")
df = df.dropna(subset=["Perihal", "Prioritas"])

# ========================
# 2. Preprocessing Teks
# ========================
def clean_text(text):
    text = text.lower()
    text = re.sub(r"\d+", "", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    return text.strip()

df["Perihal"] = df["Perihal"].apply(clean_text)

# ========================
# 3. Vektorisasi Teks dan Encode Label
# ========================
vectorizer = TfidfVectorizer(stop_words='english')
X = vectorizer.fit_transform(df["Perihal"])  # ✅ Fit dilakukan di sini

encoder = LabelEncoder()
y = encoder.fit_transform(df["Prioritas"])

print("Distribusi Awal Label:", Counter(y))

# ========================
# 4. Oversampling
# ========================
ros = RandomOverSampler(random_state=42)
X_resampled, y_resampled = ros.fit_resample(X, y)

print("Distribusi Setelah Oversampling:", Counter(y_resampled))

# ========================
# 5. Split Data
# ========================
X_train, X_test, y_train, y_test = train_test_split(
    X_resampled, y_resampled, test_size=0.2, random_state=42, stratify=y_resampled
)

# ========================
# 6. Latih Model SVM
# ========================
model = SVC(kernel='linear', probability=True, class_weight='balanced')
model.fit(X_train, y_train)

# ========================
# 7. Evaluasi Model
# ========================
y_pred = model.predict(X_test)

print("\n=== Evaluasi Model ===")
print("Akurasi:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred, target_names=encoder.classes_))

# ========================
# 8. Simpan Model & Alat Bantu
# ========================
model_dir = "modelbaru"
os.makedirs(model_dir, exist_ok=True)

joblib.dump(model, os.path.join(model_dir, "svm_model.pkl"))
joblib.dump(vectorizer, os.path.join(model_dir, "vectorizer.pkl"))
joblib.dump(encoder, os.path.join(model_dir, "label_encoder.pkl"))

print("\n✅ Model dan alat bantu berhasil disimpan!")
