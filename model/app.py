# pylint: disable=E1101, W0621, W0404, C0114, C0116, C0412, C0103

import os
import uuid
import numpy as np
import cv2
import streamlit as st
from PIL import Image
from sklearn.metrics.pairwise import cosine_similarity

from keras.preprocessing import image
from keras.applications.efficientnet import EfficientNetB3, preprocess_input


FEATURE_FILE = "features.npy"
PATH_FILE = "paths.npy"
PCA_FILE = "pca_components.npy"
LOCAL_DATA_DIR = "dataset"  # folder chứa ảnh thật trên máy
USER_DIR = os.path.join(LOCAL_DATA_DIR, "user_uploaded")
os.makedirs(USER_DIR, exist_ok=True)

# Load index
features = np.load(FEATURE_FILE)
paths = np.load(PATH_FILE, allow_pickle=True)
pca_components = np.load(PCA_FILE)

# Load CNN backbone
cnn = EfficientNetB3(weights="imagenet", include_top=False, pooling="avg")


# ----------------------------
# FIX PATH
# ----------------------------
def local_path(kaggle_path):
    parts = kaggle_path.replace("\\", "/").split("/")
    if "dataset" not in parts:
        return kaggle_path
    idx = parts.index("dataset")
    sub_path = "/".join(parts[idx+1:])
    return os.path.join(LOCAL_DATA_DIR, sub_path)


# ----------------------------
# PREPROCESS & FEATURES
# ----------------------------
def preprocess_image(img):
    img = img.resize((300,300))
    img = img.convert("RGB")
    x = image.img_to_array(img)
    x = np.expand_dims(x,0)
    return preprocess_input(x)

def color_feature(path):
    img = cv2.imread(path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([img],[0,1,2],None,[4,4,4],[0,256,0,256,0,256])
    hist = cv2.normalize(hist,hist).flatten()
    return hist

def extract_feature(img, img_path=None):
    cnn_feat = cnn.predict(preprocess_image(img), verbose=0).flatten()
    col_feat = color_feature(img_path) if img_path else np.zeros(64)
    return np.concatenate([cnn_feat, col_feat])

def reduce_pca(vec):
    return np.dot(vec, pca_components.T)


# ----------------------------
# DUPLICATE CHECK
# ----------------------------
def is_duplicate(vec, threshold=0.97):
    """Kiểm tra ảnh có giống ảnh dataset không."""
    sims = cosine_similarity([vec], features)[0]
    max_sim = float(np.max(sims))
    return max_sim >= threshold, max_sim


# ----------------------------
# UPDATE DATASET
# ----------------------------
def add_to_dataset(img):
    # lưu file tạm
    temp_path = "temp_query.jpg"
    img.save(temp_path)

    raw = extract_feature(img, temp_path)
    vec = reduce_pca(raw)

    # Kiểm tra ảnh trùng
    is_dup, sim = is_duplicate(vec)
    if is_dup:
        st.warning(f"⚠ Ảnh trùng (similarity={sim:.3f}) → Không lưu vào dataset")
        return None, vec

    # Tạo thư mục user_uploaded nếu chưa có
    USER_DIR = os.path.join(LOCAL_DATA_DIR, "user_uploaded")
    os.makedirs(USER_DIR, exist_ok=True)

    # Lưu ảnh vào thư mục riêng
    new_name = f"user_{uuid.uuid4().hex}.jpg"
    save_path = os.path.join(USER_DIR, new_name)
    img.save(save_path)

    # Cập nhật index
    global features, paths
    features = np.vstack([features, vec])
    paths = np.append(paths, save_path)

    # Lưu file update
    np.save(FEATURE_FILE, features)
    np.save(PATH_FILE, paths)

    st.success(f"✔ Ảnh mới đã lưu: {save_path}")
    return save_path, vec



# ----------------------------
# FIND SIMILAR IMAGES
# ----------------------------
def find_similar(vec, top_k=8):
    sims = cosine_similarity([vec], features)[0]
    idx = sims.argsort()[::-1][:top_k]
    return idx, sims[idx]


# ----------------------------
# STREAMLIT UI
# ----------------------------
st.title("🔍 Image Search (EfficientNet + PCA 256D)")

uploaded = st.file_uploader("Tải ảnh lên:", type=["jpg","jpeg","png"])

if uploaded:
    img = Image.open(uploaded).convert("RGB")
    st.image(img, width=300, caption="Ảnh Query")

    # THÊM ẢNH VÀO DATASET
    save_path, vec = add_to_dataset(img)

    # TÌM ẢNH GIỐNG
    idxs, sims = find_similar(vec)

    st.subheader("Ảnh giống nhất:")
    row1 = st.columns(4)
    row2 = st.columns(4)
    row3 = st.columns(4)
    
    rows = [row1, row2, row3]

    n = 0
    for row in rows:
        for col in row:
            if n >= len(idxs): break
            fp = local_path(paths[idxs[n]])
            try:
                im = Image.open(fp)
                col.image(im, caption=f"sim={sims[n]:.3f}", use_container_width=True)
            except:
                col.error(f"Lỗi mở ảnh: {fp}")
            n += 1
