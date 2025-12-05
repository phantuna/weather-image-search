
# # pylint: disable=E1101, W0621, W0404, C0114, C0116, C0412, C0103

# import os
# import uuid
# import numpy as np
# import cv2
# from PIL import Image
# from sklearn.metrics.pairwise import cosine_similarity

# from keras.preprocessing import image
# from keras.applications.efficientnet import EfficientNetB3, preprocess_input


# FEATURE_FILE = "features.npy"
# PATH_FILE = "paths.npy"
# PCA_FILE = "pca_components.npy"
# LOCAL_DATA_DIR = "dataset"
# USER_DIR = os.path.join(LOCAL_DATA_DIR, "user_uploaded")
# os.makedirs(USER_DIR, exist_ok=True)

# # Load index
# features = np.load(FEATURE_FILE)
# paths = np.load(PATH_FILE, allow_pickle=True)
# pca_components = np.load(PCA_FILE)

# # CNN backbone
# cnn = EfficientNetB3(weights="imagenet", include_top=False, pooling="avg")

# def local_path(kaggle_path):
#     kaggle_path = kaggle_path.replace("\\", "/")
#     if "dataset/" in kaggle_path:
#         sub = kaggle_path.split("dataset/")[1]
#         return os.path.join("dataset", sub)
#     return kaggle_path

# def preprocess_image(img):
#     img = img.resize((300,300))
#     img = img.convert("RGB")
#     x = image.img_to_array(img)
#     x = np.expand_dims(x,0)
#     return preprocess_input(x)

# def color_feature(path):
#     img = cv2.imread(path)
#     img = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
#     hist = cv2.calcHist([img],[0,1,2],None,[4,4,4],[0,256,0,256,0,256])
#     hist = cv2.normalize(hist,hist).flatten()
#     return hist

# def extract_feature(img, img_path):
#     cnn_feat = cnn.predict(preprocess_image(img), verbose=0).flatten()
#     col_feat = color_feature(img_path)
#     return np.concatenate([cnn_feat, col_feat])

# def reduce_pca(vec):
#     return np.dot(vec, pca_components.T)

# def is_duplicate(vec, threshold=0.97):
#     sims = cosine_similarity([vec], features)[0]
#     best = float(np.max(sims))
#     return best >= threshold, best

# def add_to_dataset(img):
#     """Return: (save_path or None, vec, score)"""

#     temp_path = "temp_query.jpg"
#     img.save(temp_path)

#     raw = extract_feature(img, temp_path)
#     vec = reduce_pca(raw)

#     is_dup, score = is_duplicate(vec)

#     if is_dup:
#         return None, vec, score

#     # save new file
#     new_name = f"user_{uuid.uuid4().hex}.jpg"
#     save_path = os.path.join(USER_DIR, new_name)
#     img.save(save_path)

#     global features, paths
#     features = np.vstack([features, vec])
#     paths = np.append(paths, save_path)

#     np.save(FEATURE_FILE, features)
#     np.save(PATH_FILE, paths)

#     return save_path, vec, score

# def find_similar(vec, top_k=8):
#     sims = cosine_similarity([vec], features)[0]
#     idx = sims.argsort()[::-1][:top_k]
#     return idx, sims[idx]
