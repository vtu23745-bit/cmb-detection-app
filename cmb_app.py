import streamlit as st
import numpy as np
import cv2

st.set_page_config(page_title="CMB Detection", layout="centered")
st.title("🧠 False Positive Reduction in CMB Detecting using Morphological Filtering")

st.write("Upload an MRI brain image to detect possible Cerebral Microbleeds (CMBs).")

uploaded_file = st.file_uploader("Upload MRI Image", type=['png', 'jpg', 'jpeg'])

if uploaded_file is not None:
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_GRAYSCALE)
else:
    img = np.zeros((256, 256), dtype=np.uint8)
    cv2.circle(img, (128, 128), 10, (50), -1)
    cv2.circle(img, (80, 180), 8, (60), -1)
    st.warning("No image uploaded — showing test image.")

st.image(img, caption="Original MRI Image", use_container_width=True)

img_eq = cv2.equalizeHist(img)
img_filtered = cv2.medianBlur(img_eq, 3)

_, binary = cv2.threshold(img_filtered, 40, 255, cv2.THRESH_BINARY_INV)
kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3,3))
opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)

num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(opened, connectivity=8)
output = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
count = 0
for i in range(1, num_labels):
    x, y, w, h, area = stats[i]
    if 10 < area < 200:
        cv2.rectangle(output, (x, y), (x+w, y+h), (0, 255, 0), 1)
        count += 1

st.image(cv2.cvtColor(output, cv2.COLOR_BGR2RGB),
         caption=f"Detected CMBs — Count: {count}",
         use_container_width=True)

st.success(f"✅ Detection Completed — {count} CMB(s) Found")
