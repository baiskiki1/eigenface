import cv2
import numpy as np
import os

class EigenfaceManager:
    def __init__(self):
        # Menggunakan model Eigenface
        self.model = cv2.face.EigenFaceRecognizer_create()
        self.labels_name = {}
        self.img_size = (100, 100)
        # Detektor koordinat wajah untuk alignment
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

    def preprocess_face(self, img):
        """Mencari wajah, memotongnya (crop), dan normalisasi koordinat"""
        if len(img.shape) > 2:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            
        faces = self.face_cascade.detectMultiScale(img, 1.3, 5)
        if len(faces) > 0:
            (x, y, w, h) = faces[0]
            roi = img[y:y+h, x:x+w]
            return cv2.resize(roi, self.img_size)
        
        # Jika gagal deteksi kotak wajah, paksa resize gambar asli
        return cv2.resize(img, self.img_size)

    def train(self, base_path):
        faces = []
        labels = []
        label_id = 0
        
        folders = ['depan', 'samping']
        for folder in folders:
            path = os.path.join(base_path, folder)
            if not os.path.exists(path): continue
            
            for person_name in os.listdir(path):
                person_path = os.path.join(path, person_name)
                if os.path.isdir(person_path):
                    self.labels_name[label_id] = person_name
                    for img_name in os.listdir(person_path):
                        img_path = os.path.join(person_path, img_name)
                        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                        if img is not None:
                            img_aligned = self.preprocess_face(img)
                            faces.append(img_aligned)
                            labels.append(label_id)
                    label_id += 1
        
        if len(faces) > 0:
            self.model.train(faces, np.array(labels))
        return len(faces)

    def predict(self, img):
        img_ready = self.preprocess_face(img)
        img_ready = cv2.equalizeHist(img_ready) # Normalisasi cahaya
        
        label, confidence = self.model.predict(img_ready)
        name = self.labels_name.get(label, "Unknown")
        return name, confidence