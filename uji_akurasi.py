import cv2
import os
import numpy as np
from model import EigenfaceManager

def hitung_statistik():
    manager = EigenfaceManager()
    base_path = os.path.dirname(os.path.abspath(__file__))
    
    print("\n--- MEMULAI PENGUJIAN AKURASI OTOMATIS ---")
    count = manager.train(base_path)
    if count == 0:
        print("Error: Tidak ada gambar di folder depan/samping!")
        return
        
    print(f"Sistem dilatih dengan {count} gambar.\n")

    y_true = [] 
    y_pred = [] 
    
    folders = ['depan', 'samping']
    total_uji = 0
    benar = 0

    for folder in folders:
        path = os.path.join(base_path, folder)
        if not os.path.exists(path): continue
        
        for person_name in os.listdir(path):
            person_path = os.path.join(path, person_name)
            if os.path.isdir(person_path):
                for img_name in os.listdir(person_path):
                    img_path = os.path.join(person_path, img_name)
                    img = cv2.imread(img_path)
                    
                    if img is not None:
                        pred_name, score = manager.predict(img)
                        
                        # Ambang batas/Threshold 5000 (sesuaikan dengan main.py)
                        pred_final = pred_name if score < 5000 else "Tidak Dikenal"
                        
                        is_correct = (pred_final.lower() == person_name.lower())
                        
                        total_uji += 1
                        if is_correct:
                            benar += 1

    akurasi = (benar / total_uji) * 100 if total_uji > 0 else 0

    print("="*40)
    print(f"HASIL EVALUASI MODEL EIGENFACE")
    print("="*40)
    print(f"Total Data Uji     : {total_uji} Gambar")
    print(f"Prediksi Benar     : {benar}")
    print(f"Prediksi Salah     : {total_uji - benar}")
    print(f"PERSENTASE AKURASI : {akurasi:.2f}%")
    print("="*40)

if __name__ == "__main__":
    hitung_statistik()