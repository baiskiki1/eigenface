import cv2
import numpy as np
import os

class EigenfaceSystem:
    def __init__(self, num_components=60):
        self.num_components = num_components
        self.mean_face = None
        self.eigenvectors = None
        self.weights = None
        self.labels = []
        self.img_size = (128, 128)

    def load_from_nested_folders(self, root_path):
        """Membaca citra dan menerapkan Histogram Equalization untuk kontras"""
        images = []
        labels = []
        
        if not os.path.exists(root_path):
            return None, None

        for person_name in os.listdir(root_path):
            person_folder = os.path.join(root_path, person_name)
            
            if os.path.isdir(person_folder):
                for filename in os.listdir(person_folder):
                    if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
                        path = os.path.join(person_folder, filename)
                        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
                        
                        if img is not None:
                            img = cv2.resize(img, self.img_size)
                            # Optimasi: Meratakan pencahayaan
                            img = cv2.equalizeHist(img)
                            
                            images.append(img.flatten())
                            labels.append(person_name)
        
        return (np.array(images).T, labels) if images else (None, None)

    def train(self, data_matrix, labels):
        """Proses PCA untuk ekstraksi ciri wajah"""
        self.labels = labels
        
        # 1. Hitung Wajah Rata-rata
        self.mean_face = np.mean(data_matrix, axis=1).reshape(-1, 1)
        
        # 2. Normalisasi Data
        normalized_data = data_matrix - self.mean_face
        
        # 3. Matriks Kovarian (Trik Komputasi)
        L = np.dot(normalized_data.T, normalized_data)
        eigenvalues, eigen_vectors_L = np.linalg.eig(L)
        
        # 4. Hitung Eigenvectors (Eigenfaces)
        self.eigenvectors = np.dot(normalized_data, eigen_vectors_L)
        
        # Urutkan dan ambil komponen terbaik
        idx = np.argsort(eigenvalues)[::-1]
        self.eigenvectors = self.eigenvectors[:, idx][:, :self.num_components]
        
        # 5. Proyeksi data ke Ruang Eigen (Weights)
        self.weights = np.dot(self.eigenvectors.T, normalized_data)
        
        print(f"--- Training Selesai ---")
        print(f"Total Citra Latih: {len(labels)}")
        print(f"Komponen Utama: {self.num_components}")

    def predict(self, test_img_path):
        """Pengenalan dengan Euclidean Distance"""
        img = cv2.imread(test_img_path, cv2.IMREAD_GRAYSCALE)
        if img is None: return None, None
        
        img = cv2.resize(img, self.img_size)
        img = cv2.equalizeHist(img) # Samakan perlakuan kontras
        img_flat = img.flatten().reshape(-1, 1)
        
        # Proyeksi citra uji
        normalized_img = img_flat - self.mean_face
        weight_test = np.dot(self.eigenvectors.T, normalized_img)
        
        # Hitung jarak terdekat
        distances = np.linalg.norm(self.weights - weight_test, axis=0)
        min_idx = np.argmin(distances)
        
        return self.labels[min_idx], distances[min_idx]

# --- MAIN PROGRAM ---

if __name__ == "__main__":
    # Path otomatis ke folder tempat file .py berada
    base_path = os.path.dirname(os.path.abspath(__file__))
    folder_depan = os.path.join(base_path, "depan")
    folder_samping = os.path.join(base_path, "samping")

    # Inisialisasi (Naikkan komponen ke 60 untuk detail lebih tajam)
    system = EigenfaceSystem(num_components=60)

    print("[STEP 1] Mengumpulkan data dari folder Depan & Samping...")
    data_d, labels_d = system.load_from_nested_folders(folder_depan)
    data_s, labels_s = system.load_from_nested_folders(folder_samping)

    if data_d is not None and data_s is not None:
        # GABUNGKAN DATA: Sistem belajar dari tampak depan DAN samping
        data_all = np.hstack((data_d, data_s))
        labels_all = labels_d + labels_s
        
        # Proses Belajar
        system.train(data_all, labels_all)

        print("\n[STEP 2] Memulai Evaluasi Akurasi...")
        correct = 0
        total = 0

        # Uji coba ulang menggunakan folder samping sebagai input
        for person_name in os.listdir(folder_samping):
            p_folder = os.path.join(folder_samping, person_name)
            if os.path.isdir(p_folder):
                for filename in os.listdir(p_folder):
                    if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
                        path_uji = os.path.join(p_folder, filename)
                        
                        pred, score = system.predict(path_uji)
                        
                        is_correct = (pred == person_name)
                        if is_correct: correct += 1
                        total += 1
                        
                        status = "BERHASIL" if is_correct else f"GAGAL (Pred: {pred})"
                        print(f"Subjek: {person_name} -> {status}")

        if total > 0:
            accuracy = (correct / total) * 100
            print("\n" + "="*40)
            print(f"HASIL AKURASI FINAL: {accuracy:.2f}%")
            print(f"Benar: {correct} / Dari: {total} foto")
            print("="*40)
    else:
        print("Folder depan atau samping kosong. Pastikan ada gambar di dalamnya.")