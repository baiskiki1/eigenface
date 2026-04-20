import React, { useRef, useState, useCallback } from 'react';
import Webcam from 'react-webcam';
import axios from 'axios';

function App() {
  const webcamRef = useRef(null);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);

  const capture = useCallback(async () => {
    const imageSrc = webcamRef.current.getScreenshot();
    if (!imageSrc) return;

    setLoading(true);
    // Ubah base64 ke Blob
    const fetchRes = await fetch(imageSrc);
    const blob = await fetchRes.blob();
    const formData = new FormData();
    formData.append('file', blob, 'frame.jpg');

    try {
      const res = await axios.post('http://localhost:8000/predict', formData);
      setResult(res.data);
    } catch (err) {
      console.error("Gagal koneksi ke API");
    } finally {
      setLoading(false);
    }
  }, [webcamRef]);

  return (
    <div className="min-h-screen bg-slate-900 text-white flex flex-col items-center p-8">
      <h1 className="text-3xl font-bold mb-8 border-b-4 border-blue-500">
        EIGENFACE REAL-TIME SYSTEM
      </h1>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-10 max-w-5xl w-full">
        {/* Kolom Kamera */}
        <div className="bg-slate-800 p-4 rounded-2xl shadow-2xl">
          <Webcam
            audio={false}
            ref={webcamRef}
            screenshotFormat="image/jpeg"
            className="rounded-lg w-full"
          />
          <button
            onClick={capture}
            disabled={loading}
            className="w-full mt-4 bg-blue-600 hover:bg-blue-700 py-3 rounded-xl font-bold transition-all"
          >
            {loading ? "Menganalisis..." : "DETEKSI WAJAH"}
          </button>
        </div>

        {/* Kolom Hasil */}
        <div className="bg-slate-800 p-8 rounded-2xl flex flex-col justify-center items-center">
          <h2 className="text-xl text-slate-400 mb-4 font-semibold">HASIL ANALISIS</h2>
          {result ? (
            <div className="text-center">
              <p className="text-5xl font-black text-green-400 mb-2 uppercase">
                {result.name}
              </p>
              <p className="text-slate-400">Euclidean Distance: <span className="text-white font-mono">{result.confidence}</span></p>
              <div className="mt-6 p-4 bg-green-900/30 rounded-lg border border-green-500">
                Akses Diberikan: Wajah Terverifikasi
              </div>
            </div>
          ) : (
            <div className="text-slate-500 italic">Silakan ambil gambar untuk verifikasi</div>
          )}
        </div>
      </div>
      
      <footer className="mt-20 text-slate-500 text-sm">
        Muhammad Bais Al Hakiki - Skripsi 2026
      </footer>
    </div>
  );
}

export default App;