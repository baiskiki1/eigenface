import React, { useRef, useState, useCallback } from 'react';
import Webcam from 'react-webcam';
import axios from 'axios';

function App() {
  const webcamRef = useRef(null);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [mode, setMode] = useState('camera');
  const [preview, setPreview] = useState(null); // State baru untuk preview gambar

  const processImage = async (imageData) => {
    setLoading(true);
    setPreview(imageData); // Tampilkan gambar di kotak preview
    try {
      const fetchRes = await fetch(imageData);
      const blob = await fetchRes.blob();
      const formData = new FormData();
      formData.append('file', blob, 'input.jpg');

      const res = await axios.post('http://localhost:8000/predict', formData);
      setResult(res.data);
    } catch (err) {
      alert("Koneksi gagal! Pastikan main.py sudah berjalan.");
    } finally {
      setLoading(false);
    }
  };

  const handleUpload = (e) => {
    const file = e.target.files[0];
    if (file) {
      const reader = new FileReader();
      reader.onloadend = () => processImage(reader.result);
      reader.readAsDataURL(file);
    }
  };

  return (
    <div className="min-h-screen bg-slate-900 text-white flex flex-col items-center p-8 font-sans">
      <h1 className="text-4xl font-black text-transparent bg-clip-text bg-gradient-to-r from-blue-400 to-cyan-400 mb-8 tracking-tighter">
        EIGENFACE SPATIAL RECOGNITION
      </h1>

      <div className="flex bg-slate-800 p-1 rounded-2xl mb-10 border border-slate-700 shadow-xl">
        <button onClick={() => { setMode('camera'); setPreview(null); setResult(null); }} className={`px-8 py-2 rounded-xl font-bold transition-all ${mode === 'camera' ? 'bg-blue-600 shadow-lg' : 'text-slate-500 hover:text-white'}`}>KAMERA</button>
        <button onClick={() => { setMode('upload'); setPreview(null); setResult(null); }} className={`px-8 py-2 rounded-xl font-bold transition-all ${mode === 'upload' ? 'bg-blue-600 shadow-lg' : 'text-slate-500 hover:text-white'}`}>UNGGAH</button>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-10 max-w-6xl w-full">
        <div className="bg-slate-800 p-6 rounded-[2.5rem] border border-slate-700 shadow-2xl relative overflow-hidden flex flex-col items-center justify-center">
          {mode === 'camera' ? (
            <>
              <Webcam audio={false} ref={webcamRef} screenshotFormat="image/jpeg" className="rounded-3xl w-full border border-slate-700" />
              <button onClick={() => processImage(webcamRef.current.getScreenshot())} disabled={loading} className="w-full mt-6 bg-blue-600 hover:bg-blue-500 py-4 rounded-2xl font-bold text-lg shadow-lg active:scale-95 transition-all">
                {loading ? "MENYELARASKAN..." : "DETEKSI REAL-TIME"}
              </button>
            </>
          ) : (
            <div className="w-full h-full min-h-[350px] flex flex-col items-center justify-center border-2 border-dashed border-slate-600 rounded-3xl bg-slate-900/50 p-4 overflow-hidden">
              {preview ? (
                <div className="relative w-full h-full flex flex-col items-center">
                  <img src={preview} alt="Preview" className="max-h-[300px] rounded-2xl border border-slate-700 object-contain mb-4" />
                  <button onClick={() => {setPreview(null); setResult(null);}} className="text-xs text-red-400 hover:text-red-300 font-bold underline">Hapus & Pilih Lagi</button>
                </div>
              ) : (
                <>
                  <input type="file" id="file-up" className="hidden" onChange={handleUpload} accept="image/*" />
                  <label htmlFor="file-up" className="cursor-pointer text-center group">
                    <div className="text-6xl mb-4 group-hover:scale-110 transition-transform">🖼️</div>
                    <p className="text-slate-300 font-bold text-xl">Klik untuk Pilih Gambar</p>
                    <div className="mt-6 bg-slate-700 px-8 py-3 rounded-2xl group-hover:bg-slate-600 transition-colors">Pilih File</div>
                  </label>
                </>
              )}
            </div>
          )}
        </div>

        <div className="bg-slate-800 p-10 rounded-[2.5rem] border border-slate-700 flex flex-col justify-center items-center relative overflow-hidden">
          <div className="absolute top-0 right-0 p-4 opacity-10 font-black text-6xl select-none">RESULT</div>
          <h2 className="text-slate-500 font-bold mb-10 tracking-[0.3em] uppercase text-xs">Informasi Subjek</h2>
          {result ? (
            <div className="text-center animate-in fade-in slide-in-from-bottom-4 duration-500">
              <p className="text-cyan-400 text-8xl font-black mb-4 tracking-tighter uppercase">{result.name}</p>
              <div className="bg-slate-900/50 px-6 py-2 rounded-2xl border border-slate-700 inline-block">
                <p className="text-slate-400 font-mono text-sm uppercase">Euc Dist: <span className="text-white font-bold">{result.confidence}</span></p>
              </div>
              <div className={`mt-10 px-8 py-3 rounded-2xl font-black text-sm tracking-widest ${result.name === "Tidak Dikenal" ? "bg-red-500/10 text-red-500 border border-red-500/20" : "bg-emerald-500/10 text-emerald-500 border border-emerald-500/20"}`}>
                {result.name === "Tidak Dikenal" ? "ACCESS DENIED" : "ACCESS GRANTED"}
              </div>
            </div>
          ) : (
            <div className="flex flex-col items-center opacity-20">
              <div className="w-24 h-24 bg-slate-700 rounded-full flex items-center justify-center text-4xl mb-6 shadow-inner">👤</div>
              <p className="text-slate-400 italic">Waiting for facial input...</p>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

export default App;