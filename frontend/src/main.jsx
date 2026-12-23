import { createRoot } from 'react-dom/client'
import { useState } from 'react'

const API = import.meta.env.VITE_API_URL || '/api'

function App() {
  const [file, setFile] = useState(null)
  const [url, setUrl] = useState('')
  const [result, setResult] = useState(null)
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const isVideo = file?.type.startsWith('video/')

  function choose(e) {
    const f = e.target.files[0]
    if (url) URL.revokeObjectURL(url)
    setFile(f || null)
    setUrl(f ? URL.createObjectURL(f) : '')
    setResult(null)
    setError('')
  }

  async function send() {
    setBusy(true)
    setError('')
    const body = new FormData()
    body.append('file', file)
    const start = performance.now()
    try {
      const res = await fetch(`${API}/detect/${isVideo ? 'video' : 'image'}`, { method: 'POST', body })
      const json = await res.json()
      if (!res.ok) throw new Error(json.detail || res.status)
      setResult({ ...json, total_ms: Math.round(performance.now() - start) })
    } catch (err) {
      setError(`Lỗi: ${err.message}`)
    }
    setBusy(false)
  }

  return (
    <main style={{ maxWidth: 720, margin: '24px auto', padding: 16, fontFamily: 'sans-serif' }}>
      <h1>Đếm người trong ảnh và video</h1>
      <input type="file" accept="image/*,video/*" onChange={choose} disabled={busy} />{' '}
      <button onClick={send} disabled={!file || busy}>{busy ? 'Đang xử lý...' : 'Đếm'}</button>
      {error && <p style={{ color: 'crimson' }}>{error}</p>}

      {url && isVideo && <video src={url} controls style={{ width: '100%', marginTop: 16 }} />}
      {url && !isVideo && (
        <div style={{ position: 'relative', marginTop: 16 }}>
          <img src={url} alt="Ảnh đã chọn" style={{ width: '100%', display: 'block' }} />
          {result?.boxes && (
            <svg viewBox={`0 0 ${result.width} ${result.height}`}
                 style={{ position: 'absolute', inset: 0, width: '100%', height: '100%' }}>
              {result.boxes.map((b, i) => (
                <rect key={i} x={b.box[0]} y={b.box[1]} width={b.box[2] - b.box[0]} height={b.box[3] - b.box[1]}
                      fill="none" stroke="lime" strokeWidth={result.width / 300} />
              ))}
            </svg>
          )}
        </div>
      )}

      {result && (
        <>
          <h2>{result.seconds ? `Nhiều nhất: ${result.max_count} người` : `Số người: ${result.count}`}</h2>
          {result.seconds && (
            <ul>{result.seconds.map((s) => <li key={s.second}>Giây {s.second}: {s.count} người</li>)}</ul>
          )}
          <p>
            Model: {result.inference_ms} ms · Tổng: {result.total_ms} ms ·
            Mạng và phần còn lại: {result.total_ms - result.inference_ms} ms
          </p>
        </>
      )}
    </main>
  )
}

createRoot(document.getElementById('root')).render(<App />)
