import { createRoot } from 'react-dom/client'
import { useEffect, useState } from 'react'
import './style.css'

const API = (import.meta.env.VITE_API_URL || '/api').replace(/\/$/, '')

function classSummary(detections = []) {
  return detections.reduce((summary, detection) => {
    summary[detection.class_name] = (summary[detection.class_name] || 0) + 1
    return summary
  }, {})
}

function App() {
  const [file, setFile] = useState(null)
  const [url, setUrl] = useState('')
  const [result, setResult] = useState(null)
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const isVideo = file?.type.startsWith('video/')

  useEffect(() => () => {
    if (url) URL.revokeObjectURL(url)
  }, [url])

  function choose(event) {
    const selected = event.target.files?.[0]
    setFile(selected || null)
    setUrl(selected ? URL.createObjectURL(selected) : '')
    setResult(null)
    setError('')
  }

  async function send() {
    if (!file) return
    setBusy(true)
    setError('')
    setResult(null)
    const body = new FormData()
    body.append('file', file)
    const start = performance.now()
    try {
      const response = await fetch(`${API}/detect/${isVideo ? 'video' : 'image'}`, {
        method: 'POST',
        body,
      })
      const text = await response.text()
      let payload
      try {
        payload = JSON.parse(text)
      } catch {
        throw new Error(`Phản hồi không hợp lệ từ máy chủ (HTTP ${response.status})`)
      }
      if (!response.ok) {
        throw new Error(payload.detail || `Yêu cầu thất bại (HTTP ${response.status})`)
      }
      setResult({ ...payload, total_ms: Math.round(performance.now() - start) })
    } catch (requestError) {
      setError(requestError.message || 'Không thể kết nối đến máy chủ.')
    } finally {
      setBusy(false)
    }
  }

  return (
    <main className="app-shell">
      <header className="hero">
        <div className="eyebrow"><span className="status-dot" /> YOLO · COMPUTER VISION</div>
        <h1>Nhìn thấy nhiều hơn<br /><span>trong từng khung hình.</span></h1>
        <p>Phát hiện và định vị 80 loại đối tượng trong ảnh hoặc video ngắn.</p>
      </header>

      <section className="workspace" aria-label="Tải tệp để nhận diện">
        <div className="toolbar">
          <label className="file-picker">
            <input
              type="file"
              accept="image/*,video/mp4,video/webm,video/quicktime"
              onChange={choose}
              disabled={busy}
            />
            <span className="picker-icon" aria-hidden="true">＋</span>
            <span>{file ? 'Chọn tệp khác' : 'Chọn ảnh hoặc video'}</span>
          </label>
          <button className="detect-button" onClick={send} disabled={!file || busy}>
            {busy ? <><span className="spinner" /> Đang phân tích</> : 'Phát hiện đối tượng'}
            {!busy && <span aria-hidden="true">→</span>}
          </button>
        </div>
        <p className="file-hint">
          Ảnh tối đa 8 MB · Video MP4/WebM tối đa 20 MB, phân tích 10 giây đầu
        </p>

        {file && (
          <div className="file-meta">
            <span className="file-kind">{isVideo ? 'VIDEO' : 'ẢNH'}</span>
            <span className="file-name">{file.name}</span>
            <span className="file-size">{(file.size / (1024 * 1024)).toFixed(2)} MB</span>
          </div>
        )}

        {error && <div className="error-message" role="alert">{error}</div>}

        {!file && (
          <div className="empty-preview">
            <div className="empty-icon" aria-hidden="true">▧</div>
            <strong>Chưa có tệp nào được chọn</strong>
            <span>Tệp được gửi đến API dưới dạng multipart/form-data.</span>
          </div>
        )}

        {url && isVideo && (
          <div className="video-preview">
            <video src={url} controls />
            <span className="preview-caption">Bản xem trước trên thiết bị của bạn</span>
          </div>
        )}

        {url && !isVideo && (
          <div className="image-preview">
            <img src={url} alt={`Ảnh xem trước: ${file.name}`} />
            {result && (
              <svg
                viewBox={`0 0 ${result.width} ${result.height}`}
                role="img"
                aria-label={`Khung nhận diện ${result.count} đối tượng`}
              >
                {result.detections.map((detection, index) => {
                  const [x1, y1, x2, y2] = detection.box
                  const fontSize = Math.max(12, result.width / 70)
                  return (
                    <g key={`${detection.class_id}-${index}`}>
                      <rect
                        x={x1}
                        y={y1}
                        width={x2 - x1}
                        height={y2 - y1}
                        className="detection-box"
                      />
                      <text
                        x={x1}
                        y={Math.max(y1 - fontSize * 0.4, fontSize)}
                        fontSize={fontSize}
                        className="detection-label"
                      >
                        {detection.class_name} {Math.round(detection.conf * 100)}%
                      </text>
                    </g>
                  )
                })}
              </svg>
            )}
          </div>
        )}
      </section>

      {result && (
        <section className="results" aria-live="polite">
          {result.seconds ? (
            <>
              <div className="results-heading">
                <div>
                  <div className="eyebrow">KẾT QUẢ VIDEO</div>
                  <h2>Cao nhất <span>{result.max_count}</span> đối tượng / khung hình</h2>
                </div>
                <div className="timing">
                  <strong>{result.inference_ms} ms</strong>
                  <span>thời gian xử lý</span>
                </div>
              </div>
              <p className="result-note">Một khung hình được lấy mẫu ở đầu mỗi giây.</p>
              <div className="video-results">
                {result.seconds.map((sample) => {
                  const summary = classSummary(sample.detections)
                  return (
                    <article className="sample-row" key={sample.second}>
                      <span className="sample-time">{String(sample.second).padStart(2, '0')}s</span>
                      <strong>{sample.count} đối tượng</strong>
                      <span className="sample-classes">
                        {Object.entries(summary).map(([name, count]) => (
                          <span className="class-chip" key={name}>{name} <b>×{count}</b></span>
                        ))}
                        {sample.count === 0 && <span className="muted">Không phát hiện</span>}
                      </span>
                    </article>
                  )
                })}
              </div>
            </>
          ) : (
            <>
              <div className="results-heading">
                <div>
                  <div className="eyebrow">KẾT QUẢ ẢNH</div>
                  <h2>Phát hiện <span>{result.count}</span> đối tượng</h2>
                </div>
                <div className="timing">
                  <strong>{result.inference_ms} ms</strong>
                  <span>thời gian xử lý</span>
                </div>
              </div>
              <div className="detection-list">
                {result.detections.length ? result.detections.map((detection, index) => (
                  <div className="detection-row" key={`${detection.class_id}-${index}`}>
                    <span className="detection-index">{String(index + 1).padStart(2, '0')}</span>
                    <strong>{detection.class_name}</strong>
                    <span className="confidence">{Math.round(detection.conf * 100)}% tin cậy</span>
                  </div>
                )) : <p className="muted">Không phát hiện đối tượng nào trong ảnh.</p>}
              </div>
            </>
          )}
          <footer className="network-timing">
            Tổng thời gian trình duyệt: <strong>{result.total_ms} ms</strong>
            <span> · Bao gồm gửi tệp, xử lý và nhận phản hồi</span>
          </footer>
        </section>
      )}

      <footer className="page-footer">
        <span>YOLO11n · xử lý trên CPU</span>
        <span>Ảnh xem trước không rời khỏi trình duyệt; tệp phân tích được gửi tới backend.</span>
      </footer>
    </main>
  )
}

createRoot(document.getElementById('root')).render(<App />)
