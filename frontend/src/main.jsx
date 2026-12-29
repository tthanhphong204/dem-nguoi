import { createRoot } from 'react-dom/client'
import { useEffect, useState } from 'react'
import './style.css'

const API = (import.meta.env.VITE_API_URL || '').replace(/\/$/, '')
const MAX_IMAGE_MB = Number(import.meta.env.VITE_MAX_IMAGE_MB || 8)
const MAX_VIDEO_MB = Number(import.meta.env.VITE_MAX_VIDEO_MB || 20)
const MAX_VIDEO_SECONDS = Number(import.meta.env.VITE_MAX_VIDEO_SECONDS || 10)
const MAX_VIDEO_FPS = Number(import.meta.env.VITE_MAX_VIDEO_FPS || 30)
const MAX_VIDEO_DIMENSION = Number(import.meta.env.VITE_MAX_VIDEO_DIMENSION || 1920)
const configuredConfidence = Number(import.meta.env.VITE_CONFIDENCE_THRESHOLD || 0.25)
const DEFAULT_CONFIDENCE = Number.isFinite(configuredConfidence)
  ? Math.min(1, Math.max(0, configuredConfidence))
  : 0.25

function App() {
  const [file, setFile] = useState(null)
  const [url, setUrl] = useState('')
  const [result, setResult] = useState(null)
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const [confidence, setConfidence] = useState(Math.round(DEFAULT_CONFIDENCE * 100))
  const [outputVideoUrl, setOutputVideoUrl] = useState('')
  const isVideo = file?.name.toLowerCase().endsWith('.mp4') || false

  useEffect(() => () => {
    if (url) URL.revokeObjectURL(url)
  }, [url])

  useEffect(() => {
    if (!result?.annotated_video_base64) {
      setOutputVideoUrl('')
      return undefined
    }
    const binary = atob(result.annotated_video_base64)
    const bytes = Uint8Array.from(binary, (character) => character.charCodeAt(0))
    const videoUrl = URL.createObjectURL(new Blob([bytes], { type: result.annotated_video_mime }))
    setOutputVideoUrl(videoUrl)
    return () => URL.revokeObjectURL(videoUrl)
  }, [result])

  function choose(event) {
    const selected = event.target.files?.[0]
    if (selected) {
      const extension = selected.name.toLowerCase().split('.').pop()
      const selectedIsVideo = extension === 'mp4'
      const selectedIsImage = ['jpg', 'jpeg', 'png'].includes(extension)
      if (!selectedIsVideo && !selectedIsImage) {
        setFile(null)
        setUrl('')
        setResult(null)
        setError('Chỉ hỗ trợ ảnh JPG/PNG hoặc video MP4.')
        event.target.value = ''
        return
      }
      const maxSize = (selectedIsVideo ? MAX_VIDEO_MB : MAX_IMAGE_MB) * 1024 * 1024
      if (selected.size > maxSize) {
        setFile(null)
        setUrl('')
        setResult(null)
        setError(`Tệp vượt quá giới hạn ${selectedIsVideo ? MAX_VIDEO_MB : MAX_IMAGE_MB} MB.`)
        event.target.value = ''
        return
      }
    }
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
    body.append('confidence_threshold', (confidence / 100).toFixed(2))
    const start = performance.now()
    try {
      const response = await fetch(`${API}/api/detect/${isVideo ? 'video' : 'image'}`, {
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
        const detail = typeof payload.detail === 'string'
          ? payload.detail
          : JSON.stringify(payload.detail)
        throw new Error(detail || `Yêu cầu thất bại (HTTP ${response.status})`)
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
        <p>Phát hiện 80 loại đối tượng và ưu tiên làm nổi bật khuôn mặt trong ảnh hoặc video ngắn.</p>
      </header>

      <section className="workspace" aria-label="Tải tệp để nhận diện">
        <div className="toolbar">
          <label className="file-picker">
            <input
              type="file"
              accept=".jpg,.jpeg,.png,.mp4,image/jpeg,image/png,video/mp4"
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
          JPG/PNG tối đa {MAX_IMAGE_MB} MB · MP4 tối đa {MAX_VIDEO_MB} MB, {MAX_VIDEO_SECONDS} giây,
          {' '}{MAX_VIDEO_FPS} FPS, cạnh tối đa {MAX_VIDEO_DIMENSION} px
        </p>
        <label className="confidence-control" htmlFor="confidence">
          <span>Ngưỡng tin cậy <strong>{(confidence / 100).toFixed(2)}</strong></span>
          <input
            id="confidence"
            type="range"
            min="0"
            max="100"
            step="1"
            value={confidence}
            onChange={(event) => setConfidence(Number(event.target.value))}
            disabled={busy}
          />
          <span className="range-labels"><span>0.00</span><span>1.00</span></span>
        </label>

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
            <video src={outputVideoUrl || url} controls />
            <span className="preview-caption">
              {result ? 'Video đã vẽ khung nhận diện' : 'Bản xem trước trên thiết bị của bạn'}
            </span>
          </div>
        )}

        {url && !isVideo && (
          <div className="image-preview">
            <img
              src={result?.annotated_image_base64
                ? `data:${result.annotated_image_mime};base64,${result.annotated_image_base64}`
                : url}
              alt={`${result ? 'Ảnh kết quả' : 'Ảnh xem trước'}: ${file.name}`}
            />
          </div>
        )}
      </section>

      {result && (
        <section className="results" aria-live="polite">
          {result.annotated_video_base64 ? (
            <>
              <div className="results-heading">
                <div>
                  <div className="eyebrow">KẾT QUẢ VIDEO</div>
                  <h2>Đã xử lý <span>{result.frames_processed}</span> khung hình</h2>
                  <p className="face-summary">
                    Phân tích {result.inference_frames} khung ({result.inference_fps} FPS); khung xen giữa giữ kết quả gần nhất.
                    {' '}{result.face_count} lượt phát hiện khuôn mặt · tối đa {result.max_count} vật thể/khung phân tích
                  </p>
                </div>
                <div className="timing">
                  <strong>{result.inference_ms} ms</strong>
                  <span>thời gian xử lý</span>
                </div>
              </div>
              <div className="video-results">
                {result.face_count > 0 && (
                  <article className="sample-row face-row">
                    <span className="sample-time">FACE</span>
                    <strong>Khuôn mặt</strong>
                    <span className="face-chip">{result.face_count} lượt qua các khung hình</span>
                  </article>
                )}
                {result.counts.map((entry) => (
                  <article className="sample-row" key={entry.class_name}>
                    <span className="sample-time">OBJ</span>
                    <strong>{entry.class_name}</strong>
                    <span className="class-chip">{entry.count} lượt qua các khung hình</span>
                  </article>
                ))}
                {!result.counts.length && !result.face_count && (
                  <p className="muted">Không phát hiện vật thể hoặc khuôn mặt trong video.</p>
                )}
              </div>
            </>
          ) : (
            <>
              <div className="results-heading">
                <div>
                  <div className="eyebrow">KẾT QUẢ ẢNH</div>
                  <h2>Phát hiện <span>{result.count}</span> đối tượng</h2>
                  {result.faces?.length > 0 && (
                    <p className="face-summary">Ưu tiên: {result.faces.length} khuôn mặt</p>
                  )}
                </div>
                <div className="timing">
                  <strong>{result.inference_ms} ms</strong>
                  <span>thời gian xử lý</span>
                </div>
              </div>
              <div className="detection-list">
                {(result.faces || []).map((face, index) => (
                  <div className="detection-row face-row" key={`face-${index}`}>
                    <span className="detection-index">{String(index + 1).padStart(2, '0')}</span>
                    <strong>Khuôn mặt</strong>
                    <span className="confidence">Ưu tiên hiển thị</span>
                  </div>
                ))}
                {result.detections.length ? result.detections.map((detection, index) => (
                  <div className="detection-row" key={`${detection.class_id}-${index}`}>
                    <span className="detection-index">
                      {String(index + (result.faces?.length || 0) + 1).padStart(2, '0')}
                    </span>
                    <strong>{detection.class_name}</strong>
                    <span className="confidence">{Math.round(detection.conf * 100)}% tin cậy</span>
                  </div>
                )) : !result.faces?.length && <p className="muted">Không phát hiện đối tượng nào trong ảnh.</p>}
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
        <span>Khuôn mặt hướng về camera được ưu tiên; tệp phân tích được gửi tới backend.</span>
      </footer>
    </main>
  )
}

createRoot(document.getElementById('root')).render(<App />)
