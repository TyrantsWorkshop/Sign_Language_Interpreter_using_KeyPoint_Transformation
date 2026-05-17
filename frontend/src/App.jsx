import { useEffect, useRef, useState } from 'react'
import { useSignSocket } from './hooks/useSignSocket.js'

const LANGUAGES = [
  { label: 'English', code: 'en-US', value: 'English' },
  { label: '한국어', code: 'ko-KR', value: 'Korean' },
  { label: 'Español', code: 'es-ES', value: 'Spanish' },
  { label: 'Français', code: 'fr-FR', value: 'French' },
  { label: 'Deutsch', code: 'de-DE', value: 'German' },
  { label: '日本語', code: 'ja-JP', value: 'Japanese' },
  { label: '中文', code: 'zh-CN', value: 'Chinese' },
  { label: 'हिन्दी', code: 'hi-IN', value: 'Hindi' },
  { label: 'বাংলা', code: 'bn-BD', value: 'Bengali' },
  { label: 'العربية', code: 'ar-SA', value: 'Arabic' },
]

export default function App() {
  const {
    videoRef,
    connected, running, error,
    annotatedSrc, currentWord, acceptedSigns, confidence,
    startCapture, stopCapture, clearWords,
  } = useSignSocket()

  const [language, setLanguage] = useState(LANGUAGES[0])
  const [sentence, setSentence] = useState('')
  const [loading, setLoading] = useState(false)
  const [llmError, setLlmError] = useState('')
  const [speaking, setSpeaking] = useState(false)
  const [history, setHistory] = useState([])
  const [lastProcessedWords, setLastProcessedWords] = useState([])
  const [audioLoading, setAudioLoading] = useState(false)
  const [viewport, setViewport] = useState(() => ({
    width: typeof window !== 'undefined' ? window.innerWidth : 1440,
    height: typeof window !== 'undefined' ? window.innerHeight : 900,
  }))
  const audioRef = useRef(null)
  const languageChangeRef = useRef(false)

  const requestSentence = async (words, selectedLanguage, confidences = []) => {
    const res = await fetch('/api/sentence', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        words,
        language: selectedLanguage.value,
        confidences,
      }),
    })

    if (!res.ok) {
      throw new Error(`Sentence request failed with status ${res.status}`)
    }

    return res.json()
  }

  const handleStop = async () => {
    stopCapture()
    if (acceptedSigns.length === 0) return

    const acceptedWords = acceptedSigns.map(sign => sign.word)
    const acceptedConfidences = acceptedSigns.map(sign => sign.confidence)

    setLoading(true)
    setLlmError('')
    setSentence('')

    try {
      const data = await requestSentence(acceptedWords, language, acceptedConfidences)
      setSentence(data.sentence || 'No sentence returned.')
      setLastProcessedWords([...acceptedWords])
      setHistory(prev => [
        {
          sentence: data.sentence,
          words: [...acceptedWords],
          lang: language.label,
          ts: Date.now(),
        },
        ...prev.slice(0, 9),
      ])
    } catch {
      setLlmError('Sentence processing failed. Check that the backend is running and reachable on port 8000.')
    } finally {
      setLoading(false)
    }
  }

  const handleSpeak = () => {
    if (!sentence) return
    setAudioLoading(true)
    setSpeaking(false)
    setLlmError('')

    fetch('/api/speech', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        text: sentence,
        language: language.value,
      }),
    })
      .then(async res => {
        if (!res.ok) {
          let detail = `Speech request failed with status ${res.status}`
          try {
            const errorData = await res.json()
            if (errorData?.detail) detail = errorData.detail
          } catch {}
          throw new Error(detail)
        }
        return res.json()
      })
      .then(data => {
        if (!data.audio_base64 || !data.mime_type) {
          throw new Error('No audio returned from API speech service.')
        }

        if (audioRef.current) {
          audioRef.current.pause()
          if (audioRef.current.dataset?.blobUrl) {
            URL.revokeObjectURL(audioRef.current.dataset.blobUrl)
          }
          audioRef.current = null
        }

        const binaryString = atob(data.audio_base64)
        const bytes = Uint8Array.from(binaryString, char => char.charCodeAt(0))
        const blob = new Blob([bytes], { type: data.mime_type })
        const blobUrl = URL.createObjectURL(blob)
        const audio = new Audio(blobUrl)
        audio.dataset.blobUrl = blobUrl
        audioRef.current = audio
        audio.onplay = () => setSpeaking(true)
        audio.onended = () => {
          setSpeaking(false)
          URL.revokeObjectURL(blobUrl)
        }
        audio.onerror = () => {
          setSpeaking(false)
          URL.revokeObjectURL(blobUrl)
          setLlmError(`Audio playback failed for ${language.label}. The speech file was generated, but your browser could not play it.`)
        }
        return audio.play()
      })
      .catch(err => {
        setSpeaking(false)
        setLlmError(err?.message || 'Speech generation failed.')
      })
      .finally(() => {
        setAudioLoading(false)
      })
  }

  useEffect(() => {
    if (!sentence || lastProcessedWords.length === 0 || running) return
    if (!languageChangeRef.current) return

    let cancelled = false
    languageChangeRef.current = false
    setLoading(true)
    setLlmError('')

    requestSentence(lastProcessedWords, language)
      .then(data => {
        if (!cancelled) {
          setSentence(data.sentence || 'No sentence returned.')
        }
      })
      .catch(() => {
        if (!cancelled) {
          setLlmError('Translation update failed. Check that the backend is running and reachable on port 8000.')
        }
      })
      .finally(() => {
        if (!cancelled) setLoading(false)
      })

    return () => {
      cancelled = true
    }
  }, [language, lastProcessedWords, running, sentence])

  useEffect(() => {
    const onResize = () => {
      setViewport({
        width: window.innerWidth,
        height: window.innerHeight,
      })
    }

    window.addEventListener('resize', onResize)
    return () => window.removeEventListener('resize', onResize)
  }, [])

  useEffect(() => {
    return () => {
      if (audioRef.current) {
        audioRef.current.pause()
        if (audioRef.current.dataset?.blobUrl) {
          URL.revokeObjectURL(audioRef.current.dataset.blobUrl)
        }
        audioRef.current = null
      }
    }
  }, [])

  const confPct = Math.round(confidence * 100)
  const averageAcceptedConfidence = acceptedSigns.length
    ? Math.round((acceptedSigns.reduce((sum, sign) => sum + sign.confidence, 0) / acceptedSigns.length) * 100)
    : 0
  const latestAcceptedSign = acceptedSigns.at(-1) || null
  const feedbackLabel = pct => pct >= 80 ? 'Excellent' : pct >= 60 ? 'Good' : pct >= 40 ? 'Fair' : 'Needs clarity'
  const feedbackColor = pct => pct >= 80 ? '#34d399' : pct >= 60 ? '#60a5fa' : pct >= 40 ? '#f59e0b' : '#f87171'
  const isSingleColumn = viewport.width <= 1100
  const isCompactDesktop = viewport.width <= 1360 || viewport.height <= 820

  return (
    <div style={s.page(isSingleColumn)}>
      <div style={s.bgOrbOne} />
      <div style={s.bgOrbTwo} />

      <header style={s.header}>
        <div style={s.logo}>
          <span style={s.logoIcon}>🤟</span>
          <div>
            <div style={s.title}>Sign Language Interpreter</div>
            <div style={s.subtitle}>Gesture-to-language studio with live feedback, polished translation, and multilingual voice</div>
          </div>
        </div>
        <div style={s.headerRight}>
          <select
            value={language.value}
            onChange={e => {
              languageChangeRef.current = true
              setLanguage(LANGUAGES.find(l => l.value === e.target.value))
            }}
            style={s.select}
          >
            {LANGUAGES.map(l => <option key={l.value} value={l.value}>{l.label}</option>)}
          </select>
          <div style={s.badge(connected)}>
            <span style={s.dot(connected)} />
            {connected ? 'GPU Backend Online' : 'Connecting to Server...'}
          </div>
        </div>
      </header>

      {error && <div style={s.alert('red')}>⚠ {error}</div>}
      {llmError && <div style={s.alert('red')}>⚠ {llmError}</div>}

      <div style={s.layout(isSingleColumn, isCompactDesktop)}>
        <div style={s.left(isSingleColumn, isCompactDesktop)}>
          <div style={s.heroCard}>
            <div style={s.heroEyebrow}>Live Signing Studio</div>
            <div style={s.heroTitle(isCompactDesktop)}>Practice clearly, track confidence, and turn signs into polished speech.</div>
            <div style={s.heroMeta}>
              <span style={s.heroChip}>Real-time transcript</span>
              <span style={s.heroChip}>Multilingual output</span>
              <span style={s.heroChip}>Confidence coaching</span>
            </div>
          </div>

          <div style={s.cameraBox(isCompactDesktop, isSingleColumn)}>
            <video ref={videoRef} style={{ display: 'none' }} playsInline muted />
            {annotatedSrc ? (
              <img src={annotatedSrc} style={s.camImg} alt="Live Stream" />
            ) : (
              <div style={s.camPlaceholder}>
                <span style={{ fontSize: 48 }}>📷</span>
                <span style={{ color: '#bba98b', fontSize: 14 }}>
                  {running ? 'GPU Processing...' : 'Press Start to begin'}
                </span>
              </div>
            )}

            {running && <div style={s.liveBadge}><span style={s.liveDot} />LIVE</div>}
            <div style={s.cameraChrome}>
              <span style={s.cameraChromeDot} />
              <span style={s.cameraChromeDot} />
              <span style={s.cameraChromeDot} />
            </div>
            <div style={s.confBarBg}>
              <div style={s.confBarFill(confidence)} />
            </div>
          </div>

          <div style={s.statsGrid(isSingleColumn)}>
            <div style={s.predBox}>
              <div style={s.predLabel}>Live Prediction</div>
              {currentWord
                ? <div style={s.predWord}>{currentWord} <span style={s.predConf}>{confPct}%</span></div>
                : <div style={s.predEmpty}>{running ? 'Watching for signs…' : '—'}</div>
              }
            </div>

            <div style={s.predBox}>
              <div style={s.predLabel}>Sign Feedback</div>
              {latestAcceptedSign
                ? <>
                    <div style={s.feedbackScore}>
                      <span>{latestAcceptedSign.word}</span>
                      <span style={{ color: feedbackColor(Math.round(latestAcceptedSign.confidence * 100)) }}>
                        {Math.round(latestAcceptedSign.confidence * 100)}%
                      </span>
                    </div>
                    <div style={s.feedbackHint}>
                      Accuracy feedback: {feedbackLabel(Math.round(latestAcceptedSign.confidence * 100))}
                    </div>
                    <div style={s.feedbackHint}>
                      Session average: {averageAcceptedConfidence}%
                    </div>
                  </>
                : <div style={s.predEmpty}>{running ? 'Accepted signs will show feedback here' : '—'}</div>
              }
            </div>
          </div>

          <div style={s.btnRow}>
            {!running
              ? <button style={s.btnStart} onClick={startCapture}>▶ Start Camera</button>
              : <button style={s.btnStop} onClick={handleStop}>
                  {loading ? '⏳ Translating…' : '⏹ Stop & Process'}
                </button>
            }
            {!running && acceptedSigns.length > 0 &&
              <button style={s.btnClear} onClick={clearWords}>Clear Session</button>
            }
          </div>
        </div>

        <div style={s.right(isSingleColumn, history.length > 0)}>
          <div style={s.panel}>
            <div style={s.panelHeader}>
              <span style={s.panelLabel}>SESSION TRANSCRIPT</span>
              <span style={s.panelSub}>Signs detected so far</span>
            </div>
            <div style={s.tokenRow}>
              {acceptedSigns.length === 0
                ? <span style={s.emptyHint}>Detected words will appear here as you sign</span>
                : acceptedSigns.map((sign, i) => (
                    <span key={`${sign.word}-${i}`} style={s.token(i === acceptedSigns.length - 1)}>
                      {sign.word} <span style={s.tokenScore}>{Math.round(sign.confidence * 100)}%</span>
                    </span>
                  ))
              }
            </div>
          </div>

          <div style={s.panel}>
            <div style={s.panelHeader}>
              <span style={s.panelLabel}>RECTIFIED OUTPUT — {language.label.toUpperCase()}</span>
            </div>
            {loading && <div style={s.loadingBar}><div style={s.loadingFill} /></div>}
            {sentence
              ? <>
                  <div style={s.sentence}>{sentence}</div>
                  <div style={s.audioRow}>
                    <button style={s.speakBtn(speaking)} onClick={handleSpeak}>
                      {audioLoading ? '⏳ Generating Audio…' : speaking ? '🔊 Speaking…' : '🔈 Play Audio'}
                    </button>
                    <button style={s.copyBtn} onClick={() => navigator.clipboard.writeText(sentence)}>
                      Copy
                    </button>
                  </div>
                </>
              : <div style={s.emptyHint}>
                  {loading ? 'Generating sentence...' : 'Polished results appear here after you click Stop'}
                </div>
            }
          </div>

          {history.length > 0 && (
            <div style={s.panel}>
              <div style={s.panelHeader}><span style={s.panelLabel}>HISTORY</span></div>
              <div style={s.historyScroll}>
                {history.map(h => (
                  <div key={h.ts} style={s.histItem}>
                    <div style={s.histSentence}>{h.sentence}</div>
                    <div style={s.histMeta}>
                      {h.words.slice(0, 4).map((w, j) => <span key={j} style={s.histToken}>{w}</span>)}
                      <span style={{ marginLeft: 'auto', fontSize: 11, color: '#8d816f' }}>
                        {new Date(h.ts).toLocaleTimeString()}
                      </span>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  )
}

const s = {
  page: isSingleColumn => ({ minHeight: '100vh', height: isSingleColumn ? 'auto' : '100vh', background: 'linear-gradient(180deg, #17130f 0%, #231b15 32%, #0f1117 100%)', padding: isSingleColumn ? '18px' : '18px 20px', maxWidth: 1380, margin: '0 auto', position: 'relative', overflow: isSingleColumn ? 'auto' : 'hidden', boxSizing: 'border-box' }),
  bgOrbOne: { position: 'absolute', width: 360, height: 360, borderRadius: '50%', background: 'radial-gradient(circle, rgba(255,212,122,0.28) 0%, rgba(255,212,122,0) 70%)', top: -120, right: -90, pointerEvents: 'none' },
  bgOrbTwo: { position: 'absolute', width: 280, height: 280, borderRadius: '50%', background: 'radial-gradient(circle, rgba(96,165,250,0.16) 0%, rgba(96,165,250,0) 72%)', bottom: 20, left: -90, pointerEvents: 'none' },
  header: { position: 'relative', zIndex: 1, display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 14, flexWrap: 'wrap', gap: 12 },
  logo: { display: 'flex', alignItems: 'center', gap: 14 },
  logoIcon: { fontSize: 28, background: 'linear-gradient(180deg, #201912 0%, #16181e 100%)', borderRadius: 20, padding: '12px 16px', border: '1px solid rgba(255,244,212,0.14)', boxShadow: '0 16px 40px rgba(0,0,0,0.25)' },
  title: { fontSize: 24, fontWeight: 700, letterSpacing: '-0.04em', lineHeight: 1.02, maxWidth: 430 },
  subtitle: { fontSize: 13, color: '#c9b8a0', maxWidth: 470, marginTop: 4 },
  headerRight: { display: 'flex', alignItems: 'center', gap: 10, background: 'rgba(18,19,24,0.55)', border: '1px solid rgba(255,255,255,0.08)', backdropFilter: 'blur(18px)', padding: '10px 12px', borderRadius: 999 },
  select: { background: '#f6ecd2', border: '1px solid rgba(28,24,20,0.08)', color: '#211a14', padding: '10px 14px', borderRadius: 16, fontSize: 13, cursor: 'pointer', fontWeight: 600, boxShadow: 'inset 0 -2px 0 rgba(0,0,0,0.05)' },
  badge: c => ({ display: 'flex', alignItems: 'center', gap: 6, fontSize: 11, padding: '8px 12px', borderRadius: 999, background: c ? 'rgba(74,222,128,0.12)' : 'rgba(255,255,255,0.04)', color: c ? '#99f6b5' : '#b8af9f', border: `1px solid ${c ? 'rgba(74,222,128,0.26)' : 'rgba(255,255,255,0.08)'}` }),
  dot: c => ({ width: 5, height: 5, borderRadius: '50%', background: c ? '#4ade80' : '#8d816f' }),
  alert: color => ({ position: 'relative', zIndex: 1, margin: '0 0 14px', padding: '12px 16px', borderRadius: 18, fontSize: 13, background: `rgba(${color === 'red' ? '239,68,68' : '74,222,128'},0.08)`, color: color === 'red' ? '#fecaca' : '#b6f4c9', border: `1px solid rgba(${color === 'red' ? '239,68,68' : '74,222,128'},0.25)`, backdropFilter: 'blur(10px)' }),
  layout: (isSingleColumn, isCompactDesktop) => ({ position: 'relative', zIndex: 1, display: 'grid', gridTemplateColumns: isSingleColumn ? '1fr' : 'minmax(320px, 0.98fr) minmax(320px, 1.02fr)', gap: isCompactDesktop ? 12 : 18, alignItems: 'stretch', minHeight: isSingleColumn ? 'auto' : 'calc(100vh - 116px)', height: isSingleColumn ? 'auto' : 'calc(100vh - 116px)' }),
  left: (isSingleColumn, isCompactDesktop) => ({ display: 'grid', gridTemplateRows: isSingleColumn ? 'auto auto auto auto' : 'auto minmax(220px, 1fr) auto auto', gap: 12, minHeight: isSingleColumn ? 'auto' : 0 }),
  right: (isSingleColumn, hasHistory) => ({ display: 'grid', gridTemplateRows: isSingleColumn ? 'auto auto auto' : hasHistory ? 'minmax(120px, 0.72fr) minmax(160px, 0.98fr) minmax(120px, 0.8fr)' : 'minmax(140px, 0.8fr) minmax(200px, 1.2fr)', gap: 12, minHeight: isSingleColumn ? 'auto' : 0 }),
  heroCard: { background: 'linear-gradient(180deg, rgba(246,236,210,0.98) 0%, rgba(240,226,189,0.98) 100%)', color: '#1e1913', borderRadius: 30, padding: '16px 18px', boxShadow: '0 20px 60px rgba(0,0,0,0.22)' },
  heroEyebrow: { display: 'inline-flex', padding: '8px 12px', borderRadius: 999, background: '#27231d', color: '#f7edcf', fontSize: 11, letterSpacing: '0.08em', textTransform: 'uppercase', marginBottom: 14 },
  heroTitle: isCompactDesktop => ({ fontSize: isCompactDesktop ? 22 : 28, lineHeight: 1.03, fontWeight: 700, letterSpacing: '-0.05em', maxWidth: 520 }),
  heroMeta: { marginTop: 12, display: 'flex', flexWrap: 'wrap', gap: 8 },
  heroChip: { background: 'rgba(34,28,22,0.08)', color: '#43362a', padding: '8px 12px', borderRadius: 999, fontSize: 12, fontWeight: 600 },
  cameraBox: (isCompactDesktop, isSingleColumn) => ({ position: 'relative', background: 'linear-gradient(180deg, #282019 0%, #16171d 100%)', borderRadius: 34, overflow: 'hidden', minHeight: isSingleColumn ? 280 : 0, height: isSingleColumn ? 320 : '100%', maxHeight: isCompactDesktop ? 320 : 420, border: '1px solid rgba(255,255,255,0.08)', boxShadow: '0 22px 60px rgba(0,0,0,0.35)' }),
  camImg: { width: '100%', height: '100%', objectFit: 'cover', display: 'block' },
  camPlaceholder: { position: 'absolute', inset: 0, display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center', gap: 10 },
  liveBadge: { position: 'absolute', top: 14, left: 14, background: 'rgba(16,24,19,0.82)', border: '1px solid rgba(74,222,128,0.4)', color: '#9ef2b5', fontSize: 11, padding: '6px 10px', borderRadius: 999, display: 'flex', alignItems: 'center', gap: 5, backdropFilter: 'blur(10px)' },
  liveDot: { width: 6, height: 6, borderRadius: '50%', background: '#4ade80' },
  cameraChrome: { position: 'absolute', top: 16, left: '50%', transform: 'translateX(-50%)', display: 'flex', gap: 6, padding: '6px 12px', borderRadius: 999, background: 'rgba(15,16,20,0.48)', backdropFilter: 'blur(14px)' },
  cameraChromeDot: { width: 6, height: 6, borderRadius: '50%', background: 'rgba(255,244,212,0.55)' },
  confBarBg: { position: 'absolute', bottom: 0, left: 0, right: 0, height: 10, background: 'rgba(255,255,255,0.06)' },
  confBarFill: c => ({ height: '100%', width: `${c * 100}%`, background: c > 0.7 ? 'linear-gradient(90deg, #34d399 0%, #86efac 100%)' : c > 0.4 ? 'linear-gradient(90deg, #f59e0b 0%, #fde68a 100%)' : 'linear-gradient(90deg, #ef4444 0%, #fca5a5 100%)', transition: 'width 0.2s ease' }),
  statsGrid: isSingleColumn => ({ display: 'grid', gridTemplateColumns: isSingleColumn ? '1fr' : 'repeat(2, minmax(0, 1fr))', gap: 12 }),
  predBox: { background: 'linear-gradient(180deg, rgba(246,236,210,0.98) 0%, rgba(239,226,193,0.98) 100%)', border: '1px solid rgba(42,33,26,0.08)', borderRadius: 28, padding: '14px 16px', color: '#1f1b17', boxShadow: '0 16px 40px rgba(0,0,0,0.2)' },
  predLabel: { fontSize: 10, color: '#6d5d4d', textTransform: 'uppercase', letterSpacing: '0.12em', marginBottom: 8, fontWeight: 700 },
  predWord: { fontSize: 26, fontWeight: 700, color: '#16120e', letterSpacing: '-0.04em' },
  predConf: { fontSize: 14, color: '#796a58', fontWeight: 600, marginLeft: 8 },
  predEmpty: { fontSize: 16, color: '#7e705f', fontStyle: 'italic' },
  feedbackScore: { display: 'flex', justifyContent: 'space-between', alignItems: 'baseline', fontSize: 20, fontWeight: 700, color: '#16120e' },
  feedbackHint: { marginTop: 4, fontSize: 12, color: '#6d5d4d' },
  btnRow: { display: 'flex', gap: 10, flexWrap: 'wrap' },
  btnStart: { flex: 1, padding: '12px 0', borderRadius: 18, fontSize: 14, fontWeight: 700, background: 'linear-gradient(180deg, #fff4d8 0%, #f3ddb0 100%)', color: '#1a1816', border: '1px solid rgba(28,22,16,0.08)', cursor: 'pointer', boxShadow: '0 12px 28px rgba(0,0,0,0.18)' },
  btnStop: { flex: 1, padding: '12px 0', borderRadius: 18, fontSize: 14, fontWeight: 700, background: 'linear-gradient(180deg, #312721 0%, #1e1f27 100%)', color: '#f7efd8', border: '1px solid rgba(255,255,255,0.08)', cursor: 'pointer', boxShadow: '0 12px 28px rgba(0,0,0,0.24)' },
  btnClear: { padding: '12px 18px', borderRadius: 18, fontSize: 13, background: 'rgba(255,255,255,0.04)', color: '#d4c6b3', border: '1px solid rgba(255,255,255,0.08)', cursor: 'pointer', backdropFilter: 'blur(12px)' },
  panel: { background: 'rgba(18,19,24,0.72)', border: '1px solid rgba(255,255,255,0.08)', borderRadius: 30, overflow: 'hidden', boxShadow: '0 18px 48px rgba(0,0,0,0.22)', backdropFilter: 'blur(18px)', minHeight: 0, display: 'flex', flexDirection: 'column' },
  panelHeader: { padding: '12px 16px', borderBottom: '1px solid rgba(255,255,255,0.06)', display: 'flex', justifyContent: 'space-between' },
  panelLabel: { fontSize: 10, fontWeight: 700, color: '#dbc9ac', textTransform: 'uppercase', letterSpacing: '0.12em' },
  panelSub: { fontSize: 10, color: '#827661' },
  tokenRow: { padding: '14px 16px', display: 'flex', flexWrap: 'wrap', gap: 8, minHeight: 0, overflowY: 'auto' },
  token: isNew => ({ fontSize: 12, padding: '8px 12px', borderRadius: 999, background: isNew ? 'rgba(246,236,210,0.16)' : 'rgba(255,255,255,0.05)', border: `1px solid ${isNew ? 'rgba(246,236,210,0.26)' : 'rgba(255,255,255,0.08)'}`, color: isNew ? '#f6ecd2' : '#ece4d7' }),
  tokenScore: { marginLeft: 6, color: '#b8a98d', fontSize: 11 },
  emptyHint: { padding: 16, fontSize: 13, color: '#8d816f', fontStyle: 'italic' },
  loadingBar: { height: 3, background: 'rgba(255,255,255,0.04)', overflow: 'hidden' },
  loadingFill: { height: '100%', width: '40%', background: '#60a5fa' },
  sentence: { padding: 16, fontSize: 19, color: '#f6ecd2', lineHeight: 1.4, letterSpacing: '-0.03em', overflowY: 'auto' },
  audioRow: { padding: '0 16px 16px', display: 'flex', gap: 10 },
  speakBtn: sp => ({ padding: '11px 18px', borderRadius: 18, fontSize: 13, fontWeight: 700, background: sp ? 'rgba(74,222,128,0.12)' : 'rgba(255,244,212,0.08)', color: sp ? '#8bf2af' : '#f7ecd1', border: `1px solid ${sp ? 'rgba(74,222,128,0.3)' : 'rgba(255,255,255,0.08)'}`, cursor: 'pointer' }),
  copyBtn: { padding: '11px 16px', borderRadius: 18, fontSize: 13, fontWeight: 700, background: 'rgba(255,255,255,0.05)', color: '#dbcdb7', border: '1px solid rgba(255,255,255,0.08)', cursor: 'pointer' },
  histItem: { padding: '12px 16px', borderBottom: '1px solid rgba(255,255,255,0.06)' },
  histSentence: { fontSize: 13, color: '#f6ecd2' },
  histMeta: { display: 'flex', flexWrap: 'wrap', gap: 5, alignItems: 'center', marginTop: 6 },
  histToken: { fontSize: 10, padding: '4px 7px', borderRadius: 999, background: 'rgba(255,255,255,0.05)', color: '#a89b87' },
  historyScroll: { maxHeight: '100%', overflowY: 'auto' },
}
