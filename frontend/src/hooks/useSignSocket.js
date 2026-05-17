import { useRef, useState, useCallback, useEffect } from 'react'

const WS_PROTOCOL = window.location.protocol === 'https:' ? 'wss:' : 'ws:'
const WS_URL = `${WS_PROTOCOL}//${window.location.host}/ws/sign`

export function useSignSocket() {
  const wsRef = useRef(null)
  const videoRef = useRef(null)
  const intervalRef = useRef(null)
  const streamRef = useRef(null)
  const canvasRef = useRef(null)

  const [connected, setConnected] = useState(false)
  const [running, setRunning] = useState(false)
  const [annotatedSrc, setAnnotatedSrc] = useState(null)
  const [currentWord, setCurrentWord] = useState(null)
  const [wordSequence, setWordSequence] = useState([])
  const [acceptedSigns, setAcceptedSigns] = useState([])
  const [confidence, setConfidence] = useState(0)
  const [error, setError] = useState(null)
  const acceptedWordRef = useRef(null)

  const stopCapture = useCallback(() => {
    if (intervalRef.current) {
      clearInterval(intervalRef.current)
      intervalRef.current = null
    }

    if (streamRef.current) {
      streamRef.current.getTracks().forEach(track => track.stop())
      streamRef.current = null
    }

    if (videoRef.current) {
      videoRef.current.pause?.()
      videoRef.current.srcObject = null
    }

    setRunning(false)
    setAnnotatedSrc(null)
    setConfidence(0)
    setCurrentWord(null)
  }, [])

  const clearWords = useCallback(() => {
    setWordSequence([])
    setAcceptedSigns([])
    setCurrentWord(null)
    setConfidence(0)
    setAnnotatedSrc(null)
    setError(null)
    acceptedWordRef.current = null
  }, [])

  const connect = useCallback(() => {
    if (wsRef.current?.readyState === WebSocket.OPEN) {
      return wsRef.current
    }

    if (wsRef.current?.readyState === WebSocket.CONNECTING) {
      return wsRef.current
    }

    const ws = new WebSocket(WS_URL)
    wsRef.current = ws

    ws.onopen = () => {
      setConnected(true)
      setError(null)
    }

    ws.onmessage = event => {
      const msg = JSON.parse(event.data)
      const previousAcceptedWord = acceptedWordRef.current

      if (msg.error) {
        setError(msg.error)
        return
      }

      if (msg.annotated) {
        setAnnotatedSrc(`data:image/jpeg;base64,${msg.annotated}`)
      }

      setConfidence(msg.confidence || 0)

      if (msg.sequence) {
        setWordSequence(msg.sequence)
        acceptedWordRef.current = msg.sequence.at(-1) || null
      }

      if (msg.accepted_word && msg.accepted_word !== previousAcceptedWord) {
        acceptedWordRef.current = msg.accepted_word
        if (!msg.sequence) {
          setWordSequence(prev => [...prev, msg.accepted_word])
        }
        setAcceptedSigns(prev => [
          ...prev,
          {
            word: msg.accepted_word,
            confidence: msg.accepted_confidence ?? msg.confidence ?? 0,
          },
        ])
      }

      if (msg.word) {
        setCurrentWord(msg.word)
      }
    }

    ws.onclose = () => {
      setConnected(false)
      setRunning(false)
      if (intervalRef.current) {
        clearInterval(intervalRef.current)
        intervalRef.current = null
      }
      setError(prev => prev || 'Connection to the backend was lost.')
      wsRef.current = null
    }

    ws.onerror = () => {
      setError('Unable to connect to the backend server.')
    }

    return ws
  }, [])

  const startCapture = useCallback(async () => {
    try {
      setError(null)
      clearWords()

      const ws = connect()
      const stream = await navigator.mediaDevices.getUserMedia({
        video: {
          width: { ideal: 640 },
          height: { ideal: 480 },
          facingMode: 'user',
        },
      })

      streamRef.current = stream
      if (videoRef.current) {
        videoRef.current.srcObject = stream
        await videoRef.current.play()
      }

      if (!canvasRef.current) {
        canvasRef.current = document.createElement('canvas')
        canvasRef.current.width = 320
        canvasRef.current.height = 240
      }

      const ctx = canvasRef.current.getContext('2d')
      setRunning(true)

      intervalRef.current = setInterval(() => {
        if (!videoRef.current || videoRef.current.readyState < 2) return
        if (ws.readyState !== WebSocket.OPEN) return

        ctx.drawImage(videoRef.current, 0, 0, 320, 240)
        const b64 = canvasRef.current.toDataURL('image/jpeg', 0.65).split(',')[1]
        ws.send(JSON.stringify({ frame: b64 }))
      }, 120)
    } catch (err) {
      stopCapture()
      setError(
        err?.name === 'NotAllowedError'
          ? 'Camera access denied.'
          : 'Unable to start the camera stream.'
      )
    }
  }, [clearWords, connect, stopCapture])

  useEffect(() => {
    return () => {
      stopCapture()
      if (wsRef.current) {
        wsRef.current.close()
        wsRef.current = null
      }
    }
  }, [stopCapture])

  return {
    videoRef,
    connected,
    running,
    error,
    annotatedSrc,
    currentWord,
    wordSequence,
    acceptedSigns,
    confidence,
    startCapture,
    stopCapture,
    clearWords,
  }
}
