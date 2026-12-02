import { useCallback, useEffect, useRef, useState } from 'react'
import { DrawingCanvas } from './components/DrawingCanvas'
import type { DrawingCanvasHandle, Stroke } from './components/DrawingCanvas'
import { PredictionPanel } from './components/PredictionPanel'
import { GradCamPanel } from './components/GradCamPanel'
import { predictDrawing } from './api/predictions'
import type { PredictionResponse } from './api/predictions'
import './App.css'

function App() {
  const [strokes, setStrokes] = useState<Stroke[]>([])
  const [drawing, setDrawing] = useState(false)
  const [result, setResult] = useState<PredictionResponse | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const canvas = useRef<DrawingCanvasHandle>(null)
  const request = useRef<AbortController | null>(null)
  const revision = useRef(0)
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null)
  const pending = useRef(false)
  const latest = useRef({ strokes: 0, drawing: false })

  const invalidate = useCallback(() => {
    revision.current += 1
    request.current?.abort()
    if (timer.current) clearTimeout(timer.current)
    setLoading(false)
    setResult(null)
    setError('')
  }, [])

  const predict = useCallback(async () => {
    if (!latest.current.strokes || !canvas.current) return
    if (request.current) { pending.current = true; return }
    pending.current = false
    const controller = new AbortController()
    request.current = controller
    const currentRevision = ++revision.current
    setLoading(true)
    setError('')
    try {
      const image = canvas.current.exportPng()
      const response = await predictDrawing(image, controller.signal)
      if (currentRevision === revision.current) setResult(response)
    } catch (cause) {
      if (currentRevision === revision.current && !controller.signal.aborted) {
        setResult(null)
        setError(cause instanceof Error ? cause.message : 'Prediction failed. Please try again.')
      }
    } finally {
      if (currentRevision === revision.current) setLoading(false)
      request.current = null
      if (pending.current && revision.current === currentRevision) void predict()
    }
  }, [])

  useEffect(() => {
    latest.current = { strokes: strokes.length, drawing }
    if (strokes.length) {
      if (timer.current) clearTimeout(timer.current)
      timer.current = setTimeout(() => void predict(), drawing ? 500 : 300)
    }
    return () => { if (timer.current) clearTimeout(timer.current) }
  }, [strokes, drawing, predict])

  useEffect(() => () => { request.current?.abort() }, [])

  function clear() {
    invalidate()
    setStrokes([])
  }

  function undo() {
    invalidate()
    setStrokes(previous => previous.slice(0, -1))
  }

  return (
    <main className="app-shell">
      <header className="app-header">
        <a className="brand" href="./" aria-label="Guess My Drawing home">
          <span className="brand-mark" aria-hidden="true">✎</span>
          <span>Guess My Drawing<span className="brand-subtitle">A little sketch. A little artificial intelligence.</span></span>
        </a>
        <span className="badge">COSC 581 PROJECT</span>
      </header>
      <section className="intro">
        <div className="eyebrow">THE DRAWING LAB</div>
        <h1>What will you draw?</h1>
        <p>Turn a few simple strokes into a prediction. Pick up your pen and give it a go.</p>
      </section>
      <div className="workspace">
        <section className="panel drawing-panel" aria-labelledby="drawing-title">
          <div className="panel-heading">
            <div><span className="step">01</span><h2 id="drawing-title">Your canvas</h2></div>
            <span className="pen-label"><span className="pen-dot" /> Black pen</span>
          </div>
          <DrawingCanvas ref={canvas} strokes={strokes} onChange={setStrokes}
            onStart={() => { invalidate(); setDrawing(true) }} onEnd={() => setDrawing(false)} />
          <div className="canvas-caption"><span>Draw with your mouse, trackpad, or finger</span><span>640 × 640</span></div>
          <div className="controls">
            <button type="button" onClick={undo} disabled={!strokes.length || drawing}>↶ <span>Undo</span></button>
            <button type="button" onClick={clear} disabled={!strokes.length || drawing}>Clear Canvas</button>
          </div>
          <p className="auto-note"><span className="status-dot" /> Auto-predict is on · Updates while you draw</p>
        </section>
        <aside className="results-column">
          <PredictionPanel result={result} loading={loading} error={error} />
          <GradCamPanel result={result} loading={loading} />
        </aside>
      </div>
      <footer><span>Made for curiosity. Powered by your imagination.</span><span>ResNet-18 · Local CPU predictions</span></footer>
    </main>
  )
}

export default App
