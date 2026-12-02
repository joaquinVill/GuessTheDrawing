import { forwardRef, useImperativeHandle, useLayoutEffect, useRef, useState } from 'react'
import type { PointerEvent } from 'react'
import Konva from 'konva'
import { Layer, Line, Rect, Stage } from 'react-konva'

const SIZE = 640
export type Stroke = number[]
export type DrawingCanvasHandle = { exportPng: () => string }

type Props = {
  strokes: Stroke[]
  onChange: (strokes: Stroke[]) => void
  onStart: () => void
  onEnd: () => void
}

export const DrawingCanvas = forwardRef<DrawingCanvasHandle, Props>(function DrawingCanvas(
  { strokes, onChange, onStart, onEnd }, ref,
) {
  const container = useRef<HTMLDivElement>(null)
  const stage = useRef<Konva.Stage>(null)
  const activePointer = useRef<number | null>(null)
  const [width, setWidth] = useState(SIZE)

  useLayoutEffect(() => {
    const element = container.current!
    const observer = new ResizeObserver(([entry]) => setWidth(Math.max(1, entry.contentRect.width)))
    observer.observe(element)
    return () => observer.disconnect()
  }, [])

  useImperativeHandle(ref, () => ({
    exportPng: () => {
      // Export only the drawing stage's white background and black ink.
      stage.current!.draw()
      return stage.current!.toDataURL({ mimeType: 'image/png', pixelRatio: SIZE / width })
    },
  }), [width])

  function point(event: PointerEvent<HTMLDivElement>) {
    const bounds = event.currentTarget.getBoundingClientRect()
    return [
      Math.max(0, Math.min(SIZE, (event.clientX - bounds.left) * SIZE / bounds.width)),
      Math.max(0, Math.min(SIZE, (event.clientY - bounds.top) * SIZE / bounds.height)),
    ]
  }

  function start(event: PointerEvent<HTMLDivElement>) {
    if (activePointer.current !== null || !event.isPrimary || event.button !== 0) return
    event.preventDefault()
    event.currentTarget.setPointerCapture(event.pointerId)
    activePointer.current = event.pointerId
    onStart()
    const position = point(event)
    // Two coincident points also render a single tap as a round dot.
    onChange([...strokes, [...position, ...position]])
  }

  function move(event: PointerEvent<HTMLDivElement>) {
    if (activePointer.current !== event.pointerId) return
    event.preventDefault()
    const last = strokes[strokes.length - 1]
    onChange([...strokes.slice(0, -1), [...last, ...point(event)]])
  }

  function end(event: PointerEvent<HTMLDivElement>) {
    if (activePointer.current !== event.pointerId) return
    activePointer.current = null
    if (event.currentTarget.hasPointerCapture(event.pointerId)) event.currentTarget.releasePointerCapture(event.pointerId)
    onEnd()
  }

  return (
    <div className="canvas-frame" ref={container} role="img" aria-label="Drawing canvas. Use a mouse, trackpad, or touchscreen to draw."
      onPointerDown={start} onPointerMove={move} onPointerUp={end} onPointerCancel={end} onLostPointerCapture={end}>
      <Stage ref={stage} width={width} height={width} scaleX={width / SIZE} scaleY={width / SIZE} listening={false}>
        <Layer listening={false}>
          <Rect width={SIZE} height={SIZE} fill="white" />
          {strokes.map((points, index) => <Line key={index} points={points} stroke="#000000" strokeWidth={5}
            tension={0.35} lineCap="round" lineJoin="round" />)}
        </Layer>
      </Stage>
      {!strokes.length && <div className="canvas-prompt" aria-hidden="true"><span>✎</span><strong>Start with a sketch</strong><p>No perfect lines required.</p></div>}
    </div>
  )
})
