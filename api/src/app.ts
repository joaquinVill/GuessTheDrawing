import express from 'express'
import type { ErrorRequestHandler } from 'express'
import { predictDrawing, PredictionServiceError } from './predict.js'
import type { ErrorResponse, PredictionRequest, PredictionResponse } from './types.js'

export const app = express()
app.disable('x-powered-by')
app.use(express.json({ limit: '3mb' }))

app.post<Record<string, never>, PredictionResponse | ErrorResponse, PredictionRequest>('/api/predict', async (req, res) => {
  if (!req.is('application/json')) {
    return res.status(415).json({ error: 'Send a JSON body with Content-Type: application/json.' })
  }
  const result = await predictDrawing(req.body?.image)
  res.json(result)
})

app.use((_req, res) => res.status(404).json({ error: 'Endpoint not found.' }))

const handleError: ErrorRequestHandler = (error: unknown, _req, res, next) => {
  if (res.headersSent) return next(error)
  const type = error && typeof error === 'object' && 'type' in error ? error.type : undefined
  if (type === 'entity.too.large') return res.status(413).json({ error: 'JSON payload exceeds the 3 MiB limit.' })
  if (type === 'entity.parse.failed') return res.status(400).json({ error: 'Request body must be valid JSON.' })
  if (error instanceof PredictionServiceError) {
    if (error.status >= 500) console.error('Prediction service error:', error)
    return res.status(error.status).json({ error: error.message })
  }
  console.error('Prediction API error:', error)
  res.status(500).json({ error: 'Prediction failed. Please try again.' })
}
app.use(handleError)
