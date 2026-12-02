import type { PredictionResponse } from './types.js'

const INFERENCE_URL = process.env.INFERENCE_URL || 'http://127.0.0.1:8000/predict'

export class PredictionServiceError extends Error {
  readonly status: number

  constructor(status: number, message: string, options?: ErrorOptions) {
    super(message, options)
    this.status = status
  }
}

export async function predictDrawing(image: string): Promise<PredictionResponse> {
  const signal = AbortSignal.timeout(10_000)
  try {
    const response = await fetch(INFERENCE_URL, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ image }),
      signal,
    })
    if (!response.ok) {
      if (response.status === 400 || response.status === 422) {
        const body: unknown = await response.json()
        const message = body && typeof body === 'object' && 'detail' in body && typeof body.detail === 'string'
          ? body.detail : 'The drawing could not be processed. Please try again.'
        throw new PredictionServiceError(400, message)
      }
      throw new PredictionServiceError(502, 'The Python inference service failed to predict this drawing.')
    }
    return await response.json() as PredictionResponse
  } catch (error) {
    if (error instanceof PredictionServiceError) throw error
    if (signal.aborted) {
      throw new PredictionServiceError(504, 'Prediction timed out. Please try again.', { cause: error })
    }
    if (error instanceof SyntaxError) {
      throw new PredictionServiceError(502, 'The Python inference service returned an invalid response.', { cause: error })
    }
    throw new PredictionServiceError(503,
      'Could not reach the Python inference service. From the project root, run: .venv/bin/python brain/serve.py',
      { cause: error })
  }
}
