export type Prediction = { label: string; confidence: number }
export type PredictionResponse = { predictions: Prediction[]; gradCam: string | null }

export async function predictDrawing(image: string, signal: AbortSignal): Promise<PredictionResponse> {
  let response: Response
  try {
    response = await fetch('/api/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ image }),
      signal,
    })
  } catch (error) {
    if (signal.aborted) throw error
    throw new Error('Could not reach the prediction API. Check that the Express server is running and try again.', { cause: error })
  }
  if (!response.ok) {
    const body: unknown = await response.json().catch(() => null)
    const message = body && typeof body === 'object' && 'error' in body && typeof body.error === 'string'
      ? body.error : 'The prediction API could not process this drawing. Please try again.'
    throw new Error(message)
  }
  const data: unknown = await response.json()
  if (!data || typeof data !== 'object' || !('predictions' in data) || !Array.isArray(data.predictions)
    || data.predictions.length !== 5 || !data.predictions.every((item: unknown) =>
      !!item && typeof item === 'object' && 'label' in item && typeof item.label === 'string'
      && 'confidence' in item && typeof item.confidence === 'number' && Number.isFinite(item.confidence)
      && item.confidence >= 0 && item.confidence <= 1)) {
    throw new Error('The API returned an unexpected prediction response. Please try again.')
  }
  return {
    predictions: [...data.predictions].sort((a: Prediction, b: Prediction) => b.confidence - a.confidence),
    gradCam: 'gradCam' in data && typeof data.gradCam === 'string' ? data.gradCam : null,
  }
}
