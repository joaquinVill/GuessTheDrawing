export type PredictionRequest = { image: string }
export type Prediction = { label: string; confidence: number }
export type PredictionResponse = { predictions: Prediction[]; gradCam: string | null }
export type ErrorResponse = { error: string }
