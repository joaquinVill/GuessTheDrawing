import type { PredictionResponse } from '../api/predictions'
import supportedCategories from '../../../brain/classes.json'

type Props = { result: PredictionResponse | null; loading: boolean; error: string }

export function PredictionPanel({ result, loading, error }: Props) {
  return (
    <section className="panel prediction-panel" aria-labelledby="prediction-title" aria-busy={loading}>
      <div className="panel-heading"><div><span className="step">02</span><h2 id="prediction-title">The best guesses</h2></div><span className="model-badge">CNN RESULTS</span></div>
      <p className="panel-description">Top five categories, ranked by confidence.</p>
      <div className="prediction-content" aria-live="polite" role="status">
        {error ? <div className="error-message" role="alert">{error}</div>
          : loading ? <div className="empty-predictions"><span className="spinner" aria-hidden="true" /><strong>Reading your sketch…</strong><p>Waiting for the prediction API.</p></div>
          : result ? <ol className="prediction-list">{Array.from({ length: 5 }, (_, index) => result.predictions[index]).filter(Boolean).map((prediction, index) => (
            <li key={index} className={index === 0 ? 'top-prediction' : ''}>
              <div className="prediction-label"><span><span className="rank">{String(index + 1).padStart(2, '0')}</span>{prediction.label}</span><strong>{(prediction.confidence * 100).toFixed(2)}%</strong></div>
              <div className="probability-track" role="meter" aria-label={prediction.label + ' confidence'} aria-valuemin={0} aria-valuemax={100} aria-valuenow={prediction.confidence * 100}><div style={{ width: prediction.confidence * 100 + '%' }} /></div>
            </li>
          ))}</ol>
          : <div className="empty-predictions"><span className="empty-symbol" aria-hidden="true">✧</span><strong>Your next idea starts here</strong><p>Draw something on the canvas.<br />The top five guesses will appear here.</p></div>}
      </div>
      <details className="model-note">
        <summary>Trained on {supportedCategories.length} categories · View supported drawings</summary>
        <p>{supportedCategories.join(', ')}.</p>
        <p>Try one of these categories. Other objects will still receive a guess from this list.</p>
      </details>
    </section>
  )
}
