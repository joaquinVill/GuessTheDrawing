import type { PredictionResponse } from '../api/predictions'

type Props = {
  result: PredictionResponse | null
  loading: boolean
}

export function GradCamPanel({ result, loading }: Props) {
  const label = result?.predictions[0]?.label
  return (
    <section className="panel explanation-panel" aria-labelledby="gradcam-title" aria-busy={loading}>
      <div className="panel-heading">
        <div><span className="step">03</span><h2 id="gradcam-title">Behind the guess</h2></div>
        <span className="small-badge">GRAD-CAM</span>
      </div>
      {result?.gradCam ? (
        <div className="gradcam-result">
          <div className="gradcam-preview">
            <img src={result.gradCam} alt={`Grad-CAM influence map for ${label}`} />
            <p>Explaining <strong>{label}</strong></p>
          </div>
          <div className="heatmap-legend" aria-label="Yellow indicates less support; red indicates more support">
            <span>Less support</span><span className="heatmap-scale" /><span>More support</span>
          </div>
          <p className="gradcam-note">Warm colors highlight stroke regions that supported this guess. This is a coarse explanation, not proof that the prediction is correct.</p>
        </div>
      ) : (
        <div className="gradcam-placeholder" role="status">
          <span className="heatmap-symbol" aria-hidden="true">◎</span>
          <strong>{loading ? 'Finding influential regions…' : 'See what shapes the guess'}</strong>
          <p>{loading ? 'The explanation will appear with your prediction.' : 'Draw and predict to see which regions support the model’s top guess.'}</p>
        </div>
      )}
    </section>
  )
}
